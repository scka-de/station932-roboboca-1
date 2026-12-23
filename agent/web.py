"""Safe web page reader with RFC 9309 robots matching, IP checks, and HTML cleanup.

Called by `agent.tools` (`open_page`). Enforces scheme/port/domain allowlists,
public-IP DNS verification on every redirect hop, per-host rate limiting,
robots.txt checks (including AI crawler directives), a 30-second total budget,
a 3 MB download cap, and one retry on transient 502/503/connection failures.
"""

from __future__ import annotations

import codecs
import ipaddress
import re
import socket
import threading
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any

import requests
import urllib3

_TOTAL_BUDGET_S = 30.0
_CONNECT_TIMEOUT_S = 10.0
_READ_TIMEOUT_S = 20.0
_HOST_INTERVAL_S = 2.0
_RETRY_DELAY_S = 2.0
_MAX_REDIRECTS = 5
_MAX_BYTES = 3 * 1024 * 1024
_MAX_ROBOTS_BYTES = 500 * 1024
_META_SCAN_BYTES = 4096
_MIN_HTML_TEXT_CHARS = 200
_CHUNK_SIZE = 65_536
_HEADER_CHARSET_RE = re.compile(r'charset\s*=\s*["\']?\s*([A-Za-z0-9._-]+)', re.IGNORECASE)
_META_CHARSET_RE = re.compile(
    r'<meta\b[^>]*\bcharset\s*=\s*["\']?\s*([A-Za-z0-9._-]+)', re.IGNORECASE
)
_BOMS: tuple[tuple[bytes, str], ...] = (
    (b"\xef\xbb\xbf", "utf-8"),
    (b"\xff\xfe\x00\x00", "utf-32-le"),
    (b"\x00\x00\xfe\xff", "utf-32-be"),
    (b"\xff\xfe", "utf-16-le"),
    (b"\xfe\xff", "utf-16-be"),
)
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_RETRY_STATUSES = frozenset({502, 503})
_ALLOWED_MIME = frozenset(
    {
        "application/json",
        "application/xml",
        "application/xhtml+xml",
        "application/csv",
    }
)


@dataclass(frozen=True)
class AccessRules:
    """Access-control configuration loaded from `agent/sources.toml`."""

    user_agent: str
    ai_names: tuple[str, ...]
    blocked_domains: tuple[str, ...]
    api_prefixes: tuple[str, ...]


@dataclass(frozen=True)
class Page:
    """Cleaned text returned by `PageReader.read` after following safe redirects."""

    url: str
    text: str
    truncated: bool
    attempts: int


class PageRefused(RuntimeError):
    """Raised when access rules forbid fetching a URL (`scheme`, `blocked`, `private`, `robots`, `ai_robots`)."""

    def __init__(self, message: str, *, reason: str) -> None:
        self.reason = reason
        super().__init__(message)


class PageError(RuntimeError):
    """Raised when an allowed fetch fails (HTTP status, timeout, unsupported type, or empty HTML).

    Never includes query strings, request headers, or raw `requests` exception
    text so secrets in URLs or headers cannot leak.
    """

    def __init__(self, message: str, *, attempts: int = 1) -> None:
        self.attempts = attempts
        super().__init__(message)


def _parse_robots_groups(robots_txt: str) -> dict[str, list[tuple[bool, str]]]:
    """Parse robots.txt into merged `{agent_lower: [(is_allow, pattern), ...]}` groups."""
    groups: dict[str, list[tuple[bool, str]]] = {}
    current_agents: list[str] = []
    seen_rule = False

    for raw_line in robots_txt.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        field, value = line.split(":", 1)
        field = field.strip().lower()
        value = value.strip()

        if field == "user-agent":
            agent = value.lower()
            if not agent:
                continue
            if seen_rule:
                current_agents = [agent]
                seen_rule = False
            else:
                current_agents.append(agent)
            groups.setdefault(agent, [])
        elif field in ("allow", "disallow"):
            if not current_agents:
                continue
            seen_rule = True
            if not value:
                # Empty Disallow allows all; empty Allow has no effect.
                continue
            is_allow = field == "allow"
            for agent in current_agents:
                groups.setdefault(agent, []).append((is_allow, value))

    return groups


def _robots_pattern_matches(pattern: str, path: str) -> bool:
    """Match an RFC 9309 robots pattern (`*` wildcard, optional trailing `$`) against `path`."""
    end_anchor = pattern.endswith("$")
    body = pattern[:-1] if end_anchor else pattern
    parts = [re.escape(chunk) for chunk in body.split("*")]
    regex = r"\A" + ".*".join(parts) + (r"\Z" if end_anchor else "")
    return re.match(regex, path) is not None


def _eval_robots_rules(rules: list[tuple[bool, str]], path: str) -> bool:
    """Evaluate a merged list of `(is_allow, pattern)` rules; longest pattern wins, allow breaks ties."""
    best_len = -1
    best_allow = True
    for is_allow, pattern in rules:
        if _robots_pattern_matches(pattern, path):
            plen = len(pattern)
            if plen > best_len or (plen == best_len and is_allow):
                best_len = plen
                best_allow = is_allow
    return best_allow


def robots_allows(robots_txt: str, name: str, path: str) -> bool:
    """Return True if `robots_txt` allows `name` (falling back to `*`) to fetch `path`.

    Implements RFC 9309 matching: merges groups for the same user-agent,
    supports `*` wildcards and trailing `$`, resolves conflicts by longest
    pattern, and lets `Allow` win ties.
    """
    groups = _parse_robots_groups(robots_txt)
    token = name.split("/", 1)[0].strip().lower()
    if token in groups:
        rules = groups[token]
    elif "*" in groups:
        rules = groups["*"]
    else:
        return True
    return _eval_robots_rules(rules, path)


class _TextExtractor(HTMLParser):
    """HTML-to-plain-text converter that drops head/scripts/styles and formats table rows."""

    _SKIP_TAGS = frozenset({"head", "script", "style", "noscript", "svg", "template"})
    _BLOCK_TAGS = frozenset(
        {
            "p",
            "div",
            "br",
            "li",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "section",
            "article",
            "blockquote",
            "pre",
            "hr",
            "header",
            "footer",
            "main",
            "nav",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_stack: list[str] = []
        self._in_tr = False
        self._in_cell = False
        self._row_cells: list[str] = []
        self._cell_buf: list[str] = []
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "body" and "head" in self._skip_stack:
            idx = self._skip_stack.index("head")
            del self._skip_stack[idx:]
            return
        if t in self._SKIP_TAGS:
            self._skip_stack.append(t)
            return
        if self._skip_stack:
            return
        if t == "tr":
            self._in_tr = True
            self._row_cells = []
        elif t in ("td", "th"):
            self._in_cell = True
            self._cell_buf = []
        elif t in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            for idx in range(len(self._skip_stack) - 1, -1, -1):
                if self._skip_stack[idx] == t:
                    del self._skip_stack[idx:]
                    break
            return
        if self._skip_stack:
            return
        if t in ("td", "th") and self._in_cell:
            cell_text = " ".join("".join(self._cell_buf).split())
            self._row_cells.append(cell_text)
            self._cell_buf = []
            self._in_cell = False
        elif t == "tr" and self._in_tr:
            if any(self._row_cells):
                self._parts.append("\n" + " | ".join(self._row_cells) + "\n")
            self._row_cells = []
            self._in_tr = False
        elif t in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        if self._in_cell:
            self._cell_buf.append(data)
        else:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        compact: list[str] = []
        prev_blank = False
        for line in lines:
            if not line:
                if compact and not prev_blank:
                    compact.append("")
                prev_blank = True
            else:
                compact.append(line)
                prev_blank = False
        while compact and not compact[-1]:
            compact.pop()
        return "\n".join(compact)


def html_to_text(html: str) -> str:
    """Extract readable plain text from `html`, removing `<head>`/`<script>`/`<style>` and formatting tables."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return parser.get_text()


def _is_domain_blocked(host: str, blocked: tuple[str, ...]) -> bool:
    for dom in blocked:
        d = dom.strip().lower().rstrip(".")
        if host == d or host.endswith("." + d):
            return True
    return False


def _is_allowed_content_type(mime: str) -> bool:
    if not mime:
        return True
    if mime.startswith("text/"):
        return True
    if mime in _ALLOWED_MIME:
        return True
    return mime.endswith(("+json", "+xml"))


def _is_html_bytes(mime: str, raw_bytes: bytes) -> bool:
    if mime in ("text/html", "application/xhtml+xml"):
        return True
    if not mime:
        head = raw_bytes[:500].decode("ascii", errors="ignore").lower()
        return "<html" in head or "<!doctype html" in head
    return False


def _try_decode_declared(raw_bytes: bytes, charset: str) -> str | None:
    """Decode `raw_bytes` with a declared charset, returning None on invalid or non-text codecs."""
    try:
        codecs.lookup(charset)
        return raw_bytes.decode(charset, errors="replace")
    except (LookupError, UnicodeError):
        return None


def _decode_body(raw_bytes: bytes, content_type: str, *, is_html: bool, truncated: bool) -> str:
    """Decode raw HTTP bytes using BOM, header charset, HTML meta charset, UTF-8, or windows-1252.

    Avoids `requests`' Latin-1 fallback for `text/*` without a charset, falls
    through on unknown or non-text codecs (including `LookupError` and
    `UnicodeError` during lookup or decoding), and tolerates a cut trailing
    UTF-8 sequence when `truncated` is True.
    """
    for bom, codec in _BOMS:
        if raw_bytes.startswith(bom):
            return raw_bytes[len(bom) :].decode(codec, errors="replace")

    hdr_match = _HEADER_CHARSET_RE.search(content_type)
    if hdr_match is not None:
        decoded = _try_decode_declared(raw_bytes, hdr_match.group(1))
        if decoded is not None:
            return decoded

    if is_html:
        head_ascii = raw_bytes[:_META_SCAN_BYTES].decode("ascii", errors="ignore")
        for meta_match in _META_CHARSET_RE.finditer(head_ascii):
            decoded = _try_decode_declared(raw_bytes, meta_match.group(1))
            if decoded is not None:
                return decoded

    try:
        if truncated:
            return codecs.getincrementaldecoder("utf-8")("strict").decode(raw_bytes, final=False)
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("windows-1252", errors="replace")


def _no_netrc_auth(req: requests.PreparedRequest) -> requests.PreparedRequest:
    """No-op auth hook that prevents `requests` from reading credentials from `~/.netrc`."""
    return req


def _prepare_url(url: str) -> str:
    """Normalize `url` via `requests` until stable (at most 4 passes), or raise `PageRefused`."""
    if not isinstance(url, str) or not url.strip():
        raise PageRefused("URL is empty", reason="scheme")
    current = url
    for _ in range(4):
        try:
            prepared = requests.Request("GET", current).prepare().url
        except (requests.RequestException, ValueError) as exc:
            raise PageRefused("URL could not be prepared", reason="scheme") from exc
        if not prepared:
            raise PageRefused("URL could not be prepared", reason="scheme")
        if prepared == current:
            return prepared
        current = prepared
    raise PageRefused("URL did not stabilize during preparation", reason="scheme")


def _safe_close(resp: requests.Response) -> None:
    if getattr(resp, "raw", None) is not None:
        resp.close()


class PageReader:
    """Thread-safe HTTP page reader with robots caching, per-host pacing, and address checks.

    Designed to be shared across worker threads (`asyncio.to_thread`) for the
    lifetime of a bot instance. Internal locks protect only cache/timestamp
    lookups and are never held during DNS, sleeps, or HTTP calls.
    """

    def __init__(
        self,
        rules: AccessRules,
        *,
        http_get: Callable[..., requests.Response] | None = None,
        resolve: Callable[..., list[Any]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._rules = rules
        self._http_get = http_get
        self._resolve = resolve
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._robots_cache: dict[tuple[str, str], tuple[str, str | None]] = {}
        self._next_allowed: dict[str, float] = {}

    def _get(self, url: str, **kwargs: Any) -> requests.Response:
        fn = self._http_get if self._http_get is not None else requests.get
        return fn(url, **kwargs)

    def _resolve_host(self, host: str, port: int) -> list[Any]:
        fn = self._resolve if self._resolve is not None else socket.getaddrinfo
        return fn(host, port, type=socket.SOCK_STREAM)

    def _headers(self) -> dict[str, str]:
        return {
            "User-Agent": self._rules.user_agent,
            "Accept": (
                "text/html, text/plain, application/json, text/csv, application/xml, text/xml;q=0.9"
            ),
        }

    def _check_deadline(self, deadline: float, attempts: int) -> float:
        remaining = deadline - self._clock()
        if remaining <= 0.0:
            raise PageError("page read timed out", attempts=attempts)
        return remaining

    def _pace_host(self, host: str, deadline: float, attempts: int) -> None:
        with self._lock:
            now = self._clock()
            ready_at = self._next_allowed.get(host, now)
            wait = max(0.0, ready_at - now)
            scheduled = now + wait
            if scheduled >= deadline:
                raise PageError("page read timed out", attempts=attempts)
            self._next_allowed[host] = scheduled + _HOST_INTERVAL_S
        if wait > 0.0:
            self._sleep(wait)

    def _validate_url(self, url: str, attempts: int) -> tuple[str, str, str]:
        """Validate scheme, credentials, port, domain blocklist, and public IP resolution.

        Returns `(scheme, host, path_with_query)`. Raises `PageRefused` or `PageError`.
        """
        parsed = urllib.parse.urlsplit(url)
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https"):
            raise PageRefused(f"unsupported scheme {scheme!r}", reason="scheme")
        if parsed.username is not None or parsed.password is not None:
            raise PageRefused("URL credentials are not allowed", reason="scheme")
        try:
            port = parsed.port
        except ValueError as exc:
            raise PageRefused("invalid URL port", reason="scheme") from exc
        default_port = 80 if scheme == "http" else 443
        if port is not None and port != default_port:
            raise PageRefused("non-default ports are not allowed", reason="scheme")
        if not parsed.hostname:
            raise PageRefused("URL has no hostname", reason="scheme")

        host = parsed.hostname.lower().rstrip(".")
        if _is_domain_blocked(host, self._rules.blocked_domains):
            raise PageRefused(f"domain {host} is blocked", reason="blocked")

        # Direct IP literal check
        try:
            literal_ip = ipaddress.ip_address(host)
        except ValueError:
            literal_ip = None
        if literal_ip is not None:
            if not literal_ip.is_global:
                raise PageRefused("non-public IP address is refused", reason="private")
        else:
            try:
                infos = self._resolve_host(host, default_port)
            except OSError as exc:
                raise PageError("DNS lookup failed", attempts=attempts) from exc
            if not infos:
                raise PageError("DNS lookup returned no addresses", attempts=attempts)
            for info in infos:
                sockaddr = info[4]
                ip_str = sockaddr[0]
                try:
                    addr = ipaddress.ip_address(ip_str)
                except ValueError as exc:
                    raise PageRefused("invalid resolved IP address", reason="private") from exc
                if not addr.is_global:
                    raise PageRefused("host resolves to a non-public IP address", reason="private")

        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        return scheme, host, path

    def _check_robots(
        self, url: str, scheme: str, host: str, path: str, deadline: float, attempts: int
    ) -> None:
        for prefix in self._rules.api_prefixes:
            if url.startswith(prefix):
                return

        cache_key = (scheme, host)
        with self._lock:
            cached = self._robots_cache.get(cache_key)

        if cached is None:
            cached = self._fetch_robots(scheme, host, deadline, attempts)
            with self._lock:
                self._robots_cache[cache_key] = cached

        state, txt = cached
        if state == "allow":
            return
        if state == "refuse" or txt is None:
            raise PageRefused(f"robots.txt unavailable or refused on {host}", reason="robots")

        if not robots_allows(txt, self._rules.user_agent, path):
            raise PageRefused(f"robots.txt disallows path on {host}", reason="robots")

        groups = _parse_robots_groups(txt)
        for ai_name in self._rules.ai_names:
            ai_key = ai_name.strip().lower()
            if ai_key in groups and not _eval_robots_rules(groups[ai_key], path):
                raise PageRefused(
                    f"robots.txt disallows AI crawler {ai_name} on {host}",
                    reason="ai_robots",
                )

    def _fetch_robots(
        self, scheme: str, host: str, deadline: float, attempts: int
    ) -> tuple[str, str | None]:
        robots_url = f"{scheme}://{host}/robots.txt"
        remaining = self._check_deadline(deadline, attempts)
        self._pace_host(host, deadline, attempts)
        remaining = self._check_deadline(deadline, attempts)
        timeout = (min(_CONNECT_TIMEOUT_S, remaining), min(_READ_TIMEOUT_S, remaining))
        try:
            resp = self._get(
                robots_url,
                headers=self._headers(),
                timeout=timeout,
                allow_redirects=False,
                stream=True,
                auth=_no_netrc_auth,
            )
        except requests.RequestException:
            return ("refuse", None)
        except OSError:
            return ("refuse", None)

        if resp.status_code in (404, 410):
            _safe_close(resp)
            return ("allow", None)
        if resp.status_code != 200:
            _safe_close(resp)
            return ("refuse", None)

        content_type = resp.headers.get("Content-Type", "")
        try:
            raw_bytes, truncated = self._read_stream(
                resp, max_bytes=_MAX_ROBOTS_BYTES, deadline=deadline, attempts=attempts
            )
        except PageError:
            if self._clock() >= deadline:
                raise
            return ("refuse", None)
        except (_RetryableFetchError, requests.RequestException, OSError):
            return ("refuse", None)

        txt = _decode_body(raw_bytes, content_type, is_html=False, truncated=truncated)
        return ("txt", txt)

    def _fetch_once(self, url: str, deadline: float, attempts: int) -> requests.Response:
        scheme, host, path = self._validate_url(url, attempts)
        self._check_robots(url, scheme, host, path, deadline, attempts)
        self._pace_host(host, deadline, attempts)
        remaining = self._check_deadline(deadline, attempts)
        timeout = (min(_CONNECT_TIMEOUT_S, remaining), min(_READ_TIMEOUT_S, remaining))
        try:
            return self._get(
                url,
                headers=self._headers(),
                timeout=timeout,
                allow_redirects=False,
                stream=True,
                auth=_no_netrc_auth,
            )
        except requests.Timeout as exc:
            raise PageError("request timed out", attempts=attempts) from exc
        except (requests.ConnectionError, OSError) as exc:
            raise _RetryableFetchError("connection failed") from exc
        except requests.RequestException as exc:
            raise PageError(f"request failed ({type(exc).__name__})", attempts=attempts) from exc

    def _read_stream(
        self,
        resp: requests.Response,
        *,
        max_bytes: int,
        deadline: float,
        attempts: int,
    ) -> tuple[bytes, bool]:
        chunks: list[bytes] = []
        total = 0
        truncated = False
        try:
            raw = getattr(resp, "raw", None)
            if raw is not None:
                while True:
                    self._check_deadline(deadline, attempts)
                    try:
                        chunk = raw.read1(_CHUNK_SIZE, decode_content=True)
                    except (
                        urllib3.exceptions.ReadTimeoutError,
                        urllib3.exceptions.TimeoutError,
                    ) as exc:
                        raise requests.Timeout("read timed out") from exc
                    except urllib3.exceptions.HTTPError as exc:
                        raise requests.ConnectionError("read failed") from exc
                    self._check_deadline(deadline, attempts)
                    if not chunk:
                        break
                    if total + len(chunk) > max_bytes:
                        keep = max_bytes - total
                        if keep > 0:
                            chunks.append(chunk[:keep])
                        truncated = True
                        break
                    chunks.append(chunk)
                    total += len(chunk)
            else:
                self._check_deadline(deadline, attempts)
                content = resp.content
                if content:
                    if len(content) > max_bytes:
                        chunks.append(content[:max_bytes])
                        truncated = True
                    else:
                        chunks.append(content)
        except PageError:
            raise
        except requests.Timeout as exc:
            raise PageError("read timed out", attempts=attempts) from exc
        except (requests.ConnectionError, OSError) as exc:
            raise _RetryableFetchError("connection dropped while reading") from exc
        except requests.RequestException as exc:
            raise PageError(f"read failed ({type(exc).__name__})", attempts=attempts) from exc
        finally:
            _safe_close(resp)
        return b"".join(chunks), truncated

    def read(self, url: str) -> Page:
        """Fetch one URL safely within 30 seconds, following up to 5 redirects.

        Normalizes every hop with `requests.Request("GET", url).prepare().url`
        before validating host, IP, API prefixes, and robots.txt, retries once
        after 2 s on connection errors or HTTP 502/503, caps downloads at 3 MB,
        decodes bytes without trusting Latin-1 guesses, and converts HTML to
        plain text. Returns a `Page` or raises `PageRefused` or `PageError`.
        """
        deadline = self._clock() + _TOTAL_BUDGET_S
        current_url = url
        redirects = 0
        attempts = 1

        while True:
            self._check_deadline(deadline, attempts)
            current_url = _prepare_url(current_url)
            try:
                resp = self._fetch_once(current_url, deadline, attempts)
            except _RetryableFetchError as exc:
                if attempts >= 2:
                    raise PageError(str(exc), attempts=attempts) from exc
                if self._clock() + _RETRY_DELAY_S >= deadline:
                    raise PageError("page read timed out", attempts=attempts) from exc
                self._sleep(_RETRY_DELAY_S)
                attempts += 1
                continue

            status = resp.status_code
            if status in _REDIRECT_STATUSES:
                location = resp.headers.get("Location")
                _safe_close(resp)
                if not location:
                    raise PageError(f"HTTP {status} without Location", attempts=attempts)
                redirects += 1
                if redirects > _MAX_REDIRECTS:
                    raise PageError("too many redirects", attempts=attempts)
                current_url = urllib.parse.urljoin(current_url, location)
                continue

            if status in _RETRY_STATUSES:
                _safe_close(resp)
                if attempts >= 2:
                    raise PageError(f"HTTP {status}", attempts=attempts)
                if self._clock() + _RETRY_DELAY_S >= deadline:
                    raise PageError("page read timed out", attempts=attempts)
                self._sleep(_RETRY_DELAY_S)
                attempts += 1
                continue

            if status != 200:
                _safe_close(resp)
                raise PageError(f"HTTP {status}", attempts=attempts)

            content_type = resp.headers.get("Content-Type", "")
            mime = content_type.split(";", 1)[0].strip().lower()
            if not _is_allowed_content_type(mime):
                _safe_close(resp)
                raise PageError(f"unsupported type {mime}", attempts=attempts)

            try:
                raw_bytes, truncated = self._read_stream(
                    resp, max_bytes=_MAX_BYTES, deadline=deadline, attempts=attempts
                )
            except _RetryableFetchError as exc:
                if attempts >= 2:
                    raise PageError(str(exc), attempts=attempts) from exc
                if self._clock() + _RETRY_DELAY_S >= deadline:
                    raise PageError("page read timed out", attempts=attempts) from exc
                self._sleep(_RETRY_DELAY_S)
                attempts += 1
                continue

            is_html = _is_html_bytes(mime, raw_bytes)
            raw_text = _decode_body(raw_bytes, content_type, is_html=is_html, truncated=truncated)
            if is_html:
                text = html_to_text(raw_text)
                if len(text) < _MIN_HTML_TEXT_CHARS:
                    raise PageError("page has almost no text", attempts=attempts)
            else:
                text = raw_text

            return Page(url=current_url, text=text, truncated=truncated, attempts=attempts)


class _RetryableFetchError(RuntimeError):
    """Internal marker for connection failures eligible for one retry."""
