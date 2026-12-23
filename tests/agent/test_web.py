from __future__ import annotations

import socket
import unittest
from typing import Any
from unittest.mock import patch

import requests

from agent.web import (
    AccessRules,
    PageError,
    PageReader,
    PageRefused,
    html_to_text,
    robots_allows,
)


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


def _fake_resp(
    status: int = 200,
    body: str | bytes = "",
    *,
    content_type: str = "text/plain",
    headers: dict[str, str] | None = None,
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status
    resp._content = body.encode("utf-8") if isinstance(body, str) else body
    resp.encoding = "utf-8"
    resp.headers["Content-Type"] = content_type
    if headers:
        resp.headers.update(headers)
    return resp


def _public_resolve(host: str, port: int, **kwargs: Any) -> list[Any]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


class _VirtualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.now += delay


class TestWeb(unittest.TestCase):
    def setUp(self) -> None:
        self._p1 = patch.object(socket.socket, "connect", _block_network)
        self._p2 = patch.object(socket.socket, "connect_ex", _block_network)
        self._p3 = patch.object(socket, "getaddrinfo", _block_network)
        self._p1.start()
        self._p2.start()
        self._p3.start()
        self.rules = AccessRules(
            user_agent="forecast-research-bot/1.0",
            ai_names=("gptbot", "claudebot"),
            blocked_domains=("metaculus.com", "kalshi.com", "stlouisfed.org"),
            api_prefixes=("https://api.example.org/v1/",),
        )

    def tearDown(self) -> None:
        self._p3.stop()
        self._p2.stop()
        self._p1.stop()

    def test_robots_rfc9309_matching_and_reader_ai_group(self) -> None:
        robots_txt = "\n".join(
            [
                "User-agent: *",
                "Disallow: /private",
                "Allow: /private/ok",
                "Disallow: /*?q=",
                "Disallow: /*.csv$",
                "",
                "User-agent: GPTBot",
                "Disallow: /",
            ]
        )
        self.assertTrue(robots_allows(robots_txt, "x", "/a"))
        self.assertFalse(robots_allows(robots_txt, "x", "/private/1"))
        self.assertTrue(robots_allows(robots_txt, "x", "/private/ok/2"))
        self.assertFalse(robots_allows(robots_txt, "x", "/s?q=1"))
        self.assertFalse(robots_allows(robots_txt, "x", "/d.csv"))
        self.assertTrue(robots_allows(robots_txt, "x", "/d.csv?x=1"))
        self.assertFalse(robots_allows(robots_txt, "gptbot", "/a"))

        clock = _VirtualClock()

        def fake_get(url: str, **kwargs: Any) -> requests.Response:
            if url.endswith("/robots.txt"):
                return _fake_resp(200, robots_txt)
            return _fake_resp(200, "hello")

        reader = PageReader(
            self.rules, http_get=fake_get, resolve=_public_resolve, clock=clock, sleep=clock.sleep
        )
        with self.assertRaises(PageRefused) as ctx:
            reader.read("https://example.org/a")
        self.assertEqual(ctx.exception.reason, "ai_robots")

    def test_robots_status_codes(self) -> None:
        for status_or_exc, allowed in (
            (404, True),
            (403, False),
            (500, False),
            (requests.Timeout("slow"), False),
        ):
            with self.subTest(case=status_or_exc):
                clock = _VirtualClock()

                def fake_get(
                    url: str,
                    *,
                    _case: Any = status_or_exc,
                    **kwargs: Any,
                ) -> requests.Response:
                    if url.endswith("/robots.txt"):
                        if isinstance(_case, Exception):
                            raise _case
                        return _fake_resp(_case, "")
                    return _fake_resp(200, "plain text body")

                reader = PageReader(
                    self.rules,
                    http_get=fake_get,
                    resolve=_public_resolve,
                    clock=clock,
                    sleep=clock.sleep,
                )
                if allowed:
                    page = reader.read("https://example.org/data.txt")
                    self.assertEqual(page.text, "plain text body")
                else:
                    with self.assertRaises(PageRefused) as ctx:
                        reader.read("https://example.org/data.txt")
                    self.assertEqual(ctx.exception.reason, "robots")

    def test_address_safety_refuses_without_request(self) -> None:
        called = {"n": 0}

        def should_not_fetch(url: str, **kwargs: Any) -> requests.Response:
            called["n"] += 1
            return _fake_resp(200, "nope")

        def custom_resolve(host: str, port: int, **kwargs: Any) -> list[Any]:
            if host == "priv.example":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", port))]
            if host == "mixed.example":
                return [
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.2", port)),
                ]
            return _public_resolve(host, port)

        clock = _VirtualClock()
        reader = PageReader(
            self.rules,
            http_get=should_not_fetch,
            resolve=custom_resolve,
            clock=clock,
            sleep=clock.sleep,
        )
        for bad_url in (
            "file:///etc/passwd",
            "http://127.0.0.1/",
            "http://localhost:8080",
            "https://priv.example/a",
            "https://mixed.example/a",
            "https://a:b@example.org/",
            "https://www.metaculus.com/q/1",
            "https://api.kalshi.com/x",
        ):
            with self.subTest(url=bad_url), self.assertRaises(PageRefused):
                reader.read(bad_url)
        self.assertEqual(called["n"], 0)

    def test_redirects_api_prefix_and_time_budget(self) -> None:
        # Redirect to private IP / blocked domain / 6 redirects
        for target, exc_type in (
            ("http://169.254.169.254/", PageRefused),
            ("https://metaculus.com/q/1", PageRefused),
            ("loop", PageError),
        ):
            with self.subTest(target=target):
                clock = _VirtualClock()

                def fake_redir(url: str, *, _t: str = target, **kwargs: Any) -> requests.Response:
                    if url.endswith("/robots.txt"):
                        return _fake_resp(404, "")
                    if _t == "loop":
                        return _fake_resp(302, "", headers={"Location": "/next"})
                    return _fake_resp(302, "", headers={"Location": _t})

                reader = PageReader(
                    self.rules,
                    http_get=fake_redir,
                    resolve=_public_resolve,
                    clock=clock,
                    sleep=clock.sleep,
                )
                with self.assertRaises(exc_type):
                    reader.read("https://example.org/start")

        # API prefix skips robots; same host outside prefix requests robots
        requested: list[str] = []
        clock2 = _VirtualClock()

        def track_get(url: str, **kwargs: Any) -> requests.Response:
            requested.append(url)
            if url.endswith("/robots.txt"):
                return _fake_resp(404, "")
            return _fake_resp(200, '{"ok": true}', content_type="application/json")

        reader2 = PageReader(
            self.rules,
            http_get=track_get,
            resolve=_public_resolve,
            clock=clock2,
            sleep=clock2.sleep,
        )
        reader2.read("https://api.example.org/v1/rates")
        self.assertEqual(requested, ["https://api.example.org/v1/rates"])
        reader2.read("https://api.example.org/other")
        self.assertIn("https://api.example.org/robots.txt", requested)

        # Five slow redirects exceed 30s total budget
        clock3 = _VirtualClock()

        def slow_redir(url: str, **kwargs: Any) -> requests.Response:
            if url.endswith("/robots.txt"):
                return _fake_resp(404, "")
            clock3.now += 8.0
            return _fake_resp(302, "", headers={"Location": "https://example.org/hop"})

        reader3 = PageReader(
            self.rules,
            http_get=slow_redir,
            resolve=_public_resolve,
            clock=clock3,
            sleep=clock3.sleep,
        )
        with self.assertRaises(PageError):
            reader3.read("https://example.org/start")
        self.assertLessEqual(clock3.now, 35.0)

    def test_retry_empty_html_and_html_to_text(self) -> None:
        # 503 then 200 -> attempts=2
        clock = _VirtualClock()
        calls = {"n": 0}

        def flakey(url: str, **kwargs: Any) -> requests.Response:
            if url.endswith("/robots.txt"):
                return _fake_resp(404, "")
            calls["n"] += 1
            if calls["n"] == 1:
                return _fake_resp(503, "busy")
            return _fake_resp(200, "recovered text")

        reader = PageReader(
            self.rules, http_get=flakey, resolve=_public_resolve, clock=clock, sleep=clock.sleep
        )
        page = reader.read("https://example.org/x")
        self.assertEqual(page.attempts, 2)
        self.assertEqual(page.text, "recovered text")

        # 503 twice -> PageError(attempts=2); 404 -> PageError(attempts=1)
        clock2 = _VirtualClock()
        reader_503 = PageReader(
            self.rules,
            http_get=lambda u, **kw: _fake_resp(404 if u.endswith("/robots.txt") else 503, ""),
            resolve=_public_resolve,
            clock=clock2,
            sleep=clock2.sleep,
        )
        with self.assertRaises(PageError) as ctx_503:
            reader_503.read("https://example.org/down")
        self.assertEqual(ctx_503.exception.attempts, 2)

        clock3 = _VirtualClock()
        reader_404 = PageReader(
            self.rules,
            http_get=lambda u, **kw: _fake_resp(404, ""),
            resolve=_public_resolve,
            clock=clock3,
            sleep=clock3.sleep,
        )
        with self.assertRaises(PageError) as ctx_404:
            reader_404.read("https://example.org/missing")
        self.assertEqual(ctx_404.exception.attempts, 1)

        # HTML with only script -> PageError
        clock4 = _VirtualClock()
        reader_empty = PageReader(
            self.rules,
            http_get=lambda u, **kw: (
                _fake_resp(404, "")
                if u.endswith("/robots.txt")
                else _fake_resp(
                    200,
                    "<html><body><script>var a=1;</script></body></html>",
                    content_type="text/html",
                )
            ),
            resolve=_public_resolve,
            clock=clock4,
            sleep=clock4.sleep,
        )
        with self.assertRaises(PageError):
            reader_empty.read("https://example.org/empty")

        # html_to_text
        cleaned = html_to_text(
            "<head><title>T</title></head><p>A&amp;B</p><script>x</script>"
            "<table><tr><td>1</td><td>2</td></tr></table>"
        )
        self.assertIn("A&B", cleaned)
        self.assertIn("1 | 2", cleaned)
        self.assertNotIn("x", cleaned)
        self.assertNotIn("T", cleaned)

    def test_prepared_url_blocks_backslash_and_dotdot_bypasses(self) -> None:
        # Backslash host confusion: refused directly and as a redirect target
        for bad_url in (
            r"http://127.0.0.1\x.example.org/",
            r"http://www.metaculus.com\x.example.org/",
        ):
            with self.subTest(direct=bad_url):
                called = {"n": 0}
                clock = _VirtualClock()

                def should_not_call(
                    url: str, *, _called: dict[str, int] = called, **kwargs: Any
                ) -> requests.Response:
                    _called["n"] += 1
                    return _fake_resp(200, "nope")

                reader = PageReader(
                    self.rules,
                    http_get=should_not_call,
                    resolve=_public_resolve,
                    clock=clock,
                    sleep=clock.sleep,
                )
                with self.assertRaises(PageRefused):
                    reader.read(bad_url)
                self.assertEqual(called["n"], 0)

            with self.subTest(redirect=bad_url):
                fetched: list[str] = []
                clock = _VirtualClock()

                def fake_redir(
                    url: str,
                    *,
                    _target: str = bad_url,
                    _fetched: list[str] = fetched,
                    **kwargs: Any,
                ) -> requests.Response:
                    _fetched.append(url)
                    if url.endswith("/robots.txt"):
                        return _fake_resp(404, "")
                    return _fake_resp(302, "", headers={"Location": _target})

                reader = PageReader(
                    self.rules,
                    http_get=fake_redir,
                    resolve=_public_resolve,
                    clock=clock,
                    sleep=clock.sleep,
                )
                with self.assertRaises(PageRefused):
                    reader.read("https://example.org/start")
                self.assertEqual(
                    fetched,
                    ["https://example.org/robots.txt", "https://example.org/start"],
                )

        # Dot-dot path cannot bypass robots Disallow: /private
        fetched_dotdot: list[str] = []
        clock_dd = _VirtualClock()

        def fake_dotdot(url: str, **kwargs: Any) -> requests.Response:
            fetched_dotdot.append(url)
            if url.endswith("/robots.txt"):
                return _fake_resp(200, "User-agent: *\nDisallow: /private\n")
            return _fake_resp(200, "secret")

        reader_dd = PageReader(
            self.rules,
            http_get=fake_dotdot,
            resolve=_public_resolve,
            clock=clock_dd,
            sleep=clock_dd.sleep,
        )
        with self.assertRaises(PageRefused) as ctx_dd:
            reader_dd.read("https://a.org/x/../private/1")
        self.assertEqual(ctx_dd.exception.reason, "robots")
        self.assertEqual(fetched_dotdot, ["https://a.org/robots.txt"])

        # API prefix followed by ../private/1 must request robots.txt
        fetched_api: list[str] = []
        clock_api = _VirtualClock()

        def fake_api(url: str, **kwargs: Any) -> requests.Response:
            fetched_api.append(url)
            if url.endswith("/robots.txt"):
                return _fake_resp(200, "User-agent: *\nDisallow: /private\n")
            return _fake_resp(200, "secret")

        reader_api = PageReader(
            self.rules,
            http_get=fake_api,
            resolve=_public_resolve,
            clock=clock_api,
            sleep=clock_api.sleep,
        )
        with self.assertRaises(PageRefused):
            reader_api.read("https://api.example.org/v1/../private/1")
        self.assertEqual(fetched_api, ["https://api.example.org/robots.txt"])

        # Unpreparable URL raises PageRefused with reason "scheme"
        clock_bad = _VirtualClock()
        reader_bad = PageReader(
            self.rules,
            http_get=lambda u, **kw: _fake_resp(200, "nope"),
            resolve=_public_resolve,
            clock=clock_bad,
            sleep=clock_bad.sleep,
        )
        with self.assertRaises(PageRefused) as ctx_bad:
            reader_bad.read("http://bad host/path")
        self.assertEqual(ctx_bad.exception.reason, "scheme")

        # Percent-encoded dot-dot segments stabilize across passes and cannot bypass robots or API prefixes
        for encoded_url in (
            "https://a.org/x/%2e%2e/private/1",
            "https://a.org/x/.%2e/private/1",
        ):
            with self.subTest(encoded=encoded_url):
                seen_enc: list[str] = []
                clock_enc = _VirtualClock()

                def fake_enc(
                    url: str, *, _seen: list[str] = seen_enc, **kwargs: Any
                ) -> requests.Response:
                    _seen.append(url)
                    if url.endswith("/robots.txt"):
                        return _fake_resp(200, "User-agent: *\nDisallow: /private\n")
                    return _fake_resp(200, "secret")

                reader_enc = PageReader(
                    self.rules,
                    http_get=fake_enc,
                    resolve=_public_resolve,
                    clock=clock_enc,
                    sleep=clock_enc.sleep,
                )
                with self.assertRaises(PageRefused) as ctx_enc:
                    reader_enc.read(encoded_url)
                self.assertEqual(ctx_enc.exception.reason, "robots")
                self.assertEqual(seen_enc, ["https://a.org/robots.txt"])

        seen_api_enc: list[str] = []
        clock_api_enc = _VirtualClock()

        def fake_api_enc(url: str, **kwargs: Any) -> requests.Response:
            seen_api_enc.append(url)
            if url.endswith("/robots.txt"):
                return _fake_resp(200, "User-agent: *\nDisallow: /private\n")
            return _fake_resp(200, "secret")

        reader_api_enc = PageReader(
            self.rules,
            http_get=fake_api_enc,
            resolve=_public_resolve,
            clock=clock_api_enc,
            sleep=clock_api_enc.sleep,
        )
        with self.assertRaises(PageRefused):
            reader_api_enc.read("https://api.example.org/v1/%2e%2e/private/1")
        self.assertEqual(seen_api_enc, ["https://api.example.org/robots.txt"])

        # URL that keeps changing past 4 prepare() passes raises PageRefused(reason="scheme")
        from agent.web import _prepare_url

        pass_n = {"n": 0}

        class _ChangingPrep:
            def __init__(self, n: int) -> None:
                self.url = f"https://example.org/step/{n}"

        class _ChangingReq:
            def __init__(self, method: str, url: str) -> None:
                pass_n["n"] += 1
                self._n = pass_n["n"]

            def prepare(self) -> _ChangingPrep:
                return _ChangingPrep(self._n)

        with patch("agent.web.requests.Request", new=_ChangingReq):
            with self.assertRaises(PageRefused) as ctx_unstable:
                _prepare_url("https://example.org/step/0")
            self.assertEqual(ctx_unstable.exception.reason, "scheme")
            self.assertEqual(pass_n["n"], 4)

    def test_body_encoding_bom_header_meta_utf8_and_fallback(self) -> None:
        def _raw_resp(raw: bytes, content_type: str) -> requests.Response:
            resp = requests.Response()
            resp.status_code = 200
            resp._content = raw
            # Mimic requests' default Latin-1 guess for text/* without charset
            resp.encoding = "ISO-8859-1"
            resp.headers["Content-Type"] = content_type
            return resp

        # 1. UTF-8 with no charset in header
        clock1 = _VirtualClock()
        utf8_text = "Temp: 25°C — café"
        reader1 = PageReader(
            self.rules,
            http_get=lambda u, **kw: (
                _fake_resp(404, "")
                if u.endswith("/robots.txt")
                else _raw_resp(utf8_text.encode("utf-8"), "text/plain")
            ),
            resolve=_public_resolve,
            clock=clock1,
            sleep=clock1.sleep,
        )
        self.assertEqual(reader1.read("https://example.org/u").text, utf8_text)

        # 2. UTF-8 with byte order mark (stripped cleanly)
        clock2 = _VirtualClock()
        bom_bytes = b"\xef\xbb\xbf" + "Federal Reserve — 5%".encode()
        reader2 = PageReader(
            self.rules,
            http_get=lambda u, **kw: (
                _fake_resp(404, "")
                if u.endswith("/robots.txt")
                else _raw_resp(bom_bytes, "text/plain")
            ),
            resolve=_public_resolve,
            clock=clock2,
            sleep=clock2.sleep,
        )
        bom_page = reader2.read("https://example.org/bom")
        self.assertEqual(bom_page.text, "Federal Reserve — 5%")
        self.assertFalse(bom_page.text.startswith("\ufeff"))
        self.assertNotIn("ï»¿", bom_page.text)

        # 3. HTML meta charset windows-1252 (with no header charset)
        clock3 = _VirtualClock()
        meta_html = (
            '<html><head><meta charset="windows-1252"></head><body><p>'
            + "Caf\xe9 \u2014 forecast data " * 20
            + "</p></body></html>"
        ).encode("windows-1252")
        reader3 = PageReader(
            self.rules,
            http_get=lambda u, **kw: (
                _fake_resp(404, "")
                if u.endswith("/robots.txt")
                else _raw_resp(meta_html, "text/html")
            ),
            resolve=_public_resolve,
            clock=clock3,
            sleep=clock3.sleep,
        )
        meta_page = reader3.read("https://example.org/win")
        self.assertIn("Café — forecast data", meta_page.text)

        # 4. Unknown charset name in header falls through to UTF-8
        clock4 = _VirtualClock()
        reader4 = PageReader(
            self.rules,
            http_get=lambda u, **kw: (
                _fake_resp(404, "")
                if u.endswith("/robots.txt")
                else _raw_resp(utf8_text.encode("utf-8"), "text/plain; charset=bogus-encoding-999")
            ),
            resolve=_public_resolve,
            clock=clock4,
            sleep=clock4.sleep,
        )
        self.assertEqual(reader4.read("https://example.org/unk").text, utf8_text)

        # 5. Truncated UTF-8 stream cut mid-multibyte character still decodes as UTF-8
        from agent.web import _decode_body

        cut_utf8 = ("Temp: 25°C — café" + "a" * 100 + "é").encode("utf-8")[:-1]
        decoded_cut = _decode_body(cut_utf8, "text/plain", is_html=False, truncated=True)
        self.assertTrue(decoded_cut.startswith("Temp: 25°C — café"))

        # 6. Non-text and broken declared charsets fall through; utf-16 is accepted
        for bad_charset in ("hex", "rot13", "base64", "idna", "undefined"):
            with self.subTest(charset=bad_charset):
                decoded = _decode_body(
                    utf8_text.encode("utf-8"),
                    f"text/plain; charset={bad_charset}",
                    is_html=False,
                    truncated=False,
                )
                self.assertEqual(decoded, utf8_text)

        utf16_bytes = "Forecast 42°C".encode("utf-16-le")
        self.assertEqual(
            _decode_body(
                utf16_bytes, "text/plain; charset=utf-16-le", is_html=False, truncated=False
            ),
            "Forecast 42°C",
        )
        utf16_with_bom = "Forecast 42°C".encode("utf-16")
        self.assertEqual(
            _decode_body(
                utf16_with_bom[2:], "text/plain; charset=utf-16", is_html=False, truncated=False
            ),
            "Forecast 42°C",
        )

        # 7. Header charset and meta charset with encoding distinct from UTF-8 and windows-1252 (iso-8859-2)
        polish_text = "Łódź ąćęłńóśźż"
        polish_bytes = polish_text.encode("iso-8859-2")
        self.assertNotEqual(polish_bytes.decode("windows-1252", errors="replace"), polish_text)

        clock_hdr = _VirtualClock()
        reader_hdr = PageReader(
            self.rules,
            http_get=lambda u, **kw: (
                _fake_resp(404, "")
                if u.endswith("/robots.txt")
                else _raw_resp(polish_bytes, "text/plain; charset=iso-8859-2")
            ),
            resolve=_public_resolve,
            clock=clock_hdr,
            sleep=clock_hdr.sleep,
        )
        self.assertEqual(reader_hdr.read("https://example.org/pl").text, polish_text)

        clock_meta = _VirtualClock()
        polish_html = (
            '<html><head><meta charset="iso-8859-2"></head><body><p>'
            + (polish_text + " forecast data ") * 15
            + "</p></body></html>"
        ).encode("iso-8859-2")
        reader_meta = PageReader(
            self.rules,
            http_get=lambda u, **kw: (
                _fake_resp(404, "")
                if u.endswith("/robots.txt")
                else _raw_resp(polish_html, "text/html")
            ),
            resolve=_public_resolve,
            clock=clock_meta,
            sleep=clock_meta.sleep,
        )
        self.assertIn(polish_text, reader_meta.read("https://example.org/pl.html").text)

    def test_unclosed_head_ended_by_body_tag(self) -> None:
        cleaned = html_to_text("<html><head><title>T</title><body><p>long text</p></body></html>")
        self.assertEqual(cleaned, "long text")
        self.assertNotIn("T", cleaned)

    def test_robots_streaming_size_cap_and_time_limit(self) -> None:
        # 1. Longer than 500 KB is cut at 500 KB and still obeyed (streamed via raw.read1)
        chunks_read = {"n": 0}

        class _FakeRaw:
            def __init__(self, chunk_iter: Any) -> None:
                self._it = iter(chunk_iter())

            def read1(self, amt: int | None = None, decode_content: bool = True) -> bytes:
                try:
                    return next(self._it)
                except StopIteration:
                    return b""

            def close(self) -> None:
                return None

            def release_conn(self) -> None:
                return None

        class _StreamingResp(requests.Response):
            def __init__(self, chunk_iter: Any, content_type: str = "text/plain") -> None:
                super().__init__()
                self.status_code = 200
                self.headers["Content-Type"] = content_type
                self.raw = _FakeRaw(chunk_iter)

        def big_chunks() -> Any:
            chunks_read["n"] += 1
            yield b"User-agent: *\nDisallow: /secret\n"
            for _ in range(20):
                chunks_read["n"] += 1
                yield b"#" + (b"x" * 65_534) + b"\n"

        clock1 = _VirtualClock()
        reader1 = PageReader(
            self.rules,
            http_get=lambda u, **kw: (
                _StreamingResp(big_chunks) if u.endswith("/robots.txt") else _fake_resp(200, "ok")
            ),
            resolve=_public_resolve,
            clock=clock1,
            sleep=clock1.sleep,
        )
        with self.assertRaises(PageRefused) as ctx1:
            reader1.read("https://example.org/secret")
        self.assertEqual(ctx1.exception.reason, "robots")
        self.assertLess(chunks_read["n"], 12)
        self.assertEqual(reader1.read("https://example.org/ok").text, "ok")

        # 2. Slow trickle body (1 byte per 1 s via raw.read1) stops at the 30 s limit
        clock2 = _VirtualClock()
        trickle_reads = {"n": 0}

        def trickle_chunks() -> Any:
            for _ in range(100):
                trickle_reads["n"] += 1
                clock2.now += 1.0
                yield b"a"

        reader2 = PageReader(
            self.rules,
            http_get=lambda u, **kw: (
                _fake_resp(404, "") if u.endswith("/robots.txt") else _StreamingResp(trickle_chunks)
            ),
            resolve=_public_resolve,
            clock=clock2,
            sleep=clock2.sleep,
        )
        with self.assertRaises(PageError):
            reader2.read("https://example.org/trickle")
        self.assertLessEqual(trickle_reads["n"], 30)
        self.assertLessEqual(clock2.now, 31.0)

        # 3. Slow robots.txt stops at the 30 s limit
        clock3 = _VirtualClock()
        slow_robots_reads = {"n": 0}

        def slow_robots() -> Any:
            for _ in range(10):
                slow_robots_reads["n"] += 1
                clock3.now += 10.0
                yield b"User-agent: *\n"

        reader3 = PageReader(
            self.rules,
            http_get=lambda u, **kw: (
                _StreamingResp(slow_robots) if u.endswith("/robots.txt") else _fake_resp(200, "ok")
            ),
            resolve=_public_resolve,
            clock=clock3,
            sleep=clock3.sleep,
        )
        with self.assertRaises(PageError):
            reader3.read("https://example.org/any")
        self.assertLessEqual(slow_robots_reads["n"], 4)

        # 4. Page over 3 MB is cut at 3 MB and marked truncated
        clock4 = _VirtualClock()

        def over_3mb_chunks() -> Any:
            for _ in range(52):
                yield b"a" * 65_536

        reader4 = PageReader(
            self.rules,
            http_get=lambda u, **kw: (
                _fake_resp(404, "")
                if u.endswith("/robots.txt")
                else _StreamingResp(over_3mb_chunks)
            ),
            resolve=_public_resolve,
            clock=clock4,
            sleep=clock4.sleep,
        )
        big_page = reader4.read("https://example.org/huge")
        self.assertTrue(big_page.truncated)
        self.assertEqual(len(big_page.text), 3 * 1024 * 1024)

    def test_unsupported_pdf_host_pacing_and_redirect_limit(self) -> None:
        # 1. application/pdf raises PageError
        clock_pdf = _VirtualClock()
        reader_pdf = PageReader(
            self.rules,
            http_get=lambda u, **kw: (
                _fake_resp(404, "")
                if u.endswith("/robots.txt")
                else _fake_resp(200, b"%PDF-1.7", content_type="application/pdf")
            ),
            resolve=_public_resolve,
            clock=clock_pdf,
            sleep=clock_pdf.sleep,
        )
        with self.assertRaises(PageError) as ctx_pdf:
            reader_pdf.read("https://example.org/doc.pdf")
        self.assertIn("unsupported type", str(ctx_pdf.exception))

        # 2. Two reads on one host are at least 2 s apart
        clock_pace = _VirtualClock()
        page_times: list[float] = []

        def track_time(url: str, **kwargs: Any) -> requests.Response:
            if url.endswith("/robots.txt"):
                return _fake_resp(404, "")
            page_times.append(clock_pace.now)
            return _fake_resp(200, "ok")

        reader_pace = PageReader(
            self.rules,
            http_get=track_time,
            resolve=_public_resolve,
            clock=clock_pace,
            sleep=clock_pace.sleep,
        )
        reader_pace.read("https://example.org/one")
        reader_pace.read("https://example.org/two")
        self.assertEqual(len(page_times), 2)
        self.assertGreaterEqual(page_times[1] - page_times[0], 2.0)

        # 3. Five redirects succeed; six redirects fail with PageError
        for total_hops, should_succeed in ((5, True), (6, False)):
            with self.subTest(hops=total_hops):
                clock_r = _VirtualClock()

                def redir_chain(
                    url: str, *, _hops: int = total_hops, **kwargs: Any
                ) -> requests.Response:
                    if url.endswith("/robots.txt"):
                        return _fake_resp(404, "")
                    if url.endswith("/start"):
                        return _fake_resp(302, "", headers={"Location": "/hop/1"})
                    if "/hop/" in url:
                        idx = int(url.rsplit("/", 1)[1])
                        if idx < _hops:
                            return _fake_resp(302, "", headers={"Location": f"/hop/{idx + 1}"})
                    return _fake_resp(200, "arrived")

                reader_r = PageReader(
                    self.rules,
                    http_get=redir_chain,
                    resolve=_public_resolve,
                    clock=clock_r,
                    sleep=clock_r.sleep,
                )
                if should_succeed:
                    page = reader_r.read("https://example.org/start")
                    self.assertEqual(page.text, "arrived")
                    self.assertEqual(page.url, "https://example.org/hop/5")
                else:
                    with self.assertRaises(PageError):
                        reader_r.read("https://example.org/start")

    def test_reader_never_sends_netrc_authorization_header(self) -> None:
        seen_headers: list[dict[str, str]] = []
        clock = _VirtualClock()

        def fake_send(
            adapter_self: Any,
            request: requests.PreparedRequest,
            **kwargs: Any,
        ) -> requests.Response:
            seen_headers.append(dict(request.headers))
            if (request.url or "").endswith("/robots.txt"):
                return _fake_resp(404, "")
            return _fake_resp(200, "public body")

        reader = PageReader(
            self.rules,
            http_get=None,
            resolve=_public_resolve,
            clock=clock,
            sleep=clock.sleep,
        )
        with (
            patch("requests.sessions.get_netrc_auth", return_value=("secret-user", "secret-pass")),
            patch("requests.adapters.HTTPAdapter.send", new=fake_send),
        ):
            page = reader.read("https://example.org/public")

        self.assertEqual(page.text, "public body")
        self.assertEqual(len(seen_headers), 2)
        for hdrs in seen_headers:
            lower_keys = {k.lower() for k in hdrs}
            self.assertNotIn("authorization", lower_keys)


if __name__ == "__main__":
    unittest.main()
