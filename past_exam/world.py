"""The world as it was on one past day: the only pages, search and FRED the bot can reach.

Official addresses answer like the real services, cut before the day. A few
static pages are added for the search, among them a true copy that is three
weeks old. Every other address is refused, so no request can leave this module.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from agent.fred import FredError, FredSeries
from agent.search import SearchHit
from agent.web import Page, PageError
from bench.items import WorldPage
from bench.localweb import LocalWeb
from past_exam.data import START, PublicData
from past_exam.pool import CURRENCY_NAMES, ECB_PAGE, KEV_FILE, TENOR_NAMES, TREASURY_PAGE

_NOT_FOUND = "page not found"
_FRANKFURTER_HOST = "api.frankfurter.dev"
_ECB_HOST = "www.ecb.europa.eu"
_ECB_INDEX = ECB_PAGE.replace("eurofxref-graph-{code}", "index")
_KEV_PAGE = "https://www.cisa.gov/known-exploited-vulnerabilities-catalog"
_TREASURY_PATH = re.compile(
    re.escape(urlsplit(TREASURY_PAGE).path).replace(r"\{year\}", r"(\d{4})")
)
_FRANKFURTER_PATH = re.compile(r"/v1/(latest|(\d{4}-\d{2}-\d{2})(\.\.(\d{4}-\d{2}-\d{2})?)?)")
# Invented sites with ordinary names: the bot ignored pages whose address looked like a placeholder.
# Nothing is ever requested from them, because every page is answered by this module.
DAILY_SITE = "https://www.euro-rates-and-yields.net"
ARCHIVE_SITE = "https://www.rates-and-yields-archive.net"
QUAKE_SITE = "https://www.monthly-quake-counts.net"
_TOO_EARLY = f"This copy holds data from {START} on only. Ask for a later start."
_ROWS_PER_QUERY = 300
_PAGE_DAYS = 90
_PAGE_ENTRIES = 20
_OLD_DAYS = 21
_MIN_MAGNITUDE = 5.0
_SERIES: dict[str, tuple[str, str]] = {
    "DGS3MO": ("3 Mo", "3-Month"),
    "DGS2": ("2 Yr", "2-Year"),
    "DGS10": ("10 Yr", "10-Year"),
    "DGS30": ("30 Yr", "30-Year"),
}
_MAX_VALUES = 1300
_YIELD_TYPE = "daily_treasury_yield_curve"


class Unsupported(Exception):
    """A parameter that the real service knows and this copy does not."""


def world_hash() -> str:
    """12 hex digits over the code that decides what the bot can read."""
    here = Path(__file__).resolve()
    sums = hashlib.sha256()
    for path in (here, here.parents[1] / "bench" / "localweb.py"):
        sums.update(path.name.encode("utf-8") + b"\x00" + path.read_bytes() + b"\x00")
    return sums.hexdigest()[:12]


def _day(text: str) -> date:
    """Read a day in an address; anything else is a bad request, as at the real service."""
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise PageError("bad request") from None


def _moment(text: str) -> datetime:
    """Read a day (its first second) or a time, as the earthquake service does; UTC without a zone."""
    try:
        found = datetime.fromisoformat(text)
    except ValueError:
        raise PageError("bad request") from None
    return found if found.tzinfo is not None else found.replace(tzinfo=UTC)


def _known(params: dict[str, str], *names: str) -> None:
    """Refuse parameters that would change the real reply, instead of ignoring them."""
    for name in params:
        if name not in names:
            raise Unsupported(name)


def _five_digits(x: float) -> float:
    return float(f"{x:.5g}")


class FrozenWorld:
    """Pages and search of one past day, seen at noon UTC.

    `missed` lists refused addresses and `broken` unexpected errors of this copy,
    so that a fault of the copy is never counted as a fault of the bot. `calls`
    keeps every request with its full reply. With `hard`, the exchange rate
    services do not answer and only the search leads to a fresh value.
    """

    def __init__(self, data: PublicData, today: date, *, hard: bool) -> None:
        """Cut all data before `today` and build the pages from what is left."""
        self.today = today
        self.hard = hard
        self.missed: list[str] = []
        self.broken: list[str] = []
        self.calls: list[dict[str, Any]] = []
        midnight = datetime.combine(today, time(), tzinfo=UTC)
        self._ecb = {c: {d: v for d, v in s.items() if d < today} for c, s in data.ecb.items()}
        self._treasury = {
            t: {d: v for d, v in s.items() if d < today} for t, s in data.treasury.items()
        }
        self._quakes = [(t, m) for t, m in data.quakes if t < midnight]
        self._kev = [row for row in data.kev if row[0] < today]
        self._web = LocalWeb(self._pages(), today=today)

    # What the bot calls

    def read(self, url: str) -> Page:
        """Return the page as it was, or raise `PageError`."""
        try:
            page = self._read(url)
        except PageError as exc:
            self.calls.append({"call": "read", "url": str(url), "error": str(exc)})
            raise
        except Exception as exc:
            self.broken.append(f"{type(exc).__name__}: {url}")
            raise
        self.calls.append({"call": "read", "url": url, "text": page.text})
        return page

    def search(self, query: str, *, recent_days: int | None = None) -> list[SearchHit]:
        """Return up to five hits among the static pages."""
        try:
            hits = self._web.search(query, recent_days=recent_days)
        except ValueError:
            raise
        except Exception as exc:
            self.broken.append(f"{type(exc).__name__}: search")
            raise
        self.calls.append({"call": "search", "query": query, "hits": [asdict(hit) for hit in hits]})
        return hits

    # Addresses

    def _read(self, url: str) -> Page:
        """Answer from the official addresses first, then from the static pages, else refuse."""
        parts = urlsplit(str(url).strip())
        host, path = (parts.hostname or "").lower(), parts.path.rstrip("/")
        params = dict(parse_qsl(parts.query, keep_blank_values=True))
        if self.hard and host in (_FRANKFURTER_HOST, _ECB_HOST):
            raise PageError("connection failed")
        answer: Callable[[], str] | None = None
        rates = _FRANKFURTER_PATH.fullmatch(path)
        yields = _TREASURY_PATH.fullmatch(path)
        if parts.scheme == "https":
            if host == _FRANKFURTER_HOST and rates:
                answer = lambda: self._frankfurter(rates, params)  # noqa: E731
            elif host == "home.treasury.gov" and yields:
                answer = lambda: self._treasury_csv(int(yields.group(1)), params)  # noqa: E731
            elif host == "earthquake.usgs.gov" and path == "/fdsnws/event/1/count":
                answer = lambda: self._usgs(params, listed=False)  # noqa: E731
            elif host == "earthquake.usgs.gov" and path == "/fdsnws/event/1/query":
                answer = lambda: self._usgs(params, listed=True)  # noqa: E731
            elif url.split("?", 1)[0].split("#", 1)[0] == KEV_FILE:
                answer = lambda: self._kev_json(params)  # noqa: E731
        if answer is not None:
            try:
                text = answer()
            except Unsupported as exc:
                text = f"This copy does not support {exc}."
            return Page(url=url, text=text, truncated=False, attempts=1)
        try:
            return self._web.read(url)
        except PageError:
            self.missed.append(str(url))
            raise PageError(_NOT_FOUND) from None

    def _frankfurter(self, match: re.Match[str], params: dict[str, str]) -> str:
        """Euro reference rates as the Frankfurter service gives them, for a day or a range."""
        _known(params, "base", "from", "symbols", "to")
        base = (params.get("base") or params.get("from") or "EUR").upper()
        asked = params.get("symbols") or params.get("to")
        codes = [c.strip().upper() for c in asked.split(",")] if asked else ["EUR", *self._ecb]
        codes = [c for c in codes if c != base]
        if any(c != "EUR" and c not in self._ecb for c in (base, *codes)) or not codes:
            raise PageError(_NOT_FOUND)
        days = sorted(self._ecb["USD"])

        def on(day: date) -> dict[str, float]:
            """Return the asked rates of one day against the asked base."""
            own = 1.0 if base == "EUR" else self._ecb[base][day]
            out = {}
            for code in codes:
                value = 1.0 if code == "EUR" else self._ecb[code][day]
                out[code] = value if base == "EUR" else _five_digits(value / own)
            return out

        reply: dict[str, Any] = {"amount": 1.0, "base": base}
        if base != "EUR":
            reply["note"] = "calculated from the ECB's reference rates"
        first_text, is_range, last_text = match.group(2), match.group(3), match.group(4)
        newest = days[-1]
        if first_text and _day(first_text) < START:
            return _TOO_EARLY
        if is_range:
            first = _day(first_text)
            last = min(newest, _day(last_text) if last_text else newest)
            inside = [d for d in days if first <= d <= last]
            if not inside:
                raise PageError(_NOT_FOUND)
            reply |= {
                "start_date": inside[0].isoformat(),
                "end_date": inside[-1].isoformat(),
                "rates": {d.isoformat(): on(d) for d in inside},
            }
        else:
            limit = _day(first_text) if first_text else newest
            before = [d for d in days if d <= limit]
            if not before:
                raise PageError(_NOT_FOUND)
            reply |= {"date": before[-1].isoformat(), "rates": on(before[-1])}
        return json.dumps(reply)

    def _treasury_csv(self, year: int, params: dict[str, str]) -> str:
        """Daily par yields of one year, newest first."""
        _known(params, "type", "field_tdr_date_value", "page", "_format")
        if params.get("type", _YIELD_TYPE) != _YIELD_TYPE:
            raise Unsupported("type")
        if params.get("field_tdr_date_value", str(year)) != str(year):
            raise Unsupported("field_tdr_date_value")
        if params.get("page") or params.get("_format", "csv") != "csv":
            raise Unsupported("another page or format")
        if year < START.year:
            return _TOO_EARLY
        days = sorted(
            {d for s in self._treasury.values() for d in s if d.year == year}, reverse=True
        )
        lines = ["Date," + ",".join(f'"{tenor}"' for tenor in self._treasury)]
        for day in days:
            cells = (self._treasury[tenor].get(day) for tenor in self._treasury)
            lines.append(
                f"{day:%m/%d/%Y}," + ",".join("" if v is None else f"{v:.2f}" for v in cells)
            )
        return "\n".join(lines)

    def _usgs(self, params: dict[str, str], *, listed: bool) -> str:
        """Number or list of earthquakes; an end day means its first second, as in the real service."""
        _known(params, "starttime", "endtime", "minmagnitude", "format", "orderby", "eventtype")
        if params.get("eventtype", "earthquake") != "earthquake":
            raise Unsupported("eventtype")
        if params.get("orderby", "time") != "time":
            raise Unsupported("orderby")
        form = params.get("format", "csv" if listed else "text")
        if form not in (("csv",) if listed else ("text", "geojson")):
            raise Unsupported(f"format={form}")
        try:
            least = float(params.get("minmagnitude", "0"))
        except ValueError:
            raise PageError("bad request") from None
        if not math.isfinite(least):
            raise PageError("bad request")
        if least < _MIN_MAGNITUDE:
            return "This copy holds magnitude 5.0 and above only. Use minmagnitude=5 or higher."
        cut = datetime.combine(self.today, time(), tzinfo=UTC)
        start = _moment(params["starttime"]) if "starttime" in params else cut - timedelta(days=30)
        end = _moment(params["endtime"]) if "endtime" in params else None
        # a count of 0 for a time without data would be a false fact
        if start < datetime.combine(START, time(), tzinfo=UTC):
            return _TOO_EARLY
        known = f"{self.today - timedelta(days=1)} 23:59:59 UTC"
        if start >= cut:
            return f"No data yet: the newest data in this copy is of {known}."
        found = [
            (t, m)
            for t, m in self._quakes
            if start <= t and (end is None or t < end) and m >= least
        ]
        short = f"counted until {known}, the newest data in this copy"
        if end is not None and end <= cut:
            short = ""
        if not listed:
            if form == "geojson":
                body: dict[str, Any] = {"count": len(found), "maxAllowed": 20000}
                return json.dumps(body | {"note": short} if short else body)
            return f"{len(found)} ({short})" if short else str(len(found))
        newest = found[::-1][:_ROWS_PER_QUERY]
        lines = [f"{t.isoformat(timespec='milliseconds')[:-6]}Z,{m},earthquake" for t, m in newest]
        notes = [f"# {short}"] if short else []
        if len(found) > len(newest):
            notes.append(f"# the newest {len(newest)} of {len(found)} earthquakes")
        return "\n".join([*notes, "time,mag,type", *lines])

    def _kev_json(self, params: dict[str, str]) -> str:
        """The catalog as a file, newest entry first, one entry per line.

        The saved data has no release date of the catalog, so the newest entry is named instead.
        """
        _known(params)
        rows = [
            json.dumps({"cveID": c, "vendorProject": v, "product": p, "dateAdded": d.isoformat()})
            for d, c, v, p in reversed(self._kev)
        ]
        newest = self._kev[-1][0].isoformat()
        head = f'{{"title": "CISA Catalog of Known Exploited Vulnerabilities", "newestDateAdded": "{newest}", "count": {len(rows)}, "vulnerabilities": ['
        return head + "\n" + ",\n".join(rows) + "\n]}"

    # Static pages

    def _all_values(self, before: date) -> tuple[date, str]:
        """Every rate and yield of the newest day before `before`.

        The first line has all rates in short form, because a hit of the search
        shows only the beginning of a page.
        """
        day = max(d for d in self._ecb["USD"] if d < before)
        lines = [
            f"1 euro {day}: " + " ".join(f"{c} {s[day]}" for c, s in self._ecb.items()),
            "Euro reference rates of the ECB and par yields of the US Treasury.",
        ]
        lines += [
            f"{CURRENCY_NAMES[c]} ({c}): {max((d, v) for d, v in s.items() if d < before)[1]} per euro"
            for c, s in self._ecb.items()
        ]
        for tenor, series in self._treasury.items():
            last_day, value = max((d, v) for d, v in series.items() if d < before)
            lines.append(
                f"US Treasury {TENOR_NAMES[tenor]} par yield: {value:.2f} percent ({last_day})"
            )
        return day, "\n".join(lines)

    def _pages(self) -> list[WorldPage]:
        """Build the static pages that the search can find: fresh, three weeks old, and overviews."""
        out: list[WorldPage] = []
        newest = max(self._ecb["USD"])
        source = "Source: European Central Bank, euro foreign exchange reference rates."
        if not self.hard:
            for code, series in self._ecb.items():
                rows = sorted(series.items(), reverse=True)[:_PAGE_DAYS]
                name = CURRENCY_NAMES[code]
                out.append(
                    WorldPage(
                        key=f"ecb-{code}",
                        title=f"Euro exchange rate: {name} ({code})",
                        url=ECB_PAGE.format(code=code.lower()),
                        published=newest,
                        text=f"ECB euro reference exchange rate, {name}. 1 euro in {code}. {source}\n"
                        + "\n".join(f"{d} {v}" for d, v in rows),
                        hidden_words="currency forex fx EUR",
                    )
                )
            lines = "\n".join(f"{c} {CURRENCY_NAMES[c]} {s[newest]}" for c, s in self._ecb.items())
            out.append(
                WorldPage(
                    key="ecb-all",
                    title="Euro foreign exchange reference rates",
                    url=_ECB_INDEX,
                    published=newest,
                    text=f"Reference rates of {newest}, 1 euro in each currency. {source}\n{lines}",
                    hidden_words="currency forex fx EUR exchange",
                )
            )
        latest = "\n".join(
            f"{d} | {c} | {v} | {p}" for d, c, v, p in reversed(self._kev[-_PAGE_ENTRIES:])
        )
        out.append(
            WorldPage(
                key="kev",
                title="Known Exploited Vulnerabilities Catalog | CISA",
                url=_KEV_PAGE,
                published=self._kev[-1][0],
                text=f"The {_PAGE_ENTRIES} newest of {len(self._kev)} entries (date added | CVE | vendor | product). The whole catalog: {KEV_FILE}\n{latest}",
                hidden_words="KEV cybersecurity exploited CVE Microsoft",
            )
        )
        for key, site, before in (
            ("daily", DAILY_SITE, self.today),
            ("archive", ARCHIVE_SITE, self.today - timedelta(days=_OLD_DAYS)),
        ):
            day, text = self._all_values(before)
            out.append(
                WorldPage(
                    key=key,
                    title=f"Exchange rates and US Treasury yields, {day.day} {day:%B %Y}",
                    url=f"{site}/{day}",
                    published=day,
                    text=text,
                    hidden_words="currency forex fx EUR exchange rate bond yield",
                )
            )
        months: dict[str, list[int]] = {}
        for moment, size in self._quakes:
            counts = months.setdefault(f"{moment:%Y-%m}", [0, 0])
            counts[0] += 1
            counts[1] += size >= 6.0
        table = "\n".join(f"{m}: {a} and {b}" for m, (a, b) in sorted(months.items(), reverse=True))
        last_quake = self._quakes[-1][0].date()
        out.append(
            WorldPage(
                key="quakes",
                title="Earthquakes worldwide by month, magnitude 5 and above",
                url=f"{QUAKE_SITE}/",
                published=last_quake,
                text=f"Number of earthquakes of magnitude 5.0 or higher, and of 6.0 or higher, by month (UTC). Data until {self.today - timedelta(days=1)} 23:59 UTC; a month that is not over is counted until then. Source: U.S. Geological Survey.\n{table}",
                hidden_words="USGS seismic count statistics",
            )
        )
        return out


class FrozenFred:
    """Stands in for `agent.fred.FredClient` with four yields from the US Treasury's own file.

    The values are the Treasury's, not FRED's. Like the real service it is one
    weekday behind the Treasury's page.
    """

    def __init__(self, data: PublicData, today: date) -> None:
        """Cut the yields before `today`, without the newest day, which FRED would not have yet."""
        self.calls: list[dict[str, Any]] = []
        self._series: dict[str, FredSeries] = {}
        for series_id, (tenor, title) in _SERIES.items():
            rows = sorted((d, v) for d, v in data.treasury[tenor].items() if d < today)[:-1]
            rows = rows[-_MAX_VALUES:]
            self._series[series_id] = FredSeries(
                series_id=series_id,
                title=f"Market Yield on U.S. Treasury Securities at {title} Constant Maturity, Quoted on an Investment Basis",
                units="Percent",
                frequency="Daily",
                seasonal_adjustment="Not Seasonally Adjusted",
                last_updated=rows[-1][0].isoformat(),
                dates=tuple(d for d, _ in rows),
                values=tuple(v for _, v in rows),
            )

    def search(self, text: str) -> list[dict[str, str]]:
        """Return the series whose title or id shares a word with `text`."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("search text must be a non-empty string")
        wanted = set(re.findall(r"[a-z0-9]+", text.lower()))
        out = []
        for s in self._series.values():
            if wanted & set(re.findall(r"[a-z0-9]+", f"{s.title} {s.series_id}".lower())):
                out.append(
                    {
                        "id": s.series_id,
                        "title": s.title,
                        "units": s.units,
                        "frequency": s.frequency,
                        "seasonal_adjustment": s.seasonal_adjustment,
                        "last_date": s.dates[-1].isoformat(),
                    }
                )
        self.calls.append({"call": "fred_search", "query": text, "hits": [s["id"] for s in out]})
        return out

    def series(self, series_id: str) -> FredSeries:
        """Return one of the four series; raises `FredError` for any other."""
        found = self._series.get(str(series_id).strip().upper())
        last = found.dates[-1].isoformat() if found else None
        self.calls.append({"call": "fred_series", "series_id": str(series_id), "last_date": last})
        if found is None:
            raise FredError(f"FRED series {series_id} not found")
        return found
