"""The four public data sets of the past exam: fetched once, checked, saved and loaded.

Sources: euro reference rates (ECB), par yields (US Treasury), earthquakes of
magnitude 5 and above (USGS) and known exploited vulnerabilities (CISA). The
saved files are the truth of the exam, for the history and for the results;
later corrections by the sources do not count.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

START = date(2025, 1, 1)
FIRST_ASKED = date(2026, 9, 1)
DATES: tuple[date, ...] = tuple(FIRST_ASKED + timedelta(days=14 * i) for i in range(8))
DAYS_AHEAD = 10
CURRENCIES: tuple[str, ...] = (
    "USD",
    "GBP",
    "JPY",
    "CHF",
    "BRL",
    "MXN",
    "ZAR",
    "KRW",
    "INR",
    "PLN",
    "TRY",
    "CNY",
)
TENORS: tuple[str, ...] = ("3 Mo", "2 Yr", "10 Yr", "30 Yr")

_FILES: tuple[str, ...] = ("ecb.json", "treasury.json", "quakes.json", "kev.json")
_ECB_URL = (
    "https://data-api.ecb.europa.eu/service/data/EXR/D.{codes}.EUR.SP00.A"
    "?startPeriod={start}&endPeriod={end}&format=csvdata"
)
_TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
_USGS_URL = (
    "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv"
    "&starttime={start}&endtime={end}&minmagnitude=5&orderby=time-asc"
)
_KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; forecasting-exam)"}
_TIMEOUT_S = 60
_RETRY_WAIT_S = 3.0
_MIN_HISTORY = 300
_MIN_QUAKES_PER_YEAR = 1500
_MIN_KEV_PER_YEAR = 150


@dataclass(frozen=True)
class PublicData:
    """All saved values. Days map to units per 1 euro (`ecb`) or percent (`treasury`)."""

    ecb: dict[str, dict[date, float]]
    treasury: dict[str, dict[date, float]]
    quakes: tuple[tuple[datetime, float], ...]
    kev: tuple[tuple[date, str, str, str], ...]
    sha256: str


def _get(url: str, http_get: Callable[..., Any], sleep: Callable[[float], None]) -> str:
    """Read one address; one more try after a connection error or a 5xx reply."""
    for attempt in range(2):
        try:
            reply = http_get(url, headers=_HEADERS, timeout=_TIMEOUT_S)
        except requests.RequestException:
            if attempt:
                raise
            sleep(_RETRY_WAIT_S)
            continue
        if reply.status_code >= 500 and not attempt:
            sleep(_RETRY_WAIT_S)
            continue
        reply.raise_for_status()
        reply.encoding = "utf-8"
        return reply.text
    raise requests.RequestException("no reply")


def _rows(text: str) -> csv.DictReader:
    return csv.DictReader(io.StringIO(text))


def _read_sources(
    end: date, http_get: Callable[..., Any], sleep: Callable[[float], None]
) -> dict[str, Any]:
    """Return the four data sets in the shape in which they are saved."""
    ecb: dict[str, dict[str, float]] = {code: {} for code in CURRENCIES}
    url = _ECB_URL.format(codes="+".join(CURRENCIES), start=START, end=end)
    for row in _rows(_get(url, http_get, sleep)):
        if row["OBS_VALUE"] not in ("", "NaN"):
            ecb[row["CURRENCY"]][row["TIME_PERIOD"]] = float(row["OBS_VALUE"])

    treasury: dict[str, dict[str, float]] = {tenor: {} for tenor in TENORS}
    for year in range(START.year, end.year + 1):
        for row in _rows(_get(_TREASURY_URL.format(year=year), http_get, sleep)):
            month, day, row_year = row["Date"].split("/")
            iso = f"{row_year}-{month}-{day}"
            for tenor, values in treasury.items():
                if row.get(tenor) and iso <= end.isoformat():
                    values[iso] = float(row[tenor])

    quakes: list[list[Any]] = []
    first = START
    while first <= end:  # half a year at a time: the service returns at most 20,000 rows
        half = date(first.year, 7, 1) if first.month == 1 else date(first.year + 1, 1, 1)
        after = min(half, end + timedelta(days=1))
        for row in _rows(_get(_USGS_URL.format(start=first, end=after), http_get, sleep)):
            if row["type"] == "earthquake":
                quakes.append([row["time"], float(row["mag"])])
        first = half

    catalog = json.loads(_get(_KEV_URL, http_get, sleep))
    kev = sorted(
        [v["dateAdded"], v["cveID"], v["vendorProject"], v["product"]]
        for v in catalog["vulnerabilities"]
        if v["dateAdded"] <= end.isoformat()
    )
    return {"ecb.json": ecb, "treasury.json": treasury, "quakes.json": quakes, "kev.json": kev}


def _problems(raw: dict[str, Any], end: date) -> list[str]:
    """Return what is missing for the exam, in plain words; empty when the data is complete."""
    out: list[str] = []
    for name in ("ecb.json", "treasury.json"):
        for series, values in raw[name].items():
            for asked in DATES:
                day = (asked + timedelta(days=DAYS_AHEAD)).isoformat()
                if day not in values:
                    out.append(f"{series}: no value on {day}")
            if sum(day < FIRST_ASKED.isoformat() for day in values) < _MIN_HISTORY:
                out.append(f"{series}: fewer than {_MIN_HISTORY} values before {FIRST_ASKED}")
    for name, least in (("quakes.json", _MIN_QUAKES_PER_YEAR), ("kev.json", _MIN_KEV_PER_YEAR)):
        for year in range(START.year, end.year + 1):
            if sum(row[0].startswith(str(year)) for row in raw[name]) < least:
                out.append(f"{name}: fewer than {least} entries in {year}")
    return out


def fetch(
    folder: Path,
    *,
    end: date,
    http_get: Callable[..., Any] = requests.get,
    sleep: Callable[[float], None] = time.sleep,
) -> PublicData:
    """Read the four sources up to `end`, check them and save them in `folder`.

    Raises `FileExistsError` when the folder exists, and `ValueError` naming
    what is missing. Nothing is left behind when a source or a check fails.
    """
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f"{folder} exists; a data set is never replaced")
    raw = _read_sources(end, http_get, sleep)
    problems = _problems(raw, end)
    if problems:
        raise ValueError("; ".join(problems))

    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".fetch-") as tmp:
        new = Path(tmp) / folder.name
        new.mkdir()
        sums = {}
        for name in _FILES:
            body = json.dumps(raw[name]).encode("utf-8")
            (new / name).write_bytes(body)
            sums[name] = hashlib.sha256(body).hexdigest()
        manifest = {
            "fetched_at": datetime.now(UTC).isoformat(),
            "end": end.isoformat(),
            "sha256": sums,
        }
        (new / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        os.rename(new, folder)
    return load(folder)


def load(folder: Path) -> PublicData:
    """Load the saved files; raises `ValueError` when one does not fit its checksum."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    raw: dict[str, Any] = {}
    whole = hashlib.sha256()
    for name in _FILES:
        body = (folder / name).read_bytes()
        found = hashlib.sha256(body).hexdigest()
        if found != manifest["sha256"].get(name):
            raise ValueError(f"{name} does not fit its checksum")
        whole.update(found.encode("ascii"))
        raw[name] = json.loads(body)

    def series(table: dict[str, dict[str, float]]) -> dict[str, dict[date, float]]:
        return {
            name: {date.fromisoformat(day): float(v) for day, v in sorted(values.items())}
            for name, values in table.items()
        }

    return PublicData(
        ecb=series(raw["ecb.json"]),
        treasury=series(raw["treasury.json"]),
        quakes=tuple(sorted((datetime.fromisoformat(t), float(m)) for t, m in raw["quakes.json"])),
        kev=tuple(
            (date.fromisoformat(day), cve, vendor, product)
            for day, cve, vendor, product in sorted(raw["kev.json"])
        ),
        sha256=whole.hexdigest(),
    )
