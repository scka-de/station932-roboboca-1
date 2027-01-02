"""An invented data set for these tests, in the exact shape of the four public sources."""

from __future__ import annotations

import functools
import json
import math
import random
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from past_exam import data as data_module
from past_exam.data import CURRENCIES, START, TENORS, PublicData, fetch
from past_exam.pool import PastQuestion, Pool, build_pool, forms, save_pool
from past_exam.score import Reference, build_references, save_references

END = date(2026, 12, 31)


def days(first: date = START, last: date = END) -> list[date]:
    """Return every day from `first` to `last`."""
    return [first + timedelta(days=n) for n in range((last - first).days + 1)]


def source_texts() -> dict[str, str]:
    """Return the reply of every source, by a part of its address."""
    rng = random.Random("sample")
    weekdays = [d for d in days() if d.weekday() < 5]
    rates = ["CURRENCY,TIME_PERIOD,OBS_VALUE"]
    for place, code in enumerate(CURRENCIES):
        value = 1.0 + 3.0 * place
        for day in weekdays:
            value *= math.exp(rng.gauss(0.0, 0.005))
            rates.append(f"{code},{day},{value:.5g}")
    texts = {"data-api.ecb": "\n".join(rates)}
    levels = dict.fromkeys(TENORS, 4.0)
    for year in (2025, 2026):
        rows = []
        for day in (d for d in weekdays if d.year == year):
            for tenor in TENORS:
                levels[tenor] = max(0.5, levels[tenor] + rng.gauss(0.0, 0.05))
            rows.append(f"{day:%m/%d/%Y}," + ",".join(f"{levels[t]:.2f}" for t in TENORS))
        head = "Date," + ",".join(f'"{t}"' for t in TENORS)
        texts[f"csv/{year}/"] = "\n".join([head, *reversed(rows)])
    quakes = ["time,mag,type"]
    for day in days():
        for hour in range(5):
            size = 6.1 if hour == 0 and rng.random() < 0.35 else 5.2
            quakes.append(f"{day}T{4 * hour:02d}:00:00.000Z,{size},earthquake")
        quakes.append(f"{day}T23:00:00.000Z,5.5,explosion")
    texts["earthquake.usgs"] = "\n".join(quakes)
    entries = []
    for n, day in enumerate(d for d in days() if d.weekday() < 5):
        for k in range(1 + (rng.random() < 0.4)):
            vendor = "Microsoft" if rng.random() < 0.2 else "Other"
            entries.append(
                {
                    "dateAdded": day.isoformat(),
                    "cveID": f"CVE-2026-{n:04d}{k}",
                    "vendorProject": vendor,
                    "product": "Thing",
                }
            )
    texts["cisa.gov"] = json.dumps({"vulnerabilities": entries})
    return texts


def http(texts: dict[str, str]) -> Callable[..., Any]:
    """Return a stand-in for `requests.get` over these texts, which cuts earthquakes by time."""

    def get(url: str, **_: Any) -> Any:
        text = next(body for part, body in texts.items() if part in url)
        if "earthquake.usgs" in url:
            query = dict(pair.split("=", 1) for pair in url.split("?", 1)[1].split("&"))
            head, *rows = text.splitlines()
            kept = [r for r in rows if query["starttime"] <= r[:10] < query["endtime"]]
            text = "\n".join([head, *kept])
        return SimpleNamespace(
            status_code=200, text=text, encoding=None, raise_for_status=lambda: None
        )

    return get


@functools.cache
def _references(asked: tuple[PastQuestion, ...]) -> dict[str, Reference]:
    """Build the references once for all tests; this is their slow part."""
    return build_references(asked)


def make_exam(folder: Path) -> tuple[PublicData, Pool]:
    """Save data and questions in `folder`, as the commands do."""
    data = fetch(folder / "data", end=END, http_get=http(source_texts()), sleep=lambda _: None)
    questions = build_pool(data)
    pool = Pool(questions, forms(questions), data.sha256)
    save_pool(folder / "pool.json", pool)
    asked = tuple(q for items in pool.forms.values() for q in items)
    save_references(folder / "references.json", asked, _references(asked))
    return data, pool


def moment(day: date, hour: int = 0) -> datetime:
    """Return one hour of a day in UTC."""
    return datetime(day.year, day.month, day.day, hour, tzinfo=UTC)


REAL_FOLDER = Path(data_module.__file__).resolve().parents[1] / "benchmarks/past_exam/set-1"
