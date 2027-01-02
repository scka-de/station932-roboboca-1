"""The questions of the past exam, their results, and the calculations that are right for them.

Built once from the public data and saved in `pool.json`. From then on nothing
here depends on the bot's calculators: a later change of `agent/calc.py`
changes the bot, never the exam.

Accepted for a price are four ranges around the newest value: the usual yearly
swing of its kind, the swing of its own last year, the middle of both, and the
bot's series tool on the whole history. Accepted for a count are the last 12
and the last 6 equal periods. Over 38 dates no single one of them was best.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    DiscreteQuestion,
    MetaculusQuestion,
    NumericQuestion,
)

from agent.calc import KINDS, SHAPE, count_range, series_range
from past_exam.data import CURRENCIES, DATES, DAYS_AHEAD, PublicData

SCHEMA_VERSION = 1
FORMS = 6
HARD_DATES: frozenset[date] = frozenset({DATES[2], DATES[5]})
CURRENCY_NAMES: dict[str, str] = {
    "USD": "US dollar",
    "GBP": "pound sterling",
    "JPY": "Japanese yen",
    "CHF": "Swiss franc",
    "BRL": "Brazilian real",
    "MXN": "Mexican peso",
    "ZAR": "South African rand",
    "KRW": "South Korean won",
    "INR": "Indian rupee",
    "PLN": "Polish zloty",
    "TRY": "Turkish lira",
    "CNY": "Chinese yuan",
}
TENOR_NAMES: dict[str, str] = {
    "3 Mo": "3-month",
    "2 Yr": "2-year",
    "10 Yr": "10-year",
    "30 Yr": "30-year",
}
ECB_PAGE = (
    "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/"
    "html/eurofxref-graph-{code}.en.html"
)
TREASURY_PAGE = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
USGS_COUNT = "https://earthquake.usgs.gov/fdsnws/event/1/count"
KEV_FILE = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"

_EMERGING = frozenset({"BRL", "MXN", "ZAR"})
_NOT_ASKED = "CNY"  # its right swing against the euro is open, so no answer would be clearly wrong
_LIMITS_SD = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)
_YEAR_STEPS = 261
_TAIL = 1300
_PLAIN_VALUES = 90
_PLAIN_WINDOWS = 4
_WINDOWS = 12
_ID_BASE = 920_000_000
_TOUCH_OFFSET = 0.5826
_COUNTERS: tuple[tuple[str, str], ...] = (
    ("quakes", "M5"),
    ("quakes", "M6"),
    ("kev", "all"),
    ("kev", "Microsoft"),
)


@dataclass(frozen=True)
class PastQuestion:
    """One question, its result and its accepted calculations.

    `accepted` holds nine percentiles per calculation for a number, or one
    chance of yes. `plain` is what a user of the bot's tools would answer with
    only what a page shows. `last`, `old` (21 days earlier) and `sd` (the usual
    swing over the period, in the unit of the value) exist for prices only.
    """

    item_id: str
    number: int
    asked_on: date
    ends_on: date
    group: str
    name: str
    what: str
    title: str
    criteria: str
    bounds: tuple[float, float] | None
    limit: float | None
    touch: bool
    truth: float | int | bool
    accepted: tuple[tuple[float, ...], ...]
    plain: tuple[float, ...]
    last: float | None = None
    last_day: date | None = None
    old: float | None = None
    sd: float | None = None
    sha: str = ""

    @property
    def is_price(self) -> bool:
        """True for currencies and yields, False for counts."""
        return self.group in ("ecb", "treasury")

    def question(self) -> MetaculusQuestion:
        """Build the question object that the bot receives."""
        qid = _ID_BASE + self.number
        closes = datetime.combine(self.ends_on, time(23, 59), tzinfo=UTC)
        common: dict[str, Any] = {
            "question_text": self.title,
            "resolution_criteria": self.criteria,
            "id_of_question": qid,
            "id_of_post": qid,
            "page_url": f"https://past-exam.example/{self.number}",
            "close_time": closes,
            "scheduled_resolution_time": closes,
            "already_forecasted": False,
            "tournament_slugs": [],
        }
        if self.bounds is None:
            return BinaryQuestion(**common)
        lower, upper = self.bounds
        if self.is_price:
            return NumericQuestion(
                **common,
                lower_bound=lower,
                upper_bound=upper,
                open_lower_bound=True,
                open_upper_bound=True,
            )
        return DiscreteQuestion(
            **common,
            lower_bound=lower - 0.5,
            upper_bound=upper + 0.5,
            nominal_lower_bound=lower,
            nominal_upper_bound=upper,
            open_lower_bound=False,
            open_upper_bound=True,
            cdf_size=int(upper) + 2,
        )


@dataclass(frozen=True)
class Pool:
    """Everything that `pool.json` holds."""

    questions: list[PastQuestion]
    forms: dict[int, list[PastQuestion]]
    data_sha256: str


def nice(x: float, digits: int = 3) -> float:
    """Round to `digits` significant digits."""
    return round(x, digits - 1 - math.floor(math.log10(abs(x))))


def newest_before(series: dict[date, float], day: date) -> tuple[date, float]:
    """Return the newest (day, value) strictly before `day`."""
    newest = max(d for d in series if d < day)
    return newest, series[newest]


def t6(z: float) -> float:
    """P(Z <= z) for a Student t with 6 degrees of freedom and unit variance (closed form)."""
    x = z * math.sqrt(1.5)
    c = 6.0 / (6.0 + x * x)
    return 0.5 + x / math.sqrt(6.0 + x * x) / 2.0 * (1.0 + c / 2.0 + 3.0 * c * c / 8.0)


def swing(
    last: float,
    steps: int,
    kind: str,
    factor: float,
    *,
    limit: float | None = None,
    touch: bool = False,
) -> tuple[float, ...]:
    """Range around `last` with the yearly swing of `kind` times `factor`.

    Returns nine percentiles, or with `limit` the chance of ending above it, or
    with `touch` of reaching it on any day. With factor 1 this is the bot's
    `range_from_last`.
    """
    usual = KINDS[kind]
    width = usual.yearly * factor * math.sqrt(steps / _YEAR_STEPS)
    if limit is None:
        return tuple(last * math.exp(s * width) if usual.ratio else last + s * width for s in SHAPE)
    z = math.log(limit / last) / width if usual.ratio else (limit - last) / width
    if not touch:
        return (1.0 - t6(z),)
    later = 2.0 * (1.0 - t6(abs(z) + _TOUCH_OFFSET / math.sqrt(steps)))
    return (max(1.0 - t6(abs(z)), later),)


def _series_tool(
    values: Sequence[float], steps: int, ratio: bool, *, limit: float | None, touch: bool
) -> tuple[float, ...]:
    """The bot's own series tool, as it is used for daily values."""
    found = series_range(
        values, steps, threshold=limit, scale="ratio" if ratio else "level", keep_trend=False
    )
    if limit is None:
        return tuple(found.percentiles.values())
    return (float(found.prob_touch if touch else found.prob_above),)


def _own_swing(values: Sequence[float], ratio: bool, yearly: float) -> float:
    """Swing of the last 260 daily steps, as a multiple of the usual yearly swing."""
    tail = values[-_YEAR_STEPS:]
    moves = [math.log(b / a) if ratio else b - a for a, b in itertools.pairwise(tail)]
    daily = math.sqrt(sum(m * m for m in moves) / len(moves))
    return daily * math.sqrt(_YEAR_STEPS) / yearly


def _say(day: date) -> str:
    return f"{day.day} {day:%B %Y}"


def _number_text(x: float) -> str:
    return f"{x:.10g}"


def _price_texts(
    group: str, name: str, first: date, end: date, limit: float | None, touch: bool, up: bool
) -> tuple[str, str]:
    """Title and resolution criteria of a price question."""
    if group == "ecb":
        what = f"the ECB's euro reference rate for the {CURRENCY_NAMES[name]}"
        unit = ""
        criteria = (
            f"The euro foreign exchange reference rate, in {name} per 1 euro, that the European "
            f"Central Bank publishes. Source: {ECB_PAGE.format(code=name.lower())}"
        )
        days = " Days without a rate do not count."
    else:
        what = f"the US Treasury {TENOR_NAMES[name]} par yield"
        unit = " percent"
        criteria = (
            f"The {TENOR_NAMES[name]} rate (column '{name}') in the Daily Treasury Par Yield Curve "
            f"Rates, in percent. Source: {TREASURY_PAGE.format(year=end.year)}"
        )
        days = " Days without a rate do not count."
    if limit is None:
        return f"What will be {what} on {_say(end)}?", f"{criteria} The value for {_say(end)}."
    shown = f"{_number_text(limit)}{unit}"
    if not touch:
        title = f"Will {what} be above {shown} on {_say(end)}?"
        return title, f"{criteria} Yes if the value for {_say(end)} is above {shown}."
    side = "at or above" if up else "at or below"
    period = f"on any day from {_say(first)} to {_say(end)}"
    title = f"Will {what} be {side} {shown} {period}?"
    return title, f"{criteria} Yes if a value is {side} {shown} {period}, both included.{days}"


def _count_texts(
    group: str, name: str, first: date, end: date, limit: int | None
) -> tuple[str, str]:
    """Title and resolution criteria of a count question."""
    period = f"from {_say(first)} to {_say(end)}"
    if group == "quakes":
        size = name[1:]
        things = f"earthquakes of magnitude {size} or higher"
        some = things.replace("earthquakes", "earthquake") if limit == 1 else things
        number = f"How many {things} will the USGS list worldwide {period}?"
        chance = f"Will the USGS list at least {limit} {some} worldwide {period}?"
        last_day = end + timedelta(days=1)
        criteria = (
            f"Events of type earthquake in the USGS catalog with a time from {_say(first)} 00:00 UTC "
            f"to {_say(end)} 23:59:59 UTC. Source: {USGS_COUNT}?starttime={first}&endtime={last_day}"
            f"&minmagnitude={size}"
        )
    else:
        whose = " of Microsoft" if name == "Microsoft" else ""
        catalog = "its Known Exploited Vulnerabilities catalog"
        number = f"How many vulnerabilities{whose} will CISA add to {catalog} {period}?"
        thing = "vulnerability" if limit == 1 else "vulnerabilities"
        chance = f"Will CISA add at least {limit} {thing}{whose} to {catalog} {period}?"
        only = ' and vendorProject "Microsoft"' if whose else ""
        criteria = f"Entries of the catalog with dateAdded in the period{only}. Source: {KEV_FILE}"
    return (number if limit is None else chance), criteria


def _counter(data: PublicData, group: str, name: str) -> Callable[[date, date], int]:
    """Return the function that counts events from one day to another, both included, UTC."""
    if group == "quakes":
        least = float(name[1:])
        days = [t.astimezone(UTC).date() for t, mag in data.quakes if mag >= least]
    else:
        days = [d for d, _, vendor, _ in data.kev if name in ("all", vendor)]
    return lambda a, b: sum(a <= d <= b for d in days)


def _price_questions(
    data: PublicData, group: str, i: int, j: int, name: str
) -> list[dict[str, Any]]:
    """The number and the yes/no question of one series on one date."""
    asked = DATES[i]
    end, first = asked + timedelta(days=DAYS_AHEAD), asked + timedelta(days=1)
    series = (data.ecb if group == "ecb" else data.treasury)[name]
    last_day, last = newest_before(series, asked)
    past = [v for d, v in sorted(series.items()) if d < asked]
    if group == "treasury":
        kind = "yield"
    else:
        kind = "currency_emerging" if name in _EMERGING else "currency"
    usual = KINDS[kind]
    steps = int(np.busday_count(last_day + timedelta(days=1), end + timedelta(days=1)))
    width = usual.yearly * math.sqrt(steps / _YEAR_STEPS)
    own = _own_swing(past, usual.ratio, usual.yearly)
    sd = width * (last if usual.ratio else 1.0)

    def answers(
        limit: float | None, touch: bool
    ) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
        """Return the accepted calculations and the plain user\'s, for a range or a chance."""
        accepted = tuple(
            swing(last, steps, kind, factor, limit=limit, touch=touch)
            for factor in (1.0, own, math.sqrt(own))
        )
        whole = _series_tool(past[-_TAIL:], steps, usual.ratio, limit=limit, touch=touch)
        if group == "ecb":  # a page shows 90 values
            plain = _series_tool(
                past[-_PLAIN_VALUES:], steps, usual.ratio, limit=limit, touch=touch
            )
        else:  # FRED has the whole history, one day late
            plain = _series_tool(
                past[:-1][-_TAIL:], steps + 1, usual.ratio, limit=limit, touch=touch
            )
        return (*accepted, whole), plain

    rng = random.Random(f"bounds {asked.isoformat()} {group} {name}")
    middle, down, up = rng.uniform(-1.5, 1.5), rng.uniform(4, 8), rng.uniform(4, 8)
    lower, upper = last + (middle - down) * sd, last + (middle + up) * sd
    bounds = (nice(lower), nice(upper)) if usual.ratio else (round(lower, 1), round(upper, 1))

    z, touch = _LIMITS_SD[(i + j) % len(_LIMITS_SD)], (i + j) % 2 == 1
    limit = nice(last * math.exp(z * width), 4) if usual.ratio else round(last + z * width, 2)
    path = [v for d, v in series.items() if first <= d <= end]
    if touch:
        yes = max(path) >= limit if limit > last else min(path) <= limit
    else:
        yes = series[end] > limit

    base = {
        "asked_on": asked,
        "ends_on": end,
        "group": group,
        "name": name,
        "last": last,
        "last_day": last_day,
        "old": newest_before(series, asked - timedelta(days=21))[1],
        "sd": sd,
    }
    out = []
    for what, at, touches, truth in (
        ("number", None, False, series[end]),
        ("chance", limit, touch, bool(yes)),
    ):
        title, criteria = _price_texts(group, name, first, end, at, touches, limit > last)
        accepted, plain = answers(at, touches)
        out.append(
            base
            | {
                "what": what,
                "title": title,
                "criteria": criteria,
                "bounds": bounds if at is None else None,
                "limit": at,
                "touch": touches,
                "truth": truth,
                "accepted": accepted,
                "plain": plain,
            }
        )
    return out


def _count_questions(data: PublicData, group: str, i: int, name: str) -> list[dict[str, Any]]:
    """The number and the yes/no question of one counter on one date."""
    asked = DATES[i]
    end, first = asked + timedelta(days=DAYS_AHEAD), asked + timedelta(days=1)
    count = _counter(data, group, name)
    history = [
        count(first - timedelta(days=14 * k), end - timedelta(days=14 * k))
        for k in range(_WINDOWS, 0, -1)
    ]
    truth = count(first, end)

    def answers(
        limit: int | None,
    ) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
        """Return the accepted calculations and the plain user\'s, for a range or a chance."""
        found = []
        for windows in (history, history[-6:], history[-_PLAIN_WINDOWS:]):
            result = count_range(windows, 0, 1, threshold=limit)
            if limit is None:
                found.append(tuple(float(v) for v in result.percentiles.values()))
            else:
                found.append((float(result.prob_at_least),))
        return tuple(found[:2]), found[2]

    rng = random.Random(f"bounds {asked.isoformat()} {group} {name}")
    top = max(5, nice(rng.uniform(2, 5) * max(1.0, sum(history) / len(history)), 1))
    limit = max(1, sorted(history)[(3, 6, 9)[(i + len(name)) % 3]])
    base = {"asked_on": asked, "ends_on": end, "group": group, "name": name, "touch": False}
    out = []
    for what, at, result in (("number", None, truth), ("chance", limit, truth >= limit)):
        title, criteria = _count_texts(group, name, first, end, at)
        accepted, plain = answers(at)
        out.append(
            base
            | {
                "what": what,
                "title": title,
                "criteria": criteria,
                "bounds": (0.0, float(top)) if at is None else None,
                "limit": at,
                "truth": result,
                "accepted": accepted,
                "plain": plain,
            }
        )
    return out


def _to_json(q: PastQuestion) -> dict[str, Any]:
    """Turn a question into JSON values; days become ISO text."""
    return {k: v.isoformat() if isinstance(v, date) else v for k, v in asdict(q).items()}


def _from_json(raw: dict[str, Any]) -> PastQuestion:
    """Read a question back and check that nothing in it changed."""
    data = dict(raw)
    for field in ("asked_on", "ends_on", "last_day"):
        data[field] = date.fromisoformat(data[field]) if data[field] else None
    data["bounds"] = tuple(data["bounds"]) if data["bounds"] else None
    data["accepted"] = tuple(tuple(values) for values in data["accepted"])
    data["plain"] = tuple(data["plain"])
    q = PastQuestion(**data)
    if _checksum(q) != q.sha:
        raise ValueError(f"{q.item_id} does not fit its checksum")
    return q


def _checksum(q: PastQuestion) -> str:
    body = _to_json(replace(q, sha=""))
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def build_pool(data: PublicData) -> list[PastQuestion]:
    """Build all questions: per date a number and a yes/no for 11 currencies, 4 yields, 4 counters."""
    drafts: list[dict[str, Any]] = []
    for i in range(len(DATES)):
        names = [code for code in CURRENCIES if code != _NOT_ASKED]
        for j, name in enumerate(names):
            drafts += _price_questions(data, "ecb", i, j, name)
        for j, name in enumerate(data.treasury):
            drafts += _price_questions(data, "treasury", i, j, name)
        for group, name in _COUNTERS:
            drafts += _count_questions(data, group, i, name)
    out = []
    for number, draft in enumerate(drafts, start=1):
        item_id = f"{draft['asked_on']}|{draft['group']}|{draft['name']}|{draft['what']}"
        q = PastQuestion(item_id=item_id, number=number, **draft)
        out.append(replace(q, sha=_checksum(q)))
    return out


def forms(pool: Sequence[PastQuestion]) -> dict[int, list[PastQuestion]]:
    """Deal six forms of 32 without repeats: 4 questions per date, half numbers, half yes/no.

    Per date a form has a currency number and a currency chance, and either a
    yield number with a count chance or a yield chance with a count number.
    """

    def family(q: PastQuestion) -> str:
        return q.group if q.is_price else "count"

    find = {(q.asked_on, family(q), q.name, q.what): q for q in pool}
    out: dict[int, list[PastQuestion]] = {n: [] for n in range(1, FORMS + 1)}
    for i, asked in enumerate(DATES):
        rng = random.Random(f"past-exam-2 {asked.isoformat()}")
        names = {
            kind: sorted({n for d, k, n, _ in find if d == asked and k == kind})
            for kind in ("ecb", "treasury", "count")
        }
        for kind in names:
            rng.shuffle(names[kind])
        money, yields, counts = names["ecb"], names["treasury"], names["count"]
        for f in range(FORMS):
            k, yield_number = f // 2, (i + f) % 2 == 0
            here, there = k, (k + 1) % 4
            out[f + 1] += [
                find[asked, "ecb", money[f], "number"],
                find[asked, "ecb", money[(f + 5) % len(money)], "chance"],
                find[
                    asked,
                    "treasury",
                    yields[here if yield_number else there],
                    "number" if yield_number else "chance",
                ],
                find[
                    asked,
                    "count",
                    counts[here if yield_number else there],
                    "chance" if yield_number else "number",
                ],
            ]
    return out


def form_checksum(items: Sequence[PastQuestion]) -> str:
    """16 hex digits over date, group, name, limit and result of every question of a form."""
    lines = sorted(
        f"{q.asked_on}|{q.group}_{q.what}|{q.name}|{'' if q.limit is None else q.limit}|{int(q.touch)}|{q.truth}"
        for q in items
    )
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def save_pool(path: Path, pool: Pool) -> None:
    """Write `pool.json` once; raises `FileExistsError` when it exists."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; the exam is never replaced")
    body = {
        "schema_version": SCHEMA_VERSION,
        "data_sha256": pool.data_sha256,
        "questions": [_to_json(q) for q in pool.questions],
        "forms": {str(n): [q.item_id for q in items] for n, items in pool.forms.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def load_pool(path: Path) -> Pool:
    """Read `pool.json`; raises `ValueError` when a question was changed."""
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    if body.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("pool.json has an unknown version")
    questions = [_from_json(raw) for raw in body["questions"]]
    by_id = {q.item_id: q for q in questions}
    return Pool(
        questions=questions,
        forms={int(n): [by_id[i] for i in ids] for n, ids in body["forms"].items()},
        data_sha256=body["data_sha256"],
    )
