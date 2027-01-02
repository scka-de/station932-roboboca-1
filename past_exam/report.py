"""Report and verdict of one form: how far the answers are from correct calculations.

The limits of the verdict were fixed before the first run. A good result means
that no gross fault was found in reading and calculating easy prices and
counts; it says nothing about events, real searches or a place in a ranking.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from past_exam.memory import MemoryResult, weakest
from past_exam.pool import HARD_DATES, PastQuestion
from past_exam.score import (
    Reference,
    References,
    expected_points,
    probabilities,
    quantile,
    score,
)

SCOPE = (
    "Tested: reading and calculating easy prices and counts. Not tested: events, multiple choice, "
    "other numbers, search on the real web. A good result is not a sign of leaderboard place."
)
# (good from, fault below), mean expected points
LIMITS: dict[str, tuple[float, float]] = {"number": (-5.0, -12.0), "chance": (-2.0, -5.0)}
MIN_ANSWERS = 29
_LATE_WEEKDAYS = 3
_BAD_ANSWER = -15.0
_WORST_SHOWN = 5
_RESAMPLES = 10_000
_WORDS = ("good", "look closer", "fault")
_NAMES = {"number": "numbers", "chance": "yes/no"}


@dataclass(frozen=True)
class Scored:
    """One answer with its points and the points of a plain user of the bot's tools."""

    item: PastQuestion
    row: Mapping[str, Any]
    expected: float
    plain: float
    real: float
    inside: bool | None
    first_inside: bool | None
    old_value: str | None
    shown: str


def _old_value(item: PastQuestion, row: Mapping[str, Any], middle: float) -> str | None:
    """Say why this number looks built on an old value, or None."""
    if item.what != "number" or not item.is_price:
        return None
    assert item.last is not None and item.old is not None and item.sd is not None
    used = (row.get("last_calc") or {}).get("value_date")
    if used:
        late = int(np.busday_count(str(used), item.last_day))
        if late > _LATE_WEEKDAYS:
            return f"calculated from a value of {used}, {late} weekdays behind"
    apart = abs(item.old - item.last) > item.sd
    if apart and abs(middle - item.old) < abs(middle - item.last):
        return f"its middle {middle:.6g} is nearer to the old {item.old:g} than to {item.last:g}"
    return None


def score_answer(item: PastQuestion, row: Mapping[str, Any], reference: Reference) -> Scored:
    """Score one saved answer; raises `ValueError` when it cannot be scored."""
    question = item.question()
    points = score(item, row["payload"], reference)
    mine = probabilities(question, row["payload"])
    nearest = max(
        range(len(reference.accepted)),
        key=lambda k: expected_points(item.what, mine, [reference.accepted[k]]),
    )
    inside = first_inside = None
    old_value = None
    if item.what == "number":
        low, middle, high = (quantile(question, row["payload"], p) for p in (0.1, 0.5, 0.9))
        inside = low <= item.truth <= high
        first_inside = item.accepted[0][1] <= item.truth <= item.accepted[0][7]
        old_value = _old_value(item, row, middle)
        near = item.accepted[nearest]
        shown = (
            f"P10 {low:.6g}, P50 {middle:.6g}, P90 {high:.6g}; "
            f"nearest calculation {near[1]:.6g}, {near[4]:.6g}, {near[7]:.6g}"
        )
    else:
        chances = ", ".join(f"{values[0]:.0%}" for values in item.accepted)
        shown = f"yes {mine[1]:.0%}; accepted {chances}"
    return Scored(
        item=item,
        row=row,
        expected=points.expected,
        plain=points.plain,
        real=points.real,
        inside=inside,
        first_inside=first_inside,
        old_value=old_value,
        shown=shown,
    )


def _range(scored: Sequence[Scored]) -> tuple[float, float]:
    """95% range of the mean real points, drawing whole dates with replacement."""
    days: dict[Any, list[float]] = {}
    for s in scored:
        days.setdefault(s.item.asked_on, []).append(s.real)
    groups = [(sum(v), len(v)) for _, v in sorted(days.items())]
    rng = random.Random(1)
    means = []
    for _ in range(_RESAMPLES):
        drawn = rng.choices(groups, k=len(groups))
        means.append(sum(a for a, _ in drawn) / sum(n for _, n in drawn))
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _newest_version(rows: Sequence[Mapping[str, Any]]) -> tuple[Any, ...] | None:
    """Return the version of the bot and the world that answered last."""
    if not rows:
        return None
    newest = max(rows, key=lambda r: str(r.get("at")))
    return tuple(newest.get(k) for k in ("config_hash", "source_hash", "world_hash"))


def _level(value: float, limits: tuple[float, float]) -> int:
    good, fault = limits
    return 0 if value >= good else 1 if value >= fault else 2


def _line(label: str, scored: Sequence[Scored]) -> str:
    mean = statistics.fmean(s.expected for s in scored)
    plain = statistics.fmean(s.plain for s in scored)
    return f"  {label:28s} {len(scored):3d}   {mean:7.1f}   {plain:7.1f}"


def build_report(
    form_items: Sequence[PastQuestion],
    rows: Sequence[Mapping[str, Any]],
    *,
    references: References,
    memory: Mapping[str, MemoryResult],
) -> tuple[str, int]:
    """Return the report of the newest version among `rows`, and the exit code.

    `rows` are the saved tries of one form and profile, `memory` the evidence
    per model. The models that count are those of the shown answers. Exit codes:
    0 good, 1 look closer or fault, 2 not enough answers or void.
    """
    by_id = {q.item_id: q for q in form_items}
    version = _newest_version(rows)
    current = [
        r
        for r in rows
        if tuple(r.get(k) for k in ("config_hash", "source_hash", "world_hash")) == version
        and r["item_id"] in by_id
        and r["sha"] == by_id[r["item_id"]].sha
        and r.get("reference") == references.sha
    ]
    answers: dict[str, Mapping[str, Any]] = {}
    for r in sorted(current, key=lambda r: str(r.get("at"))):
        if r["status"] == "ok":
            answers.setdefault(r["item_id"], r)
    own = [r for r in current if r["status"] == "failed"]
    scored = []
    for item_id, r in list(answers.items()):
        try:
            scored.append(score_answer(by_id[item_id], r, references.by_id[item_id]))
        except (KeyError, TypeError, ValueError):  # a damaged answer must not hide the others
            own.append(answers.pop(item_id))
    models = sorted({m for r in current for m in r.get("asked_models") or []})
    setup = [r for r in current if r["status"] == "setup_failed"]
    lost = sorted({r["item_id"] for r in own} - set(answers))
    missing = [q for q in form_items if q.item_id not in answers]

    out = [SCOPE, ""]
    if version is not None:
        out.append(f"Version: config {version[0]}, source {version[1]}, world {version[2]}")
    if len(current) < len(rows):
        out.append(f"{len(rows) - len(current)} tries of older versions are not counted.")
    usd = sum(float(r.get("usd") or 0.0) for r in current)
    out.append(
        f"Questions {len(form_items)}, answers {len(answers)}, own failures {len(own)} "
        f"({len(lost)} without any answer), set-up failures {len(setup)}, ${usd:.4f}"
    )
    if answers:
        seconds = statistics.median(float(r["seconds"]) for r in answers.values())
        out.append(f"Median time per answer: {seconds:.0f} s")
    if missing:
        kinds = [f"{q.group} {q.what}" for q in missing]
        out.append("Missing: " + ", ".join(f"{k} {kinds.count(k)}" for k in sorted(set(kinds))))
    refused = sorted({u for r in current for u in r.get("missed") or []})
    if refused:
        out.append(f"Addresses that this copy of the world does not have ({len(refused)}):")
        out += [f"  {u[:150]}" for u in refused]
    out.append("The yields come from the US Treasury's own file, also where the bot names FRED.")

    if scored:
        out += _tables(scored)
    verdict, code = _verdict(scored, len(own), weakest(memory, models))
    return "\n".join([*out, "", *verdict]), code


def _tables(scored: Sequence[Scored]) -> list[str]:
    """The tables of points, old values and worst answers."""
    out = [
        "",
        "Expected points (0 = a correct calculation)       n       bot     plain user of its tools",
    ]
    for what, name in _NAMES.items():
        part = [s for s in scored if s.item.what == what]
        if not part:
            continue
        out.append(_line(name, part))
        for group in sorted({s.item.group for s in part}):
            out.append(_line(f"  {group}", [s for s in part if s.item.group == group]))
        tools = {s.item.item_id: (s.row.get("last_calc") or {}).get("tool") or "none" for s in part}
        for tool in sorted(set(tools.values())):
            out.append(_line(f"  last: {tool}", [s for s in part if tools[s.item.item_id] == tool]))
    hard = [s for s in scored if s.item.asked_on in HARD_DATES and s.item.group == "ecb"]
    for what, name in _NAMES.items():
        part = [s for s in hard if s.item.what == what]
        if part:
            out.append(_line(f"rates service down, {name}", part))

    out += ["", "Real points (what happened), 95% range over dates"]
    for what, name in _NAMES.items():
        part = [s for s in scored if s.item.what == what]
        if part:
            low, high = _range(part)
            mean = statistics.fmean(s.real for s in part)
            out.append(f"  {name}: {mean:+.1f} ({low:+.1f} to {high:+.1f})")
    out.append("  Outcomes of eight dates can only show very large differences.")
    numbers = [s for s in scored if s.item.what == "number"]
    if numbers:
        out.append(
            f"  Results inside P10 to P90: bot {sum(bool(s.inside) for s in numbers)}, usual swing "
            f"{sum(bool(s.first_inside) for s in numbers)}, of {len(numbers)}"
        )
    old = [s for s in scored if s.old_value]
    out += ["", f"Old values: {len(old)}"]
    out += [f"  {s.item.item_id}: {s.old_value} (run {s.row.get('run_id')})" for s in old]

    worst = sorted(scored, key=lambda s: s.expected)
    shown = [s for k, s in enumerate(worst) if k < _WORST_SHOWN or s.expected < _BAD_ANSWER]
    out += ["", "Farthest from a correct calculation (read these)"]
    for s in shown:
        calc = s.row.get("last_calc") or {}
        used = ", ".join(
            str(calc[k]) for k in ("tool", "kind", "value", "value_date") if calc.get(k) is not None
        )
        truth = f"{s.item.truth:g}" if s.item.what == "number" else str(bool(s.item.truth))
        out += [
            f"  {s.expected:.1f}  {s.item.title}",
            f"        {s.shown}; result {truth}; last calculation: {used or 'none'}; run {s.row.get('run_id')}",
        ]
    return out


def _verdict(scored: Sequence[Scored], own_failures: int, memory: str) -> tuple[list[str], int]:
    """Apply the fixed limits; the worst line decides."""
    levels: list[int] = []
    out = ["Verdict"]
    for what, name in _NAMES.items():
        part = [s.expected for s in scored if s.item.what == what]
        if part:
            mean = statistics.fmean(part)
            levels.append(_level(mean, LIMITS[what]))
            out.append(f"  {name}: {mean:.1f} -> {_WORDS[levels[-1]]}")
    old = sum(s.old_value is not None for s in scored)
    levels.append(min(2, old))
    out.append(f"  old values: {old} -> {_WORDS[levels[-1]]}")
    levels.append(0 if own_failures <= 1 else 1 if own_failures == 2 else 2)
    out.append(f"  own failures: {own_failures} -> {_WORDS[levels[-1]]}")

    words = {
        "not_run": "not run",
        "proves_nothing": "found nothing, also where the model may remember; "
        "the dates are the argument",
    }
    out.append(f"  memory test: {words.get(memory, memory)}")
    if memory == "leak":
        return [*out, "VOID: the model knows results of this exam."], 2
    if len(scored) < MIN_ANSWERS:
        return [*out, f"NOT ENOUGH ANSWERS: {len(scored)}, at least {MIN_ANSWERS} are needed."], 2
    worst = max(levels)
    return [*out, f"RESULT: {_WORDS[worst].upper()}"], 0 if worst == 0 else 1
