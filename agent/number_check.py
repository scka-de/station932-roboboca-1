"""Pure checks on whether a finished answer skipped calculation or made its range too narrow.

Used by `agent.loop` at most once per run when the model calls `finish`, and to
record whether inputs passed to the single-value or running-total calculators
appeared in the notes read earlier in the run. Imports only `agent.calc` and
the Python standard library.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from agent.calc import CalcRange

ASK_CLASSES: frozenset[str] = frozenset({"MARKET", "COUNT"})
MIN_WIDTH_SHARE: float = 0.7

_UNSIGNED_NUM_RE = re.compile(
    r"(?<![\d,])(?<!\d\.)(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!,\d)(?!\.\d)(?!\d)"
)


@dataclass(frozen=True)
class NumberProblem:
    """Missing calculation or overly narrow range detected on a finished answer."""

    kind: Literal["no_calc", "narrow"]
    ask: bool
    share: float | None = None
    tool: str | None = None


def find_problem(
    percentiles: Sequence[float] | None,
    calcs: Sequence[CalcRange],
    *,
    class_name: str | None,
    closed_lower: float | None = None,
    closed_upper: float | None = None,
    outcome_step: float | None = None,
) -> NumberProblem | None:
    """Return a `NumberProblem` when an answer lacks a calculation or is narrower than 0.7x the latest one.

    `percentiles` holds the nine raw percentiles P5 to P95 for numeric and
    discrete questions, or `None` for yes/no questions. `calcs` lists the
    successful calculations of the run in chronological order. Cuts the
    calculated P10..P90 span at closed bounds, ignores `summarize_values` and
    mismatched centres (answer P50 outside calculated P5..P95), and skips
    discrete questions where the gap is at most one outcome step.
    """
    if percentiles is not None and len(percentiles) != 9:
        raise ValueError("percentiles must contain 9 values")

    if not calcs:
        if percentiles is not None or class_name in ASK_CLASSES:
            return NumberProblem(kind="no_calc", ask=True)
        return None

    if percentiles is None:
        return None

    latest = calcs[-1]
    if latest.tool == "summarize_values":
        return None

    p10, p50, p90 = percentiles[1], percentiles[4], percentiles[7]
    if p50 < latest.p5 or p50 > latest.p95:
        return None

    low = max(latest.p10, closed_lower) if closed_lower is not None else latest.p10
    high = min(latest.p90, closed_upper) if closed_upper is not None else latest.p90
    if high <= low:
        return None

    if outcome_step is not None and (high - low) - (p90 - p10) <= outcome_step * 1.000001:
        return None

    share = (p90 - p10) / (high - low)
    if share < MIN_WIDTH_SHARE - 1e-9:
        return NumberProblem(
            kind="narrow",
            ask=class_name in ASK_CLASSES,
            share=share,
            tool=latest.tool,
        )
    return None


def problem_text(
    problem: NumberProblem,
    *,
    is_number: bool,
    class_name: str | None,
    has_fred: bool,
) -> str:
    """Format the one-time follow-up prompt asking the model to calculate or reconsider a narrow range."""
    if problem.kind == "narrow":
        pct = round((problem.share or 0.0) * 100)
        return (
            f"Not accepted yet: your range from P10 to P90 is only {pct}% as wide as the one you "
            "calculated. Changes over this much time were usually larger, and most ranges are too "
            "narrow. Finish again: widen the range, or keep it and name the dated fact that makes "
            "this case more certain than the past."
        )

    ending = (
        "If none of them fits, finish again with the same forecast and say in the reasoning "
        + ("what its width rests on." if is_number else "what the chance rests on.")
    )
    if class_name in ASK_CLASSES or not is_number:
        fred_part = "fred_series with target_date, " if has_fred else ""
        return (
            "Not accepted yet: this question turns on a number, and you made no calculation. "
            f"Do one now, only with numbers you have read, never from memory: {fred_part}"
            "range_from_last (one value and its date, for a traded price, a rate or a share index), "
            "count_from_totals (two or more dated totals of a counter), count_range (counts of past "
            f"equal periods) or range_from_values (a long list). Then finish again. {ending}"
        )

    fred_part = "fred_series with target_date (official statistics), " if has_fred else ""
    return (
        "Not accepted yet: this answer is a number, and you made no calculation. If past "
        "values or several estimates are at hand, use them now, only numbers you have read, "
        f"never from memory: {fred_part}range_from_values (a long list of past values), "
        "summarize_values (an ensemble, several polls or estimates), count_range or "
        f"count_from_totals (counts). Then finish again. {ending}"
    )


def _extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for match in _UNSIGNED_NUM_RE.finditer(text):
        try:
            mag = float(match.group(0).replace(",", ""))
        except ValueError:
            continue
        if not math.isfinite(mag):
            continue
        start = match.start()
        if start > 0 and text[start - 1] == "-" and (start == 1 or not text[start - 2].isalnum()):
            values.append(-mag)
        else:
            values.append(mag)
    return values


def inputs_found(numbers: Sequence[float], texts: Sequence[str]) -> bool:
    """Return True when every number in `numbers` stands in at least one text, as 1234.5 or 1,234.5."""
    if not numbers:
        return True
    targets: list[float] = []
    for raw in numbers:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return False
        num = float(raw)
        if not math.isfinite(num):
            return False
        targets.append(num)
    if not texts:
        return False

    seen = [val for text in texts for val in _extract_numbers(text)]
    return all(
        any(math.isclose(val, target, rel_tol=1e-12, abs_tol=1e-12) for val in seen)
        for target in targets
    )
