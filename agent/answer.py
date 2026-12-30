"""Format `finish` instructions and validate agent answers into library prediction types.

Called by `agent.loop` when building the initial user prompt (`answer_format`)
and when validating a `finish` tool call (`read_answer`). Imports only payload
validation from `forecast_log.records` so invalid forecasts are caught before
returning to the bot framework.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from forecasting_tools.data_models.multiple_choice_report import (
    PredictedOption,
    PredictedOptionList,
)
from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    DateQuestion,
    DiscreteQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from pydantic import PrivateAttr

from agent.calc import LEVELS
from agent.tails import tail_points, value_at
from forecast_log.records import payload_problems, prediction_to_payload, question_snapshot

logger = logging.getLogger(__name__)

_PERCENTILE_KEYS: tuple[str, ...] = ("5", "10", "20", "40", "50", "60", "80", "90", "95")
_PERCENTILE_KEY_RE = re.compile(r"p?(\d{1,2})(?:\.0)?(?:st|nd|rd|th|%)?")
_PLAIN_NUMBER_RE = re.compile(r"[+-]?\d+(?:\.\d+)?")
_MIN_REASONING_CHARS = 50
_MAX_REASONING_CHARS = 4000
_MAX_EARLY_WHY_CHARS = 400
_MAX_ERROR_CHARS = 300
_MIN_PILED_PERCENTILES = 3
_DAY_S = 86400.0
_EARLY_REASONING_HEADER = (
    "Early forecast: the run stopped before the final answer. This is the last valid "
    "estimate the model gave, after at least one search or page had returned a result."
)


class AnswerError(ValueError):
    """Raised when `finish` arguments are invalid for the question.

    The error message is written directly for the model so it can fix the
    answer on its next turn.
    """


class FadedDistribution(NumericDistribution):
    """The model's nine percentiles together with a finished curve whose ends fade out.

    Everything that shows percentiles (log, terminal, public comment) sees the
    nine the model gave. Everything that asks for the curve (`get_cdf`:
    aggregation, payload) gets the finished one, which was computed and checked
    when the answer was read. Without a curve, `get_cdf` is the library's own.
    """

    _curve: list[Percentile] | None = PrivateAttr(default=None)

    def get_cdf(self) -> list[Percentile]:
        """Return a copy of the finished curve; never computes one itself."""
        if self._curve is None:
            return super().get_cdf()
        return [point.model_copy() for point in self._curve]


@dataclass(frozen=True)
class Answer:
    """Validated prediction object ready for `forecasting_tools`, plus public reasoning.

    `tails` says what happened to the ends of a number or date forecast:
    "added" (fading ends were added), "none" (the rule adds nothing here),
    "failed" (the plain distribution is sent) or None (yes/no, multiple choice).
    `percentiles` holds the nine raw numbers P5 to P95 as given by the model,
    for numeric and discrete questions only (before the library shifts repeats).
    """

    prediction: float | PredictedOptionList | NumericDistribution
    reasoning: str
    tails: Literal["added", "none", "failed"] | None = None
    percentiles: tuple[float, ...] | None = None


def _short_error(text: str) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) > _MAX_ERROR_CHARS:
        return cleaned[: _MAX_ERROR_CHARS - 3] + "..."
    return cleaned


def _check_finite_number(value: Any, name: str) -> float:
    if isinstance(value, str):
        trimmed = value.strip()
        if _PLAIN_NUMBER_RE.fullmatch(trimmed) is None:
            raise AnswerError(f"{name} must be a number, not str")
        try:
            out = float(trimmed)
        except OverflowError as exc:
            raise AnswerError(f"{name} is too large to represent as a finite number") from exc
        if not math.isfinite(out):
            raise AnswerError(f"{name} must be a finite number")
        return out
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnswerError(f"{name} must be a number, not {type(value).__name__}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise AnswerError(f"{name} is too large to represent as a finite number") from exc
    if not math.isfinite(out):
        raise AnswerError(f"{name} must be a finite number")
    return out


def _parse_iso_timestamp(value: Any, key: str) -> float:
    if not isinstance(value, str) or not value.strip():
        raise AnswerError(f"percentile {key!r} must be an ISO date string like '2027-06-15'")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
        dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        return dt.timestamp()
    except (ValueError, OverflowError) as exc:
        raise AnswerError(
            f"percentile {key!r} is not a valid ISO date or datetime: {value!r}"
        ) from exc


def _format_utc_date(dt: datetime) -> str:
    aware = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return aware.strftime("%Y-%m-%d")


def _by_class_start_placeholder(*, is_binary: bool) -> dict[str, Any]:
    start: dict[str, Any] = {
        "kind": "<price|odds|poll|consensus|history|count|status|none>",
    }
    if is_binary:
        start["value"] = "<chance of YES, 0 to 1, or null>"
    start["source"] = "<name>"
    start["date"] = "<YYYY-MM-DD>"
    start["same_question"] = "<true or false>"
    return start


def _by_class_instructions(*, is_binary: bool) -> str:
    if is_binary:
        start_schema = (
            '{"kind": "price|odds|poll|consensus|history|count|status|none", '
            '"value": <chance of YES it implies, 0 to 1, or null>, '
            '"source": "<name>", "date": "<YYYY-MM-DD>", "same_question": <true or false>}'
        )
    else:
        start_schema = (
            '{"kind": "price|odds|poll|consensus|history|count|status|none", '
            '"source": "<name>", "date": "<YYYY-MM-DD>", "same_question": <true or false>}'
        )
    return (
        '\nAlso give "class" and "start", before "reasoning":\n'
        '"class": one name from the METHODS list.\n'
        f'"start": where your forecast began: {start_schema}.\n'
        '"price" means a market where people trade, never Metaculus or another forecast site; '
        'surveys are "poll"; use "none" when you had nothing.\n'
        '"same_question" is true only when the event, the terms and the deadline are all the same as here.'
    )


def _open_bound_note(question: NumericQuestion | DateQuestion, lower: str, upper: str) -> str:
    """Explain what an open bound means, or return "" when both bounds are closed.

    Without it, models that expect a result beyond the range stack their
    percentiles on the bound, which sends the opposite of what they believe.
    """
    is_date = isinstance(question, DateQuestion)
    examples: list[str] = []
    if question.open_upper_bound:
        side = "later than" if is_date else "above"
        examples.append(
            f"if a result {side} {upper} is more likely than not, p50 and all higher "
            f"percentiles must be {side} {upper}"
        )
    if question.open_lower_bound:
        side = "earlier than" if is_date else "below"
        examples.append(
            f"if a result {side} {lower} is more likely than not, p50 and all lower "
            f"percentiles must be {side} {lower}"
        )
    if not examples:
        return ""
    note = (
        "An open bound is not a limit: the result can lie beyond it, and so can your percentiles. "
        f"Never stack percentiles on an open bound. For example, {'; '.join(examples)}.\n"
    )
    if is_date and question.open_upper_bound:
        note += (
            "An event that does not happen in time usually counts as later than the upper bound.\n"
        )
    return note


def answer_format(question: MetaculusQuestion, by_class: bool = False) -> str:
    """Describe the exact `finish` arguments for `question` with placeholders and bounds.

    For numbers and dates it also explains open bounds. Puts `reasoning` first
    (after `class` and `start` when `by_class=True`) and uses non-numeric
    placeholders so echoing the example back unchanged fails validation. Raises
    `TypeError` for unsupported question types.
    """
    is_binary = isinstance(question, BinaryQuestion)

    def _with_optional_class(args_body: dict[str, Any]) -> dict[str, Any]:
        if not by_class:
            return args_body
        return {
            "class": "<name from METHODS>",
            "start": _by_class_start_placeholder(is_binary=is_binary),
            **args_body,
        }

    suffix = _by_class_instructions(is_binary=is_binary) if by_class else ""

    if isinstance(question, BinaryQuestion):
        example = {
            "thought": "<short final note>",
            "tool": "finish",
            "args": _with_optional_class(
                {
                    "reasoning": "<public reasoning, 80 to 300 words>",
                    "probability": "<number from 0.01 to 0.99>",
                }
            ),
        }
        return (
            "Finish format (binary question): give a probability strictly between 0 and 1 "
            "(not a percent; clamped to 0.01..0.99).\n"
            f"Example: {json.dumps(example)}{suffix}"
        )

    if isinstance(question, MultipleChoiceQuestion):
        probs_example = dict.fromkeys(question.options, "<number in 0..1>")
        example = {
            "thought": "<short final note>",
            "tool": "finish",
            "args": _with_optional_class(
                {
                    "reasoning": "<public reasoning, 80 to 300 words>",
                    "probabilities": probs_example,
                }
            ),
        }
        return (
            "Finish format (multiple choice): give every listed option exactly once with "
            f"probabilities summing to 1.0. Options: {question.options}.\n"
            f"Example: {json.dumps(example)}{suffix}"
        )

    if isinstance(question, (DiscreteQuestion, NumericQuestion)):
        lo_val = (
            question.nominal_lower_bound
            if isinstance(question, DiscreteQuestion) and question.nominal_lower_bound is not None
            else question.lower_bound
        )
        hi_val = (
            question.nominal_upper_bound
            if isinstance(question, DiscreteQuestion) and question.nominal_upper_bound is not None
            else question.upper_bound
        )
        lo_desc = f"{lo_val} ({'open' if question.open_lower_bound else 'closed'})"
        hi_desc = f"{hi_val} ({'open' if question.open_upper_bound else 'closed'})"
        unit = question.unit_of_measure or "no unit"
        pcts = dict.fromkeys(_PERCENTILE_KEYS, "<number>")
        example = {
            "thought": "<short final note>",
            "tool": "finish",
            "args": _with_optional_class(
                {
                    "reasoning": "<public reasoning, 80 to 300 words>",
                    "percentiles": pcts,
                }
            ),
        }
        kind = "discrete" if isinstance(question, DiscreteQuestion) else "numeric"
        return (
            f"Finish format ({kind} question): give all nine non-decreasing percentiles "
            f"5, 10, 20, 40, 50, 60, 80, 90, 95. Unit: {unit}. "
            f"Bounds: lower={lo_desc}, upper={hi_desc}.\n"
            f"{_open_bound_note(question, str(lo_val), str(hi_val))}"
            f"Example: {json.dumps(example)}{suffix}"
        )

    if isinstance(question, DateQuestion):
        lo_desc = f"{_format_utc_date(question.lower_bound)} ({'open' if question.open_lower_bound else 'closed'})"
        hi_desc = f"{_format_utc_date(question.upper_bound)} ({'open' if question.open_upper_bound else 'closed'})"
        pcts = dict.fromkeys(_PERCENTILE_KEYS, "<ISO date YYYY-MM-DD>")
        example = {
            "thought": "<short final note>",
            "tool": "finish",
            "args": _with_optional_class(
                {
                    "reasoning": "<public reasoning, 80 to 300 words>",
                    "percentiles": pcts,
                }
            ),
        }
        return (
            "Finish format (date question): give all nine non-decreasing ISO dates "
            f"5, 10, 20, 40, 50, 60, 80, 90, 95 (UTC when no offset). "
            f"Bounds: lower={lo_desc}, upper={hi_desc}.\n"
            f"{_open_bound_note(question, _format_utc_date(question.lower_bound), _format_utc_date(question.upper_bound))}"
            f"Example: {json.dumps(example)}{suffix}"
        )

    raise TypeError(f"Unsupported question type: {type(question).__name__}")


def early_format(question: MetaculusQuestion) -> str:
    """Tell the model how to send `estimate` for this kind of question."""
    estimate_example: dict[str, Any] = {"why": "<one sentence with the main reason>"}
    if isinstance(question, BinaryQuestion):
        estimate_example["probability"] = "<number from 0.01 to 0.99>"
    elif isinstance(question, MultipleChoiceQuestion):
        estimate_example["probabilities"] = dict.fromkeys(question.options, "<number in 0..1>")
    elif isinstance(question, (DiscreteQuestion, NumericQuestion)):
        estimate_example["percentiles"] = dict.fromkeys(_PERCENTILE_KEYS, "<number>")
    elif isinstance(question, DateQuestion):
        estimate_example["percentiles"] = dict.fromkeys(_PERCENTILE_KEYS, "<ISO date YYYY-MM-DD>")
    else:
        raise TypeError(f"Unsupported question type: {type(question).__name__}")

    example = {
        "thought": "<short notes>",
        "estimate": estimate_example,
        "tool": "<tool name>",
        "args": {"<name>": "<value>"},
    }
    return (
        "In this run a reply that uses a tool has one more key. After you have read at least "
        'one result, add "estimate": your forecast as it stands now, with the same fields for '
        "the numbers as in finish. It is used only if this conversation breaks off. It does not "
        "bind you: change it whenever the facts do.\n"
        f"Example: {json.dumps(example)}"
    )


def read_early(
    estimate: Any,
    question: MetaculusQuestion,
    *,
    clean: Callable[[str], str],
    now: datetime | None = None,
) -> Answer:
    """Turn `estimate` into an answer whose public reasoning says it is early. Raises `AnswerError`."""
    if not isinstance(estimate, Mapping):
        raise AnswerError("estimate must be a JSON object")

    raw_why = estimate.get("why")
    if isinstance(raw_why, str):
        why_clean = " ".join(clean(raw_why).split())[:_MAX_EARLY_WHY_CHARS]
    else:
        why_clean = ""

    if why_clean:
        reasoning = f"{_EARLY_REASONING_HEADER}\nMain reason at that point: {why_clean}"
    else:
        reasoning = _EARLY_REASONING_HEADER

    return read_answer({**estimate, "reasoning": reasoning}, question, now=now)


def _read_reasoning(args: Mapping[str, Any]) -> str:
    raw = args.get("reasoning")
    if not isinstance(raw, str):
        raise AnswerError("reasoning must be a string of at least 50 characters")
    text = raw.strip()
    if len(text) < _MIN_REASONING_CHARS:
        raise AnswerError(
            f"reasoning is too short ({len(text)} chars); write at least {_MIN_REASONING_CHARS} characters"
        )
    return text[:_MAX_REASONING_CHARS]


def _read_binary(args: Mapping[str, Any]) -> float:
    if "probability" not in args:
        raise AnswerError("missing 'probability' field")
    val = _check_finite_number(args["probability"], "probability")
    if val <= 0.0 or val >= 1.0:
        raise AnswerError(
            "probability must be strictly between 0 and 1: use a number from 0.01 to 0.99, not percent"
        )
    return max(0.01, min(0.99, val))


def _read_multiple_choice(
    args: Mapping[str, Any], question: MultipleChoiceQuestion
) -> PredictedOptionList:
    raw = args.get("probabilities")
    if not isinstance(raw, Mapping):
        raise AnswerError("'probabilities' must be an object mapping option names to numbers")

    canonical = {opt.strip().lower(): opt for opt in question.options}
    matched: dict[str, float] = {}
    extra: list[str] = []

    for k, v in raw.items():
        if not isinstance(k, str):
            raise AnswerError("option names in 'probabilities' must be strings")
        norm = k.strip().lower()
        opt = canonical.get(norm)
        if opt is None:
            extra.append(k)
            continue
        if opt in matched:
            raise AnswerError(f"option {opt!r} was given more than once")
        num = _check_finite_number(v, f"probability for {opt!r}")
        if num < 0.0 or num > 1.0:
            raise AnswerError(f"probability for {opt!r} must be in [0, 1], got {num}")
        matched[opt] = num

    missing = [opt for opt in question.options if opt not in matched]
    if missing or extra:
        parts: list[str] = []
        if missing:
            parts.append(f"missing options: {missing}")
        if extra:
            parts.append(f"unknown options: {extra}")
        raise AnswerError("; ".join(parts))

    ordered_vals = [matched[opt] for opt in question.options]
    total = sum(ordered_vals)
    if total < 0.98 or total > 1.02:
        raise AnswerError(f"probabilities sum to {total:.4f}; they must sum to 1.0 (0.98 to 1.02)")

    k_opts = len(ordered_vals)
    floor = min(0.005, 0.5 / k_opts)
    vals = [v / total for v in ordered_vals]
    locked: set[int] = set()
    while True:
        newly_below = [i for i in range(k_opts) if i not in locked and vals[i] < floor]
        if not newly_below:
            break
        locked.update(newly_below)
        for i in locked:
            vals[i] = floor
        rem_mass = 1.0 - floor * len(locked)
        free_idxs = [i for i in range(k_opts) if i not in locked]
        free_sum = sum(vals[i] for i in free_idxs)
        if free_sum <= 0.0:
            even = rem_mass / len(free_idxs)
            for i in free_idxs:
                vals[i] = even
        else:
            scale = rem_mass / free_sum
            for i in free_idxs:
                vals[i] *= scale

    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=opt, probability=prob)
            for opt, prob in zip(question.options, vals, strict=True)
        ]
    )


def _read_percentiles_map(args: Mapping[str, Any]) -> dict[str, Any]:
    raw = args.get("percentiles")
    if not isinstance(raw, Mapping):
        raise AnswerError(
            "'percentiles' must be an object with keys 5, 10, 20, 40, 50, 60, 80, 90, 95"
        )
    normalized: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(k, str):
            match = _PERCENTILE_KEY_RE.fullmatch(k.strip().lower())
            norm_key = str(int(match.group(1))) if match is not None else k
        else:
            norm_key = repr(k)
        if norm_key in normalized:
            raise AnswerError(f"percentile {norm_key!r} is given twice")
        normalized[norm_key] = v

    keys = set(normalized.keys())
    expected = set(_PERCENTILE_KEYS)
    if keys != expected:
        missing = sorted(expected - keys, key=int)
        extra = sorted(keys - expected)
        parts: list[str] = []
        if missing:
            parts.append(f"missing percentiles: {missing}")
        if extra:
            parts.append(f"unexpected percentiles: {extra}")
        raise AnswerError("; ".join(parts))
    return normalized


def _refuse_pile_at_open_bound(
    vals: Sequence[float],
    question: NumericQuestion | DateQuestion,
    *,
    lower: float,
    upper: float,
    show: Callable[[float], str],
) -> None:
    """Raise `AnswerError` when three or more percentiles sit on the inner edge of an open bound.

    The edge is the outermost step of the grid that Metaculus uses; for dates at
    least one day, because models answer with "the last day". Such a pile
    almost always means "beyond the bound", but would be sent as "inside the
    range". Discrete questions are left alone: there one step is one real outcome.
    """
    if isinstance(question, DiscreteQuestion):
        return
    step = 1 / ((question.cdf_size or 201) - 1)
    min_width = _DAY_S if isinstance(question, DateQuestion) else 0.0
    edges = []
    if question.open_upper_bound:
        inner = min(value_at(1 - step, lower, upper, question.zero_point), upper - min_width)
        edges.append(("upper", upper, inner, upper, "above"))
    if question.open_lower_bound:
        inner = max(value_at(step, lower, upper, question.zero_point), lower + min_width)
        edges.append(("lower", lower, lower, inner, "below"))
    for name, bound, start, end, side in edges:
        piled = [k for k, v in zip(_PERCENTILE_KEYS, vals, strict=True) if start <= v <= end]
        if len(piled) >= _MIN_PILED_PERCENTILES:
            raise AnswerError(
                f"p{piled[0]} to p{piled[-1]} are stacked on the open {name} bound {show(bound)}. "
                f"That says the result is inside the range. If you believe it lies {side} the bound, "
                f"give values {side} {show(bound)}; if not, spread them inside the range"
            )


def _read_numeric(
    args: Mapping[str, Any], question: NumericQuestion | DiscreteQuestion
) -> tuple[NumericDistribution, list[float]]:
    raw = _read_percentiles_map(args)
    vals = [_check_finite_number(raw[k], f"percentile {k!r}") for k in _PERCENTILE_KEYS]
    for i in range(len(vals) - 1):
        if vals[i] > vals[i + 1]:
            raise AnswerError(
                f"percentiles must be non-decreasing: p{_PERCENTILE_KEYS[i]}={vals[i]} > p{_PERCENTILE_KEYS[i + 1]}={vals[i + 1]}"
            )
    if not question.open_lower_bound and vals[0] < question.lower_bound:
        raise AnswerError(
            f"lower bound {question.lower_bound} is closed; p5 ({vals[0]}) cannot be below it"
        )
    if not question.open_upper_bound and vals[-1] > question.upper_bound:
        raise AnswerError(
            f"upper bound {question.upper_bound} is closed; p95 ({vals[-1]}) cannot be above it"
        )
    _refuse_pile_at_open_bound(
        vals, question, lower=question.lower_bound, upper=question.upper_bound, show=str
    )
    declared = [Percentile(percentile=lv, value=val) for lv, val in zip(LEVELS, vals, strict=True)]
    try:
        return NumericDistribution.from_question(declared, question), vals
    except Exception as exc:
        raise AnswerError(_short_error(f"{type(exc).__name__}: {exc}")) from exc


def _read_date(
    args: Mapping[str, Any], question: DateQuestion
) -> tuple[NumericDistribution, list[float]]:
    raw = _read_percentiles_map(args)
    vals = [_parse_iso_timestamp(raw[k], k) for k in _PERCENTILE_KEYS]
    for i in range(len(vals) - 1):
        if vals[i] > vals[i + 1]:
            raise AnswerError(
                f"percentiles must be non-decreasing: p{_PERCENTILE_KEYS[i]} > p{_PERCENTILE_KEYS[i + 1]}"
            )
    lo_ts = question.lower_bound.timestamp()
    hi_ts = question.upper_bound.timestamp()
    if not question.open_lower_bound and vals[0] < lo_ts:
        raise AnswerError(
            f"lower bound {_format_utc_date(question.lower_bound)} is closed; p5 cannot be before it"
        )
    if not question.open_upper_bound and vals[-1] > hi_ts:
        raise AnswerError(
            f"upper bound {_format_utc_date(question.upper_bound)} is closed; p95 cannot be after it"
        )
    _refuse_pile_at_open_bound(
        vals,
        question,
        lower=lo_ts,
        upper=hi_ts,
        show=lambda ts: _format_utc_date(datetime.fromtimestamp(ts, UTC)),
    )
    declared = [Percentile(percentile=lv, value=val) for lv, val in zip(LEVELS, vals, strict=True)]
    try:
        return NumericDistribution.from_question(declared, question), vals
    except Exception as exc:
        raise AnswerError(_short_error(f"{type(exc).__name__}: {exc}")) from exc


def _check_tail_order(
    below: Sequence[tuple[float, float]],
    above: Sequence[tuple[float, float]],
    vals: Sequence[float],
) -> None:
    """Raise `ValueError` unless the extra points rise in level, never fall in value and stay outside P5..P95."""
    for points in (below, above):
        for (lv_a, v_a), (lv_b, v_b) in itertools.pairwise(points):
            if not lv_a < lv_b or v_a > v_b:
                raise ValueError("tail points are not in rising order")
        for lv, val in points:
            if not math.isfinite(lv) or not math.isfinite(val):
                raise ValueError("tail point is not finite")
    if any(not 0 < lv < LEVELS[0] or val > vals[0] for lv, val in below):
        raise ValueError("tail point below P5 is out of place")
    if any(not LEVELS[-1] < lv < 1 or val < vals[-1] for lv, val in above):
        raise ValueError("tail point above P95 is out of place")


def _with_tails(
    plain: NumericDistribution,
    vals: Sequence[float],
    question: NumericQuestion | DiscreteQuestion | DateQuestion,
    now: datetime | None,
) -> tuple[NumericDistribution, Literal["added", "none", "failed"]]:
    """Return the distribution with fading ends, and what was done.

    The curve is computed and checked here, completely, from the nine values as
    the model gave them (the plain distribution has already moved repeated
    values). Any failure returns the plain distribution with "failed": the
    model could not repair it, so it never becomes an `AnswerError`.
    """
    is_date = isinstance(question, DateQuestion)
    if is_date and now is None:
        return plain, "none"
    try:
        now_ts: float | None = None
        if is_date and now is not None:
            now_ts = (now.replace(tzinfo=UTC) if now.tzinfo is None else now).timestamp()
        cdf_size = question.cdf_size or 201
        below, above = tail_points(
            vals,
            lower=plain.lower_bound,
            upper=plain.upper_bound,
            zero_point=question.zero_point,
            open_lower=question.open_lower_bound,
            open_upper=question.open_upper_bound,
            outcomes=cdf_size - 1 if isinstance(question, DiscreteQuestion) else None,
            now=now_ts,
        )
        if not below and not above:
            return plain, "none"
        _check_tail_order(below, above, vals)
        nine = [Percentile(percentile=lv, value=v) for lv, v in zip(LEVELS, vals, strict=True)]
        extra = [Percentile(percentile=lv, value=v) for lv, v in [*below, *above]]
        wider = NumericDistribution.from_question(
            sorted([*nine, *extra], key=lambda p: p.percentile), question
        )
        curve = wider.get_cdf()
        fields = {name: getattr(plain, name) for name in NumericDistribution.model_fields}
        fields["declared_percentiles"] = list(plain.declared_percentiles)
        fields["cdf_size"] = cdf_size
        faded = FadedDistribution.model_construct(**fields)
        faded._curve = curve
        payload = prediction_to_payload(faded, question)
        if payload is None:
            raise ValueError("no payload")
        problems = payload_problems(payload, question_snapshot(question))
        if problems:
            raise ValueError("payload problems")
        return faded, "added"
    except Exception as exc:  # noqa: BLE001 - a failure here must never lose the answer
        logger.warning("Fading ends not added (%s); sending the plain curve", type(exc).__name__)
        return plain, "failed"


def read_answer(
    args: Mapping[str, Any], question: MetaculusQuestion, *, now: datetime | None = None
) -> Answer:
    """Validate `finish` arguments and convert them into the library's prediction type.

    Runs `prediction_to_payload` and `payload_problems` on the constructed
    prediction so invalid distributions or edge-case library errors surface as
    `AnswerError` (message <= 300 chars). Raises `TypeError` for unsupported
    question types. For numbers and dates it then adds fading ends (see
    `agent.tails`); `now` is needed for dates only. A failure of that step
    returns the plain distribution with `tails == "failed"`.
    """
    if not isinstance(
        question,
        (BinaryQuestion, MultipleChoiceQuestion, NumericQuestion, DiscreteQuestion, DateQuestion),
    ):
        raise TypeError(f"Unsupported question type: {type(question).__name__}")

    if not isinstance(args, Mapping):
        raise AnswerError("finish args must be a JSON object")

    reasoning = _read_reasoning(args)

    prediction: float | PredictedOptionList | NumericDistribution
    parsed: list[float] | None = None
    if isinstance(question, BinaryQuestion):
        prediction = _read_binary(args)
    elif isinstance(question, MultipleChoiceQuestion):
        prediction = _read_multiple_choice(args, question)
    elif isinstance(question, (DiscreteQuestion, NumericQuestion)):
        prediction, parsed = _read_numeric(args, question)
    else:
        prediction, parsed = _read_date(args, question)

    try:
        payload = prediction_to_payload(prediction, question)
        if payload is None:
            raise AnswerError("prediction produced no payload")
        problems = payload_problems(payload, question_snapshot(question))
    except AnswerError:
        raise
    except Exception as exc:
        raise AnswerError(_short_error(f"{type(exc).__name__}: {exc}")) from exc

    if problems:
        raise AnswerError(_short_error("; ".join(problems)))

    if parsed is not None and isinstance(prediction, NumericDistribution):
        assert isinstance(question, (NumericQuestion, DiscreteQuestion, DateQuestion))
        prediction, tails = _with_tails(prediction, parsed, question, now)
        raw_pcts = (
            tuple(parsed) if isinstance(question, (DiscreteQuestion, NumericQuestion)) else None
        )
        return Answer(
            prediction=prediction,
            reasoning=reasoning,
            tails=tails,
            percentiles=raw_pcts,
        )

    return Answer(prediction=prediction, reasoning=reasoning)
