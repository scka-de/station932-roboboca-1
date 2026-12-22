"""Pure scoring formulas for binary, multiple-choice, and continuous forecasts.

Called by `evaluation.report` and the test suite. Implements Metaculus
baseline scores, spot-peer paired differences, Brier score, and decile
calibration tables without performing any file or network I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from evaluation.records import ResolutionRecord, parse_utc_datetime
from forecast_log.records import payload_problems

CONTINUOUS_TYPES = frozenset({"numeric", "discrete", "date"})
SCORABLE_TYPES = frozenset({"binary", "multiple_choice"}) | CONTINUOUS_TYPES


class Unscorable(ValueError):
    """Raised when a forecast cannot be scored, carrying a machine-readable reason."""

    def __init__(self, reason: str, message: str = "") -> None:
        self.reason = reason
        super().__init__(message or reason)


@dataclass(frozen=True)
class OutcomeProbability:
    """Forecast probability `p` and reference `baseline_p` assigned to the realized outcome."""

    p: float
    baseline_p: float


def _is_finite_positive(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0.0
    )


def resolution_to_bucket(
    resolution: str,
    *,
    lower: float,
    upper: float,
    zero_point: float | None,
    n_inbound: int,
    is_date: bool,
) -> int:
    """Map a resolved continuous or date value to its CDF PMF bucket index.

    Returns `0` for below-lower-bound outcomes, `1..n_inbound` for in-range
    outcomes (supporting optional log scaling via `zero_point`), and
    `n_inbound + 1` for above-upper-bound outcomes. Raises `ValueError` on
    invalid bounds, `n_inbound < 1`, or an unparseable resolution string.
    """
    if n_inbound < 1:
        raise ValueError(f"n_inbound must be >= 1, got {n_inbound}")
    if not (math.isfinite(lower) and math.isfinite(upper) and upper > lower):
        raise ValueError(f"Invalid bounds: lower={lower}, upper={upper}")

    text = resolution.strip()
    if text == "below_lower_bound":
        return 0
    if text == "above_upper_bound":
        return n_inbound + 1

    if is_date:
        dt = parse_utc_datetime(text)
        if dt is None:
            raise ValueError(f"Invalid date resolution: {resolution!r}")
        x = dt.timestamp()
    else:
        x = float(text)
        if not math.isfinite(x):
            raise ValueError(f"Non-finite numeric resolution: {resolution!r}")

    if x < lower:
        return 0
    if x > upper:
        return n_inbound + 1
    if x == upper:
        return n_inbound

    if zero_point is None:
        u = (x - lower) / (upper - lower)
    else:
        if lower <= zero_point:
            raise ValueError(
                f"lower_bound ({lower}) must be greater than zero_point ({zero_point})"
            )
        r = (upper - zero_point) / (lower - zero_point)
        u = (
            math.log((x - lower) * (r - 1.0) + (upper - lower)) - math.log(upper - lower)
        ) / math.log(r)

    return max(int(u * n_inbound + 1 - 1e-10), 1)


def outcome_probability(
    question_type: str,
    question: dict[str, Any],
    payload: dict[str, Any] | None,
    resolution: ResolutionRecord,
) -> OutcomeProbability:
    """Compute the probability a forecast payload assigned to the resolved outcome.

    Validates the question type, resolution status, and payload structure,
    then returns an `OutcomeProbability(p, baseline_p)`. Raises `Unscorable`
    with a categorized `reason` (for example `annulled`, `hidden`,
    `not_resolved`, `invalid_payload`, or `bad_resolution`) if it cannot be
    scored.
    """
    if question_type not in SCORABLE_TYPES:
        raise Unscorable("unsupported_type", f"Question type {question_type!r} is not scorable")

    if resolution.status == "annulled" or resolution.resolution in {
        "annulled",
        "ambiguous",
    }:
        raise Unscorable("annulled", "Question was annulled or resolved ambiguously")

    if resolution.range_lower is not None or resolution.range_upper is not None:
        raise Unscorable("range_resolution", "Range resolutions are not scored")

    if resolution.status == "hidden":
        raise Unscorable("hidden", "Resolution is hidden from this account")

    if resolution.status != "resolved":
        raise Unscorable("not_resolved", f"Question status is {resolution.status!r}, not resolved")

    if resolution.resolution is None:
        raise Unscorable("hidden", "Resolved question has no visible resolution value")

    if payload is None:
        raise Unscorable("no_payload", "Forecast record has no payload")

    problems = payload_problems(payload, question)
    if problems:
        raise Unscorable("invalid_payload", "; ".join(problems))

    if question_type == "binary":
        if "probability_yes" not in payload:
            raise Unscorable("invalid_payload", "Binary payload missing probability_yes")
        res_norm = resolution.resolution.strip().lower()
        p_yes = float(payload["probability_yes"])
        if res_norm == "yes":
            p = p_yes
        elif res_norm == "no":
            p = 1.0 - p_yes
        else:
            raise Unscorable(
                "bad_resolution",
                f"Unexpected binary resolution {resolution.resolution!r}",
            )
        if not _is_finite_positive(p):
            raise Unscorable("invalid_payload", f"Outcome probability must be > 0, got {p}")
        return OutcomeProbability(p=p, baseline_p=0.5)

    if question_type == "multiple_choice":
        if "probability_yes_per_category" not in payload:
            raise Unscorable(
                "invalid_payload",
                "Multiple choice payload missing probability_yes_per_category",
            )
        probs = payload["probability_yes_per_category"]
        k = len(probs)
        if k < 2:
            raise Unscorable(
                "invalid_payload", f"Multiple choice payload must have >= 2 options, got {k}"
            )
        res_opt = resolution.resolution
        if res_opt in probs:
            p = float(probs[res_opt])
        else:
            options = question.get("options")
            if isinstance(options, list) and options and options[-1] in probs:
                p = float(probs[options[-1]])
            elif "Other" in probs:
                p = float(probs["Other"])
            else:
                raise Unscorable(
                    "bad_resolution",
                    f"Resolved option {res_opt!r} not in payload and no fallback option available",
                )
        if not _is_finite_positive(p):
            raise Unscorable("invalid_payload", f"Outcome probability must be > 0, got {p}")
        return OutcomeProbability(p=p, baseline_p=1.0 / k)

    # Continuous: numeric, discrete, date
    if "continuous_cdf" not in payload:
        raise Unscorable("invalid_payload", "Continuous payload missing continuous_cdf")
    cdf = [float(v) for v in payload["continuous_cdf"]]
    n_inbound = len(cdf) - 1
    try:
        lower = float(question["lower_bound"])
        upper = float(question["upper_bound"])
        zero_point_raw = question.get("zero_point")
        zero_point = float(zero_point_raw) if zero_point_raw is not None else None
        open_lower = bool(question["open_lower_bound"])
        open_upper = bool(question["open_upper_bound"])
    except (KeyError, TypeError, ValueError) as exc:
        raise Unscorable(
            "bad_resolution", f"Question snapshot missing continuous bounds: {exc}"
        ) from exc

    try:
        bucket = resolution_to_bucket(
            resolution.resolution,
            lower=lower,
            upper=upper,
            zero_point=zero_point,
            n_inbound=n_inbound,
            is_date=(question_type == "date"),
        )
    except ValueError as exc:
        raise Unscorable("bad_resolution", str(exc)) from exc

    pmf = [cdf[0]] + [cdf[i + 1] - cdf[i] for i in range(n_inbound)] + [1.0 - cdf[-1]]
    p = pmf[bucket]
    if not _is_finite_positive(p):
        raise Unscorable("invalid_payload", f"Outcome probability must be > 0, got {p}")

    open_bounds = int(open_lower) + int(open_upper)
    if bucket == 0 or bucket == n_inbound + 1:
        baseline_p = 0.05
    else:
        baseline_p = (1.0 - 0.05 * open_bounds) / n_inbound
    return OutcomeProbability(p=p, baseline_p=baseline_p)


def baseline_score(question_type: str, outcome: OutcomeProbability) -> float:
    """Return the official Metaculus baseline score for `outcome`.

    Uses `100 * log(p * K) / log(K)` for binary and multiple-choice questions
    and `100 * log(p / baseline_p) / 2` for continuous questions. Raises
    `ValueError` on non-positive/non-finite probabilities, `K < 2`, or an
    unknown `question_type`.
    """
    if not _is_finite_positive(outcome.p):
        raise ValueError(f"outcome.p must be finite and > 0, got {outcome.p!r}")
    if not _is_finite_positive(outcome.baseline_p):
        raise ValueError(f"outcome.baseline_p must be finite and > 0, got {outcome.baseline_p!r}")

    if question_type in {"binary", "multiple_choice"}:
        k = 1.0 / outcome.baseline_p
        if k < 2.0 - 1e-9:
            raise ValueError(f"K must be >= 2 for {question_type}, got {k}")
        return 100.0 * math.log(outcome.p * k) / math.log(k)

    if question_type in CONTINUOUS_TYPES:
        return 100.0 * math.log(outcome.p / outcome.baseline_p) / 2.0

    raise ValueError(f"Unknown question_type: {question_type!r}")


def paired_difference(question_type: str, p_a: float, p_b: float) -> float:
    """Return spot-peer points variant B (`p_b`) gains over variant A (`p_a`).

    Positive values mean B assigned higher probability to the outcome than A.
    Raises `ValueError` on non-positive/non-finite probabilities or an unknown
    `question_type`.
    """
    if not _is_finite_positive(p_a):
        raise ValueError(f"p_a must be finite and > 0, got {p_a!r}")
    if not _is_finite_positive(p_b):
        raise ValueError(f"p_b must be finite and > 0, got {p_b!r}")

    if question_type in {"binary", "multiple_choice"}:
        return 100.0 * math.log(p_b / p_a)
    if question_type in CONTINUOUS_TYPES:
        return 50.0 * math.log(p_b / p_a)
    raise ValueError(f"Unknown question_type: {question_type!r}")


def brier(p_yes: float, happened: bool) -> float:
    """Return the binary Brier score `(p_yes - y) ** 2` (0 is perfect, lower is better)."""
    y = 1.0 if happened else 0.0
    return (float(p_yes) - y) ** 2


def calibration_table(
    pairs: list[tuple[float, bool]],
) -> list[tuple[int, int, float, float]]:
    """Group `(p_yes, happened)` pairs into 10% decile buckets for calibration checks.

    Returns `(bucket, count, mean_forecast, observed_rate)` sorted by bucket
    index (`0..9`) for every non-empty decile.
    """
    buckets: dict[int, list[tuple[float, bool]]] = {}
    for p, happened in pairs:
        b = min(max(int(10 * p), 0), 9)
        buckets.setdefault(b, []).append((float(p), bool(happened)))

    rows: list[tuple[int, int, float, float]] = []
    for b in sorted(buckets.keys()):
        items = buckets[b]
        n = len(items)
        mean_p = sum(p for p, _ in items) / n
        obs_rate = sum(1.0 if y else 0.0 for _, y in items) / n
        rows.append((b, n, mean_p, obs_rate))
    return rows
