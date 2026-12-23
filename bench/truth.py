"""Exact posterior probability formulas and expected log-score loss for the test bench.

Uses only the Python standard library (`math`). Called by `bench.world` when
generating ground-truth probabilities, `bench.check` when validating the
generator against the formulas, and `bench.report` when scoring forecasts.
"""

from __future__ import annotations

import math
from typing import Any

_COUNT_PRIOR_SHAPE = 4.0
_COUNT_PRIOR_RATE = 0.2
_STAGE_PRIOR_ALPHA = 3.0
_STAGE_PRIOR_BETA = 2.0
_PROB_CLAMP_LOW = 0.01
_PROB_CLAMP_HIGH = 0.99


def _require_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _lbeta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def count_probability(total: int, weeks: int, open_weeks: int, extra: int, at_least: int) -> float:
    """Return posterior `P(X + extra >= at_least)` for Poisson calls with a Gamma(4, 0.2) prior.

    After `total` calls across `weeks` observed weeks, the rate is
    `Gamma(4 + total, 0.2 + weeks)`, so calls over `open_weeks` future weeks
    follow a negative binomial distribution. Raises `ValueError` for negative
    or non-integer inputs.
    """
    total = _require_nonneg_int(total, "total")
    weeks = _require_nonneg_int(weeks, "weeks")
    open_weeks = _require_nonneg_int(open_weeks, "open_weeks")
    extra = _require_nonneg_int(extra, "extra")
    at_least = _require_nonneg_int(at_least, "at_least")

    needed = at_least - extra
    if needed <= 0:
        return 1.0
    if open_weeks == 0:
        return 0.0

    r = _COUNT_PRIOR_SHAPE + total
    p = (_COUNT_PRIOR_RATE + weeks) / (_COUNT_PRIOR_RATE + weeks + open_weeks)
    log_p = math.log(p)
    log_1mp = math.log1p(-p)
    lg_r = math.lgamma(r)

    terms = [
        math.exp(math.lgamma(k + r) - math.lgamma(k + 1) - lg_r + r * log_p + k * log_1mp)
        for k in range(needed)
    ]
    prob = 1.0 - math.fsum(terms)
    return min(1.0, max(0.0, prob))


def stage_probability(approved: int, sittings_seen: int, sittings_left: int, needed: int) -> float:
    """Return posterior `P(approvals >= needed)` over `sittings_left` with a Beta(3, 2) prior.

    After `approved` approvals in `sittings_seen` sittings, the per-sitting
    approval probability is `Beta(3 + approved, 2 + sittings_seen - approved)`
    and future approvals follow a beta-binomial distribution. Raises `ValueError`
    on negative inputs or when `approved > sittings_seen`.
    """
    approved = _require_nonneg_int(approved, "approved")
    sittings_seen = _require_nonneg_int(sittings_seen, "sittings_seen")
    sittings_left = _require_nonneg_int(sittings_left, "sittings_left")
    needed = _require_nonneg_int(needed, "needed")
    if approved > sittings_seen:
        raise ValueError(f"approved ({approved}) cannot exceed sittings_seen ({sittings_seen})")

    if needed == 0:
        return 1.0
    if needed > sittings_left:
        return 0.0

    a = _STAGE_PRIOR_ALPHA + approved
    b = _STAGE_PRIOR_BETA + (sittings_seen - approved)
    log_b_ab = _lbeta(a, b)
    lg_n1 = math.lgamma(sittings_left + 1)

    terms = [
        math.exp(
            lg_n1
            - math.lgamma(k + 1)
            - math.lgamma(sittings_left - k + 1)
            + _lbeta(a + k, b + sittings_left - k)
            - log_b_ab
        )
        for k in range(needed, sittings_left + 1)
    ]
    return min(1.0, max(0.0, math.fsum(terms)))


def price_probability(last: float, step: float, above: float, sd: float, weeks: int) -> float:
    """Return `P(price > above)` after `weeks` normal steps of `N(0, sd^2)` plus a fixed `step`.

    Raises `ValueError` for non-finite inputs, `sd <= 0`, or `weeks <= 0`.
    """
    last_f = _require_finite_float(last, "last")
    step_f = _require_finite_float(step, "step")
    above_f = _require_finite_float(above, "above")
    sd_f = _require_finite_float(sd, "sd")
    if sd_f <= 0.0:
        raise ValueError(f"sd must be > 0, got {sd!r}")
    if isinstance(weeks, bool) or not isinstance(weeks, int) or weeks <= 0:
        raise ValueError(f"weeks must be an integer > 0, got {weeks!r}")

    z = (last_f + step_f - above_f) / (sd_f * math.sqrt(weeks))
    prob = 0.5 * math.erfc(-z / math.sqrt(2.0))
    return min(1.0, max(0.0, prob))


def points_lost(p_true: float, p: float) -> float:
    """Return expected log-score loss in points (`100 * KL(p_true || clamp(p, 0.01, 0.99))`).

    Clamps `p` to `[0.01, 0.99]` to match the agent's binary probability bounds.
    Raises `ValueError` if either probability is non-finite or outside `[0, 1]`.
    """
    t = _require_finite_float(p_true, "p_true")
    pf = _require_finite_float(p, "p")
    if not (0.0 <= t <= 1.0):
        raise ValueError(f"p_true must be in [0, 1], got {p_true!r}")
    if not (0.0 <= pf <= 1.0):
        raise ValueError(f"p must be in [0, 1], got {p!r}")

    q = min(_PROB_CLAMP_HIGH, max(_PROB_CLAMP_LOW, pf))
    terms: list[float] = []
    if t > 0.0:
        terms.append(t * math.log(t / q))
    if t < 1.0:
        terms.append((1.0 - t) * math.log((1.0 - t) / (1.0 - q)))
    return max(0.0, 100.0 * math.fsum(terms))
