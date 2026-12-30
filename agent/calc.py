"""Pure arithmetic helpers for time-series ranges, single-value swings, value summaries, and counts.

Called by `agent.tools` (`range_from_values`, `range_from_last`,
`summarize_values`, `count_range`, `count_from_totals`, and `fred_series`) to
compute percentile ranges and threshold probabilities without letting the model
do mental math or run arbitrary code. `ValueError` messages are written for the
model.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np

LEVELS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.40, 0.50, 0.60, 0.80, 0.90, 0.95)
SHAPE: tuple[float, ...] = (
    -1.5866,
    -1.1756,
    -0.7395,
    -0.2162,
    0.0,
    0.2162,
    0.7395,
    1.1756,
    1.5866,
)
_MAX_COUNT_MU = 100_000.0
_MAX_LAST_STEPS = 260
_MAX_TOTALS_AHEAD_DAYS = 365
_MIN_TOTALS_SPAN_DAYS = 5
_PACE_LOOKBACK_DAYS = 14
_TOUCH_DAILY_OFFSET = 0.5826


@dataclass(frozen=True)
class Swing:
    """Usual yearly movement of one kind of value, and how it is counted."""

    yearly: float
    weekdays: bool
    ratio: bool
    note: str


# Round numbers, checked against past prices.
KINDS: dict[str, Swing] = {
    "index": Swing(0.20, True, True, "share index only, no other index"),
    "currency": Swing(0.08, True, True, "large free currencies"),
    "currency_emerging": Swing(0.13, True, True, "real, peso, rand"),
    "currency_managed": Swing(0.04, True, True, "yuan and other steered rates"),
    "yield": Swing(0.90, True, False, "government yields, in percentage points"),
    "oil": Swing(0.40, True, True, "crude oil"),
    "commodity": Swing(0.30, True, True, "traded metals, grain, cattle; no shop or pump prices"),
    "share_calm": Swing(0.20, True, True, "very large and steady: food, utility, telecom"),
    "share": Swing(0.35, True, True, "most large companies"),
    "share_volatile": Swing(0.60, True, True, "fast growing or in trouble"),
    "share_wild": Swing(0.95, True, True, "small, biotech, tied to crypto"),
    "coin_big": Swing(0.50, False, True, "Bitcoin"),
    "coin": Swing(0.75, False, True, "Ether and other large coins"),
    "coin_wild": Swing(1.25, False, True, "small coins and tokens"),
}


@dataclass(frozen=True)
class CalcRange:
    """Five percentiles of a calculation made in this run, with the tool's name."""

    tool: str
    p5: float
    p10: float
    p50: float
    p90: float
    p95: float


@dataclass(frozen=True)
class LastRange:
    """Forecast range and threshold probabilities around one dated value."""

    percentiles: dict[float, float]
    prob_above: float | None
    prob_touch: float | None
    steps: int


@dataclass(frozen=True)
class TotalsRange:
    """Negative-binomial forecast summary for a running total from dated reports."""

    percentiles: dict[float, int]
    prob_at_least: float | None
    mean: float
    dispersion: float
    start: tuple[date, int]
    end: tuple[date, int]


@dataclass(frozen=True)
class SeriesRange:
    """Empirical forecast distribution and threshold probabilities from past series changes."""

    percentiles: dict[float, float]
    prob_above: float | None
    prob_at_least: float | None
    prob_touch: float | None
    windows: int
    independent_windows: int
    scale: str


@dataclass(frozen=True)
class ValueSummary:
    """Empirical percentiles and Jeffreys threshold shares over an unordered list of values."""

    percentiles: dict[float, float]
    share_above: float | None
    share_at_least: float | None


@dataclass(frozen=True)
class CountRange:
    """Negative-binomial forecast summary for a cumulative count over remaining periods."""

    mean: float
    percentiles: dict[float, int]
    prob_at_least: float | None
    dispersion: float


def _check_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent as a finite number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    return out


def _check_whole_nonnegative(value: Any, name: str) -> int:
    num = _check_finite_number(value, name)
    if num < 0.0 or num != math.floor(num):
        raise ValueError(f"{name} must be a non-negative whole number")
    return int(num)


def _tie_tol(threshold: float) -> float:
    return 1e-9 * max(1.0, abs(threshold))


def _check_date(value: Any, name: str) -> date:
    if not isinstance(value, date) or hasattr(value, "hour"):
        raise ValueError(f"{name} must be a date")
    return value


def _student_t_cdf(z: float) -> float:
    """Cumulative probability of a Student t distribution (df=6) scaled to unit standard deviation."""
    scaled = z * math.sqrt(1.5)
    x = scaled / math.sqrt(6.0 + scaled * scaled)
    u = 1.0 - x * x
    return 0.5 + 0.5 * x * (1.0 + 0.5 * u + 0.375 * u * u)


def series_range(
    values: Sequence[float],
    steps: int,
    *,
    threshold: float | None = None,
    scale: str = "auto",
    keep_trend: bool = True,
) -> SeriesRange:
    """Project a percentile range and threshold probabilities from historical `steps`-step changes.

    Requires `steps >= 1`, `len(values) >= steps + 20`, and at least 5
    non-overlapping windows `(len(values) - steps) // steps >= 5`. Uses
    Jeffreys smoothing on the independent window count and supports `level`,
    `ratio` (log changes), or `auto` (`ratio` when all values are positive).
    When `keep_trend` is False, removes the median `steps`-step drift scaled
    linearly by horizon `k / steps`. Raises `ValueError` on invalid inputs.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if scale not in ("auto", "level", "ratio"):
        raise ValueError("scale must be 'auto', 'level', or 'ratio'")

    vals = [_check_finite_number(v, "values") for v in values]
    n = len(vals)
    h = steps
    if n < h + 20:
        raise ValueError(f"need at least {h + 20} values for {h} steps, got {n}")
    n_windows = n - h
    indep = n_windows // h
    if indep < 5:
        raise ValueError(
            f"need at least 5 independent past windows for {h} steps, got {indep} from {n} values"
        )

    thresh = _check_finite_number(threshold, "threshold") if threshold is not None else None

    scale_used = ("ratio" if all(v > 0.0 for v in vals) else "level") if scale == "auto" else scale
    if scale_used == "ratio" and any(v <= 0.0 for v in vals):
        raise ValueError("ratio scale requires all values to be strictly positive")

    arr = np.asarray(vals, dtype=float)
    last = float(arr[-1])

    if scale_used == "ratio":
        log_arr = np.log(arr)
        changes_h = log_arr[h:] - log_arr[:-h]
        drift = float(np.median(changes_h)) if not keep_trend else 0.0
        finals = last * np.exp(changes_h - drift)
    else:
        changes_h = arr[h:] - arr[:-h]
        drift = float(np.median(changes_h)) if not keep_trend else 0.0
        finals = last + (changes_h - drift)

    pct_vals = np.percentile(finals, [lv * 100.0 for lv in LEVELS])
    percentiles = {lv: float(val) for lv, val in zip(LEVELS, pct_vals, strict=True)}

    prob_above: float | None = None
    prob_at_least: float | None = None
    prob_touch: float | None = None

    if thresh is not None:
        tol = _tie_tol(thresh)
        x_above = int(np.sum(finals > thresh + tol))
        x_at_least = int(np.sum(finals >= thresh - tol))
        prob_above = (x_above / n_windows * indep + 0.5) / (indep + 1)
        prob_at_least = (x_at_least / n_windows * indep + 0.5) / (indep + 1)

        if abs(thresh - last) <= tol:
            prob_touch = 1.0
        else:
            going_up = thresh > last
            touched = np.zeros(n_windows, dtype=bool)
            for k in range(1, h + 1):
                adj = drift * (k / h)
                if scale_used == "ratio":
                    step_changes = log_arr[k : k + n_windows] - log_arr[:n_windows]
                    path_k = last * np.exp(step_changes - adj)
                else:
                    step_changes = arr[k : k + n_windows] - arr[:n_windows]
                    path_k = last + (step_changes - adj)
                if going_up:
                    touched |= path_k >= thresh - tol
                else:
                    touched |= path_k <= thresh + tol
            x_touch = int(np.sum(touched))
            prob_touch = (x_touch / n_windows * indep + 0.5) / (indep + 1)

    return SeriesRange(
        percentiles=percentiles,
        prob_above=prob_above,
        prob_at_least=prob_at_least,
        prob_touch=prob_touch,
        windows=n_windows,
        independent_windows=indep,
        scale=scale_used,
    )


def summarize_values(
    values: Sequence[float],
    *,
    threshold: float | None = None,
) -> ValueSummary:
    """Summarize at least 5 unordered values into empirical percentiles and Jeffreys shares.

    Used for weather ensembles or lists of poll estimates. Returns `ValueSummary`
    or raises `ValueError` on fewer than 5 values or non-finite inputs.
    """
    vals = [_check_finite_number(v, "values") for v in values]
    n = len(vals)
    if n < 5:
        raise ValueError(f"need at least 5 values, got {n}")
    thresh = _check_finite_number(threshold, "threshold") if threshold is not None else None

    arr = np.asarray(vals, dtype=float)
    pct_vals = np.percentile(arr, [lv * 100.0 for lv in LEVELS])
    percentiles = {lv: float(val) for lv, val in zip(LEVELS, pct_vals, strict=True)}

    share_above: float | None = None
    share_at_least: float | None = None
    if thresh is not None:
        tol = _tie_tol(thresh)
        x_above = int(np.sum(arr > thresh + tol))
        x_at_least = int(np.sum(arr >= thresh - tol))
        share_above = (x_above + 0.5) / (n + 1)
        share_at_least = (x_at_least + 0.5) / (n + 1)

    return ValueSummary(
        percentiles=percentiles,
        share_above=share_above,
        share_at_least=share_at_least,
    )


def _negbin_pmf(k: int, r: float, log_p: float, log_1mp: float, lgamma_r: float) -> float:
    """Compute Negative Binomial P(X = k) directly via `math.lgamma` to avoid underflow."""
    log_prob = math.lgamma(k + r) - math.lgamma(k + 1) - lgamma_r + r * log_p + k * log_1mp
    return math.exp(log_prob)


def _negbin_from_base(
    base: int,
    mu: float,
    phi: float,
    thresh: float | None,
) -> tuple[dict[float, int], float | None]:
    """Compute `base + NegBin(mu, phi)` percentiles at `LEVELS` and optional `P(total >= thresh)`."""
    r = mu / (phi - 1.0)
    p = 1.0 / phi
    log_p = math.log(p)
    log_1mp = math.log1p(-p)
    lgamma_r = math.lgamma(r)

    need: int | None = None
    if thresh is not None:
        need = math.ceil(thresh - base)

    percentiles: dict[float, int] = {}
    cdf = 0.0
    cdf_at_need_minus_1: float | None = None
    if need is not None and need <= 0:
        cdf_at_need_minus_1 = 0.0

    # Upper guard: mean + 20 std devs + buffer guarantees CDF reaches > 0.999999.
    std = math.sqrt(phi * mu)
    k_limit = max(int(mu + 25.0 * std + 200), (need if need is not None and need > 0 else 0) + 1)

    k = 0
    next_level_idx = 0
    while k <= k_limit:
        pmf_k = _negbin_pmf(k, r, log_p, log_1mp, lgamma_r)
        cdf += pmf_k

        while next_level_idx < len(LEVELS) and cdf >= LEVELS[next_level_idx]:
            percentiles[LEVELS[next_level_idx]] = base + k
            next_level_idx += 1

        if need is not None and need > 0 and k == need - 1:
            cdf_at_need_minus_1 = cdf

        done_levels = next_level_idx >= len(LEVELS)
        done_thresh = need is None or need <= 0 or cdf_at_need_minus_1 is not None
        if done_levels and done_thresh:
            break
        if done_levels and k > mu + 20.0 * std + 100 and pmf_k < 1e-15:
            cdf_at_need_minus_1 = min(1.0, cdf)
            break
        k += 1

    while next_level_idx < len(LEVELS):
        percentiles[LEVELS[next_level_idx]] = base + k
        next_level_idx += 1

    prob_at_least: float | None = None
    if need is not None:
        if need <= 0:
            prob_at_least = 1.0
        else:
            f_val = 1.0 if cdf_at_need_minus_1 is None else cdf_at_need_minus_1
            prob_at_least = max(0.0, min(1.0, 1.0 - f_val))

    return percentiles, prob_at_least


def count_range(
    history: Sequence[float],
    so_far: float,
    remaining_periods: float,
    *,
    threshold: float | None = None,
) -> CountRange:
    """Forecast a cumulative count over `remaining_periods` using an overdispersed negative binomial.

    Takes at least 4 whole non-negative historical period counts, the whole
    count `so_far`, and `remaining_periods >= 0`. Accounts for both historical
    burstiness and uncertainty in the estimated mean (`1 + R / n`). Raises
    `ValueError` on invalid inputs or if the expected remaining count exceeds
    100,000.
    """
    hist = [_check_whole_nonnegative(x, "history") for x in history]
    n = len(hist)
    if n < 4:
        raise ValueError(f"need at least 4 past periods in history, got {n}")
    so_far_int = _check_whole_nonnegative(so_far, "so_far")
    rem = _check_finite_number(remaining_periods, "remaining_periods")
    if rem < 0.0:
        raise ValueError("remaining_periods must be >= 0")
    thresh = _check_finite_number(threshold, "threshold") if threshold is not None else None

    if rem == 0.0:
        prob: float | None = None
        if thresh is not None:
            prob = 1.0 if so_far_int >= thresh else 0.0
        return CountRange(
            mean=float(so_far_int),
            percentiles=dict.fromkeys(LEVELS, so_far_int),
            prob_at_least=prob,
            dispersion=1.0,
        )

    raw_mean = sum(hist) / n
    m = max(raw_mean, 0.5 / n)
    variance = sum((x - raw_mean) ** 2 for x in hist) / (n - 1)
    mu = rem * m
    if mu > _MAX_COUNT_MU:
        raise ValueError(f"expected remaining count ({mu:.1f}) exceeds limit ({_MAX_COUNT_MU:.0f})")

    phi = max(1.0, variance / m) * (1.0 + rem / n)
    percentiles, prob_at_least = _negbin_from_base(so_far_int, mu, phi, thresh)

    return CountRange(
        mean=float(so_far_int) + mu,
        percentiles=percentiles,
        prob_at_least=prob_at_least,
        dispersion=phi,
    )


def range_from_last(
    value: float,
    value_date: date,
    target_date: date,
    kind: str,
    *,
    threshold: float | None = None,
) -> LastRange:
    """Range around one known value using the typical yearly swing of `kind`.

    Uses a unit-variance Student t distribution (6 degrees of freedom) scaled by
    `yearly / sqrt(261 or 365) * sqrt(steps)`, either multiplicatively (`ratio`)
    or additively. Also computes the probability of closing above `threshold` on
    `target_date` and of touching `threshold` on any daily close up to
    `target_date`. Raises `ValueError` with a message written for the model.
    """
    if not isinstance(kind, str) or kind not in KINDS:
        valid = ", ".join(KINDS)
        raise ValueError(f"unknown kind; choose one of: {valid}")
    v_date = _check_date(value_date, "value_date")
    t_date = _check_date(target_date, "target_date")
    val = _check_finite_number(value, "value")
    thresh = _check_finite_number(threshold, "threshold") if threshold is not None else None

    swing = KINDS[kind]
    if swing.ratio and val <= 0.0:
        raise ValueError(f"value must be positive for kind {kind!r}")

    if t_date <= v_date:
        steps = 0
    elif swing.weekdays:
        steps = int(np.busday_count(v_date + timedelta(days=1), t_date + timedelta(days=1)))
    else:
        steps = (t_date - v_date).days

    if steps < 1:
        raise ValueError("target_date must be at least 1 step after value_date")
    if steps > _MAX_LAST_STEPS:
        raise ValueError(
            f"target_date is {steps} steps ahead; at most {_MAX_LAST_STEPS} steps are supported"
        )

    year_steps = 261.0 if swing.weekdays else 365.0
    width = swing.yearly / math.sqrt(year_steps) * math.sqrt(steps)
    percentiles = {
        lv: (val * math.exp(shape_z * width) if swing.ratio else val + shape_z * width)
        for lv, shape_z in zip(LEVELS, SHAPE, strict=True)
    }

    prob_above: float | None = None
    prob_touch: float | None = None
    if thresh is not None:
        if swing.ratio and thresh <= 0.0:
            prob_above = 1.0
            prob_touch = 0.0
        else:
            z = math.log(thresh / val) / width if swing.ratio else (thresh - val) / width
            prob_above = 1.0 - _student_t_cdf(z)
            if abs(thresh - val) <= _tie_tol(thresh):
                prob_touch = 1.0
            else:
                abs_z = abs(z)
                prob_touch = max(
                    1.0 - _student_t_cdf(abs_z),
                    2.0 * (1.0 - _student_t_cdf(abs_z + _TOUCH_DAILY_OFFSET / math.sqrt(steps))),
                )

    return LastRange(
        percentiles=percentiles,
        prob_above=prob_above,
        prob_touch=prob_touch,
        steps=steps,
    )


def range_from_totals(
    totals: Sequence[tuple[date, float]],
    target_date: date,
    *,
    threshold: float | None = None,
) -> TotalsRange:
    """Range of a running total from two or more dated cumulative reports.

    Picks the latest report as the end and the latest report at least 14 days
    older (or the oldest report when none is that old) as the start, then adds
    an overdispersed negative-binomial increment to `target_date`. Never falls
    below the latest total. Raises `ValueError` with a message for the model.
    """
    t_date = _check_date(target_date, "target_date")
    thresh = _check_finite_number(threshold, "threshold") if threshold is not None else None
    if len(totals) < 2:
        raise ValueError("need at least 2 dated totals")

    parsed: list[tuple[date, int]] = []
    seen_dates: set[date] = set()
    for rep_date, rep_total in totals:
        checked_date = _check_date(rep_date, "report date")
        checked_total = _check_whole_nonnegative(rep_total, "total")
        if checked_date in seen_dates:
            raise ValueError(f"duplicate report date {checked_date.isoformat()}")
        seen_dates.add(checked_date)
        parsed.append((checked_date, checked_total))

    ordered = sorted(parsed, key=lambda pair: pair[0])
    end_date, end_total = ordered[-1]
    older = [pair for pair in ordered[:-1] if (end_date - pair[0]).days >= _PACE_LOOKBACK_DAYS]
    start_date, start_total = older[-1] if older else ordered[0]

    span_days = (end_date - start_date).days
    if span_days < _MIN_TOTALS_SPAN_DAYS:
        raise ValueError(
            f"reports span only {span_days} days; give an older report too "
            f"(at least {_MIN_TOTALS_SPAN_DAYS} days)"
        )
    if end_total < start_total:
        raise ValueError("the total fell; use only totals after the revision")

    ahead_days = (t_date - end_date).days
    if ahead_days < 1:
        raise ValueError("target_date must be after the latest report date")
    if ahead_days > _MAX_TOTALS_AHEAD_DAYS:
        raise ValueError(
            f"target_date is {ahead_days} days ahead; at most {_MAX_TOTALS_AHEAD_DAYS} days are supported"
        )

    mu = 1.1 * max(float(end_total - start_total), 0.5) / span_days * ahead_days
    if mu > _MAX_COUNT_MU:
        raise ValueError(f"expected remaining count ({mu:.1f}) exceeds limit ({_MAX_COUNT_MU:.0f})")

    phi = 2.0 * (1.0 + ahead_days / span_days) + 0.16 * mu
    percentiles, prob_at_least = _negbin_from_base(end_total, mu, phi, thresh)

    return TotalsRange(
        percentiles=percentiles,
        prob_at_least=prob_at_least,
        mean=float(end_total) + mu,
        dispersion=phi,
        start=(start_date, start_total),
        end=(end_date, end_total),
    )


def steps_between(last: date, target: date, frequency: str) -> int:
    """Count observation steps between `last` and `target` for a FRED frequency label.

    Matches the start of `frequency` (longer prefixes first): `Daily, 7-Day`,
    `Daily` (weekdays), `Weekly`, `Biweekly`, `Monthly`, `Quarterly`,
    `Semiannual`, and `Annual`. Raises `ValueError` if `frequency` is unknown
    or the resulting step count is less than 1.
    """
    freq = frequency.strip()
    days = (target - last).days
    months = (target.year - last.year) * 12 + (target.month - last.month)

    if freq.startswith("Daily, 7-Day"):
        steps = days
    elif freq.startswith("Daily"):
        if target <= last:
            steps = 0
        else:
            steps = int(np.busday_count(last + timedelta(days=1), target + timedelta(days=1)))
    elif freq.startswith("Weekly"):
        steps = days // 7
    elif freq.startswith("Biweekly"):
        steps = days // 14
    elif freq.startswith("Monthly"):
        steps = months
    elif freq.startswith("Quarterly"):
        steps = months // 3
    elif freq.startswith("Semiannual"):
        steps = months // 6
    elif freq.startswith("Annual"):
        steps = months // 12
    else:
        raise ValueError(f"unsupported frequency: {frequency!r}")

    if steps < 1:
        raise ValueError("the last value is already at or after the target")
    return steps
