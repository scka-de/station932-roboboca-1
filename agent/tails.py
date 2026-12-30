"""Extra percentile points that make the two ends of a number or date forecast fade out.

The model gives nine percentiles, P5 to P95. What lies outside them is shaped by
the forecasting library: at an open bound half of the missing 5% goes beyond the
bound and the other half is spread evenly up to P5 (or P95); at a closed bound
all of it is spread evenly. A result far from P5 then counts as likely as one
next to it, and for dates the past can receive several points of probability.

This module returns a few more points per side, so that the chance of being
further out halves again and again with the distance (an exponential tail),
at a speed taken from the model's own spread. At a closed bound the tail is cut
off and scaled so that the whole 5% stays inside the range. Only the standard
library is used. Called by `agent.answer`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

_TAIL_LEVELS: tuple[float, ...] = (0.04, 0.03, 0.02)
_END_SHARE = 0.05
_MIN_BEYOND = 0.01
_MAX_BEYOND = 0.048
_LEVEL_GAP = 0.002
_PAST_SHARE = 0.005
_CURVE_STEPS = 200

Point = tuple[float, float]


def _check_scale(lower: float, upper: float, zero_point: float | None) -> None:
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("bounds must be finite with lower < upper")
    if zero_point is not None and not (math.isfinite(zero_point) and zero_point < lower):
        raise ValueError("zero_point must be finite and below lower")


def location_of(value: float, lower: float, upper: float, zero_point: float | None) -> float:
    """Return the position of `value` on Metaculus's scale: 0 = lower bound, 1 = upper bound.

    Linear without a zero point, logarithmic with one. Raises `ValueError` when a
    value lies so far below the range that a logarithmic scale cannot place it.
    """
    _check_scale(lower, upper, zero_point)
    if not math.isfinite(value):
        raise ValueError("value must be finite")
    if zero_point is None:
        return (value - lower) / (upper - lower)
    ratio = (upper - zero_point) / (lower - zero_point)
    inner = (value - lower) * (ratio - 1) / (upper - lower) + 1
    if not inner > 0:
        raise ValueError("value cannot be placed on the logarithmic scale")
    return math.log(inner) / math.log(ratio)


def value_at(location: float, lower: float, upper: float, zero_point: float | None) -> float:
    """Return the value at `location` (0 = lower bound, 1 = upper bound), the opposite of `location_of`."""
    _check_scale(lower, upper, zero_point)
    if not math.isfinite(location):
        raise ValueError("location must be finite")
    if zero_point is None:
        return lower + (upper - lower) * location
    ratio = (upper - zero_point) / (lower - zero_point)
    return lower + (upper - lower) * (ratio**location - 1) / (ratio - 1)


def _secondary_location(
    value: float, lower: float, upper: float, zero_point: float | None
) -> float:
    """Place P10, P50 or P90; a value on the zero point gets the library's tiny positive offset."""
    if zero_point is not None and value <= zero_point:
        value = zero_point + 1e-10
    return location_of(value, lower, upper, zero_point)


def _side(
    values: Sequence[float],
    *,
    upper_side: bool,
    lower: float,
    upper: float,
    zero_point: float | None,
    is_open: bool,
    outcomes: int | None,
    now: float | None,
) -> list[Point]:
    """Return the points beyond P5 (lower side) or beyond P95 (upper side), in rising order."""
    margin = 1.0 if upper - lower > 100 else 0.01 * (upper - lower)
    if upper_side:
        edge, near, mid = values[8], values[7], values[4]
        inside = edge < upper if is_open else edge < upper - margin
        inside = inside and edge > lower
    else:
        edge, near, mid = values[0], values[1], values[4]
        inside = edge > lower if is_open else edge > lower + margin
        inside = inside and edge < upper
    if not inside:
        return []

    def distance(value: float) -> float:
        place = _secondary_location(value, lower, upper, zero_point)
        return 1 - place if upper_side else place

    place = location_of(edge, lower, upper, zero_point)
    e = 1 - place if upper_side else place
    n, m = distance(near), distance(mid)

    if not upper_side and now is not None and lower < now < edge:
        return _past_of_date(e, now, lower, upper, zero_point, is_open)

    width = 1 / outcomes if outcomes else 0.0
    speed = max(2 * abs(n - e), 0.4 * abs(m - e), 2 * width)
    if speed <= 0:
        return []
    cut = math.exp(-e / speed)

    def at(distance_from_bound: float) -> float:
        place = 1 - distance_from_bound if upper_side else distance_from_bound
        return value_at(place, lower, upper, zero_point)

    points: list[tuple[float, float]] = []  # (share beyond, distance from the bound)
    if is_open:
        beyond = max(_MIN_BEYOND, _END_SHARE * cut)
        if beyond > _MAX_BEYOND:
            return []
        for share in _TAIL_LEVELS:
            if share < beyond + _LEVEL_GAP:
                continue
            dist = e - speed * math.log(_END_SHARE / share)
            if dist > 0:
                points.append((share, dist))
        points.append((beyond, 0.0))
    else:
        for share in _TAIL_LEVELS:
            dist = e + speed * math.log(cut + (1 - cut) * share / _END_SHARE)
            points.append((share, dist))
        closest = at(points[-1][1])
        too_close = closest >= upper - margin if upper_side else closest <= lower + margin
        if too_close:
            return []

    result: list[Point] = []
    for share, dist in points:
        value = (upper if upper_side else lower) if dist == 0.0 else at(dist)
        result.append((1 - share if upper_side else share, value))
    result.sort(key=lambda point: point[0])
    return result


def _past_of_date(
    e: float,
    now: float,
    lower: float,
    upper: float,
    zero_point: float | None,
    is_open: bool,
) -> list[Point]:
    """Return the one point that cuts the share of the past when P5 of a date is still to come.

    The library gives the past `0.05 * t / e` (closed bound) or
    `0.025 + 0.025 * t / e` (open bound), with `t` the position of now. The past
    gets 0.5% instead, not zero, because an event may have happened without being
    reported yet. No point is added when that would raise the past or when P5 is
    less than one step of the curve after now: the curve cannot show so short a rise.
    """
    t = location_of(now, lower, upper, zero_point)
    today = 0.05 * t / e if not is_open else 0.025 + 0.025 * t / e
    if today <= _PAST_SHARE or e - t < 1 / _CURVE_STEPS:
        return []
    return [(_PAST_SHARE, now)]


def tail_points(
    values: Sequence[float],
    *,
    lower: float,
    upper: float,
    zero_point: float | None,
    open_lower: bool,
    open_upper: bool,
    outcomes: int | None = None,
    now: float | None = None,
) -> tuple[list[Point], list[Point]]:
    """Return the extra points `(below P5, above P95)` as `(level, value)`, both in rising order.

    `values` are the nine percentiles P5 to P95 as the model gave them, not
    decreasing. `outcomes` is the number of outcomes of a discrete question: the
    tail then reaches at least two outcomes. `now` (Unix time) is for date
    questions only. A side without points is an empty list. May raise `ValueError`.
    """
    if len(values) != 9:
        raise ValueError("nine percentile values are needed")
    _check_scale(lower, upper, zero_point)
    if any(not math.isfinite(v) for v in values):
        raise ValueError("percentile values must be finite")
    if any(a > b for a, b in itertools.pairwise(values)):
        raise ValueError("percentile values must not decrease")
    if outcomes is not None and outcomes < 1:
        raise ValueError("outcomes must be positive")
    common = {
        "lower": lower,
        "upper": upper,
        "zero_point": zero_point,
        "outcomes": outcomes,
        "now": now,
    }
    below = _side(values, upper_side=False, is_open=open_lower, **common)  # type: ignore[arg-type]
    above = _side(values, upper_side=True, is_open=open_upper, **common)  # type: ignore[arg-type]
    return below, above
