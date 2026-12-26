"""Decide whether to send, postpone, or withhold a forecast, and track per-question release state.

Called by `bot_runtime.bot` (decision, scope, and publishing guard) and
`bot_runtime.agent_bot` (storing `ReleaseFacts` after the confidence step).

Async context and `ReleaseSlot`:
    The agent runs inside a child `asyncio` task whose `ContextVar` changes do
    not propagate back to the parent task. `release_scope()` places one mutable
    `ReleaseSlot` in a `ContextVar` before forecasting begins; child tasks fill
    `slot.facts` via `note_release_facts()`, and the parent reads `slot.facts`
    and sets `slot.held` before Metaculus submission.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from forecasting_tools.data_models.questions import MetaculusQuestion

from agent.confidence import price_level
from forecast_log.releases import Postponed

LATER_CYCLE_FITS_MIN = 100.0
MAX_WITHHELD_24H = 3


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class ReleaseFacts:
    """What one finished try says about its own answer."""

    question_id: int
    agent_run: str
    final: float | None
    price: float | None
    price_age_days: int | None
    dropped_price: float | None
    problem: str | None


@dataclass(frozen=True)
class ReleaseDecision:
    """Send, postpone, or withhold decision together with reason and timing."""

    action: str
    reason: str | None
    try_number: int
    minutes_left: float | None
    distance: float | None


def score_deadline(question: MetaculusQuestion, now: datetime) -> datetime | None:
    """Return the earlier of closing and reveal time in UTC, or None if neither is usable.

    Ignores `cp_reveal_time` when it is not strictly after `open_time` (when
    known) or is already at or before `now`.
    """
    now_utc = _to_utc(now)
    open_dt = _to_utc(question.open_time) if question.open_time is not None else None
    close_dt = _to_utc(question.close_time) if question.close_time is not None else None
    raw_reveal = getattr(question, "cp_reveal_time", None)
    reveal_dt = _to_utc(raw_reveal) if raw_reveal is not None else None

    valid_reveal: datetime | None = None
    if reveal_dt is not None and reveal_dt > now_utc and (open_dt is None or reveal_dt > open_dt):
        valid_reveal = reveal_dt

    candidates = [dt for dt in (close_dt, valid_reveal) if dt is not None]
    return min(candidates) if candidates else None


def decide(
    facts: ReleaseFacts | None,
    *,
    earlier: Postponed | None,
    minutes_left: float | None,
    withheld_24h: int,
) -> ReleaseDecision:
    """Choose `send`, `postpone`, or `withhold` from price distance, earlier try, and time left.

    Pure function using `agent.confidence.price_level` for the distance check
    after verifying finiteness. Order of rules: not judged, non-binary, no
    usable price (`price_dropped`, `price_lost`, or none), not far, first try
    with enough time for a later cycle (`postpone`), 24-hour withholding cap
    (`limit_reached`), and finally `withhold`.
    """
    try_number = 2 if earlier is not None else 1

    if (
        facts is None
        or facts.problem is not None
        or (facts.final is not None and not _is_finite_number(facts.final))
        or (facts.price is not None and not _is_finite_number(facts.price))
        or (minutes_left is not None and not _is_finite_number(minutes_left))
    ):
        return ReleaseDecision(
            action="send",
            reason="not_judged",
            try_number=try_number,
            minutes_left=minutes_left if _is_finite_number(minutes_left) else None,
            distance=None,
        )

    if facts.final is None:
        return ReleaseDecision(
            action="send",
            reason=None,
            try_number=try_number,
            minutes_left=minutes_left,
            distance=None,
        )

    if facts.price is None:
        if facts.dropped_price is not None:
            reason: str | None = "price_dropped"
        elif earlier is not None:
            reason = "price_lost"
        else:
            reason = None
        return ReleaseDecision(
            action="send",
            reason=reason,
            try_number=try_number,
            minutes_left=minutes_left,
            distance=None,
        )

    level, distance = price_level(facts.final, facts.price)
    if level != "low":
        return ReleaseDecision(
            action="send",
            reason=None,
            try_number=try_number,
            minutes_left=minutes_left,
            distance=distance,
        )

    if earlier is None and (minutes_left is None or minutes_left >= LATER_CYCLE_FITS_MIN):
        return ReleaseDecision(
            action="postpone",
            reason="price_far",
            try_number=1,
            minutes_left=minutes_left,
            distance=distance,
        )

    if withheld_24h >= MAX_WITHHELD_24H:
        return ReleaseDecision(
            action="send",
            reason="limit_reached",
            try_number=try_number,
            minutes_left=minutes_left,
            distance=distance,
        )

    return ReleaseDecision(
        action="withhold",
        reason="price_far",
        try_number=try_number,
        minutes_left=minutes_left,
        distance=distance,
    )


@dataclass
class ReleaseSlot:
    """Mutable holder shared by the tasks of one question."""

    facts: ReleaseFacts | None = None
    held: bool = False


_current_release_slot: ContextVar[ReleaseSlot | None] = ContextVar(
    "_current_release_slot", default=None
)


@contextmanager
def release_scope() -> Iterator[ReleaseSlot]:
    """Bind a fresh `ReleaseSlot` to `_current_release_slot` for one question."""
    slot = ReleaseSlot()
    token = _current_release_slot.set(slot)
    try:
        yield slot
    finally:
        _current_release_slot.reset(token)


def current_release_slot() -> ReleaseSlot | None:
    """Return the active `ReleaseSlot` from `_current_release_slot`, or None outside a scope."""
    return _current_release_slot.get()


def note_release_facts(facts: ReleaseFacts) -> None:
    """Store `facts` in the active `ReleaseSlot` (last call wins); does nothing outside a scope."""
    slot = _current_release_slot.get()
    if slot is not None:
        slot.facts = facts


def is_held() -> bool:
    """Return True when the active question's forecast must not be posted."""
    slot = _current_release_slot.get()
    return bool(slot.held) if slot is not None else False
