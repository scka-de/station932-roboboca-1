"""Order unanswered questions by recent publishing attempts so failing ones do not block the queue.

Called by `run_bot.main()` when `--publish` is enabled, reading `run_started`
events from the last 24 hours to push recently attempted questions behind fresh
ones and cool down repeatedly failing questions.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from evaluation.records import parse_utc_datetime
from forecast_log.records import LogEvent

_ATTEMPT_WINDOW = timedelta(hours=24)
_COOLDOWN_AFTER_ATTEMPTS = 6
_COOLDOWN_DURATION = timedelta(hours=2)


@dataclass(frozen=True)
class Attempts:
    """Publishing runs that included a question in the last 24 hours."""

    count: int
    last: datetime


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def read_attempts(events: Iterable[LogEvent], *, now: datetime) -> dict[int, Attempts]:
    """Count recent publishing attempts per question id from `run_started` events.

    Includes only `run_started` events within the last 24 hours before `now`
    that have `publish` set to True. Each event contributes at most one attempt
    per question id listed in `question_ids`.
    """
    now_utc = _to_utc(now)
    cutoff = now_utc - _ATTEMPT_WINDOW
    counts: dict[int, int] = {}
    last_seen: dict[int, datetime] = {}

    for ev in events:
        if ev.event != "run_started":
            continue
        if ev.data.get("publish") is not True:
            continue
        try:
            ev_time = parse_utc_datetime(ev.at)
        except ValueError:
            continue
        if ev_time is None or ev_time < cutoff:
            continue
        raw_ids = ev.data.get("question_ids")
        if not isinstance(raw_ids, list):
            continue
        seen_in_event: set[int] = set()
        for raw_qid in raw_ids:
            if isinstance(raw_qid, int) and not isinstance(raw_qid, bool):
                seen_in_event.add(raw_qid)
        for qid in seen_in_event:
            counts[qid] = counts.get(qid, 0) + 1
            prev = last_seen.get(qid)
            if prev is None or ev_time > prev:
                last_seen[qid] = ev_time

    return {qid: Attempts(count=counts[qid], last=last_seen[qid]) for qid in counts}


def queue_rank(
    question_id: int,
    attempts: Mapping[int, Attempts],
    *,
    now: datetime,
    cool_down: bool = True,
) -> int | None:
    """Return the priority rank for `question_id` (lower goes first), or None to defer.

    Unattempted questions have rank 0; attempted questions have rank equal to
    their recent attempt count. When `cool_down` is True, once a question
    reaches 6 attempts it returns None until at least 2 hours have passed since
    its last attempt; when False, it returns the attempt count without deferring.
    """
    info = attempts.get(question_id)
    if info is None:
        return 0
    if cool_down:
        now_utc = _to_utc(now)
        if (
            info.count >= _COOLDOWN_AFTER_ATTEMPTS
            and (now_utc - _to_utc(info.last)) < _COOLDOWN_DURATION
        ):
            return None
    return info.count
