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
from forecast_log.releases import ReleaseHistory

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


def stopped_by_question_cap(events: Iterable[LogEvent], *, now: datetime) -> frozenset[int]:
    """Return questions that reached their money cap at least twice in the last 24 hours.

    Trying them again would most likely spend the same money for nothing, so
    `run_bot.main()` leaves them out of the queue until the older stop is a day old.
    """
    cutoff = _to_utc(now) - _ATTEMPT_WINDOW
    stops: dict[int, int] = {}
    for ev in events:
        if ev.event != "spending_stopped" or ev.data.get("cap") != "question":
            continue
        qid = ev.question_id
        if not isinstance(qid, int) or isinstance(qid, bool):
            continue
        try:
            at = parse_utc_datetime(ev.at)
        except ValueError:
            continue
        if at is not None and at > cutoff:
            stops[qid] = stops.get(qid, 0) + 1
    return frozenset(qid for qid, count in stops.items() if count >= 2)


def queue_rank(
    question_id: int,
    attempts: Mapping[int, Attempts],
    *,
    now: datetime,
    cool_down: bool = True,
    history: ReleaseHistory | None = None,
) -> int | None:
    """Return the priority rank for `question_id` (lower goes first), or None to defer.

    Withheld questions in `history` return None. Postponed questions with no
    attempt strictly after their postponement time return -1 so they run first
    in the next cycle. Otherwise, unattempted questions have rank 0 and
    attempted questions have rank equal to their recent attempt count (with a
    2-hour cooldown after 6 attempts when `cool_down` is True).
    """
    info = attempts.get(question_id)
    if history is not None:
        if question_id in history.withheld:
            return None
        postponed = history.postponed.get(question_id)
        if postponed is not None and (info is None or _to_utc(info.last) <= _to_utc(postponed.at)):
            return -1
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
