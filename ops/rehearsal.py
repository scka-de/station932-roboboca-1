"""Track automatic testing-area rehearsal rounds, rank repeated questions, and format reports.

Called by `run_bot.py` when publishing to `bot-testing-area` on GitHub Actions.
Reads `events.jsonl` to group publishing runs of one bot version into
rehearsal rounds (the first lasts one day, later ones three), decides which previously answered questions should be
repeated next, identifies questions given up after 3 tries, and renders a
plain-text pass/fail report. Pure over `LogEvent` iterables; never raises.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from forecast_log.checks import evidence_status
from forecast_log.records import LogEvent
from forecast_log.releases import ReleaseHistory, read_release_history

FIRST_ROUND_LENGTH = timedelta(days=1)
ROUND_LENGTH = timedelta(days=3)
MAX_PAID_ROUNDS = 3
PASSED_ROUNDS_NEEDED = 2
MIN_QUESTIONS_IN_PASSED_ROUND = 5
MAX_TRIES = 3
THIRD_TRY_WAIT = timedelta(hours=12)
RECENT_FORECAST = timedelta(hours=12)
LATE_AFTER = timedelta(hours=3)
MAX_LATE, MAX_FIRST_FAILED, MAX_NOTHING_READ = 1, 3, 1

_CUT_SHORT_REASONS = frozenset({"time", "ask_timeout", "money"})


def round_length(index: int) -> timedelta:
    """Return the length of round `index` (0 = first): one day, then three days."""
    return FIRST_ROUND_LENGTH if index == 0 else ROUND_LENGTH


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _parse_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return _to_utc(dt)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _valid_key_part(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value != "unknown"


@dataclass(frozen=True)
class VersionKey:
    """What makes two runs the same version of the bot."""

    variant: str
    config_hash: str
    source_hash: str


@dataclass(frozen=True)
class RehearsalRound:
    """What this version did in one rehearsal round, by question id. All times in UTC."""

    key: VersionKey
    started_at: datetime | None
    tries: dict[int, tuple[datetime, ...]]
    sent: dict[int, datetime]
    first_failed: frozenset[int]
    nothing_read: frozenset[int]
    cut_short: frozenset[int]
    with_price: frozenset[int]
    history: ReleaseHistory


@dataclass(frozen=True)
class _StartedRun:
    run_id: str
    at: datetime
    order: int
    question_ids: tuple[int, ...]


def _empty_round(key: VersionKey) -> RehearsalRound:
    return RehearsalRound(
        key=key,
        started_at=None,
        tries={},
        sent={},
        first_failed=frozenset(),
        nothing_read=frozenset(),
        cut_short=frozenset(),
        with_price=frozenset(),
        history=ReleaseHistory(postponed={}, withheld={}),
    )


def _is_waiting_postponed(question_id: int, round_: RehearsalRound) -> bool:
    postponed = round_.history.postponed.get(question_id)
    if postponed is None:
        return False
    post_at = _to_utc(postponed.at)
    tries = round_.tries.get(question_id, ())
    return not any(_to_utc(t) > post_at for t in tries)


def _extract_valid_qids(raw_ids: Any) -> tuple[int, ...]:
    if not isinstance(raw_ids, list):
        return ()
    seen: set[int] = set()
    out: list[int] = []
    for item in raw_ids:
        if _is_strict_int(item) and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def read_rounds(
    events: Iterable[LogEvent],
    key: VersionKey,
    *,
    now: datetime,
) -> tuple[RehearsalRound, ...]:
    """Return all rounds of `key`, oldest first; the last one is the current round (may be empty).

    Matches publishing `run_started` events whose `variant`, `config_hash`, and
    `source_hash` all equal `key` (missing, null, or `"unknown"` parts never
    match) and that list at least one valid integer question id. Starts a new
    round whenever a run begins `round_length` or more after the current
    round's start, or appends an empty current round when `now` is that long
    after the last round's start. Skips malformed events and never raises.
    """
    if not (
        _valid_key_part(key.variant)
        and _valid_key_part(key.config_hash)
        and _valid_key_part(key.source_hash)
    ):
        return (_empty_round(key),)

    try:
        event_list = list(events)
    except Exception:  # noqa: BLE001 - malformed iterable returns an empty round
        return (_empty_round(key),)

    all_run_starts: list[tuple[datetime, str]] = []
    finished_runs: set[str] = set()
    matching_runs: list[_StartedRun] = []

    for idx, ev in enumerate(event_list):
        try:
            ev_name = getattr(ev, "event", None)
            run_id = getattr(ev, "run_id", None)
            if not isinstance(run_id, str) or not run_id:
                continue
            if ev_name == "run_finished":
                finished_runs.add(run_id)
                continue
            if ev_name != "run_started":
                continue
            ev_dt = _parse_utc(getattr(ev, "at", None))
            if ev_dt is None:
                continue
            all_run_starts.append((ev_dt, run_id))

            data = getattr(ev, "data", None)
            if not isinstance(data, Mapping) or data.get("publish") is not True:
                continue
            variant = data.get("variant")
            cfg_hash = data.get("config_hash")
            src_hash = data.get("source_hash")
            if not (
                _valid_key_part(variant) and _valid_key_part(cfg_hash) and _valid_key_part(src_hash)
            ):
                continue
            if variant != key.variant or cfg_hash != key.config_hash or src_hash != key.source_hash:
                continue
            qids = _extract_valid_qids(data.get("question_ids"))
            if not qids:
                continue
            matching_runs.append(_StartedRun(run_id=run_id, at=ev_dt, order=idx, question_ids=qids))
        except Exception:  # noqa: BLE001 - skip malformed events
            continue

    if not matching_runs:
        return (_empty_round(key),)

    matching_runs.sort(key=lambda r: (r.at, r.order))
    matching_run_ids = {r.run_id for r in matching_runs}

    # Index events belonging to matching runs only.
    submits_by_run: dict[str, list[tuple[datetime, int, int]]] = {}
    releases_by_run: dict[str, list[LogEvent]] = {}
    agent_fin_by_run_q: dict[tuple[str, int], list[Mapping[str, Any]]] = {}

    for idx, ev in enumerate(event_list):
        try:
            run_id = getattr(ev, "run_id", None)
            if not isinstance(run_id, str) or run_id not in matching_run_ids:
                continue
            ev_name = getattr(ev, "event", None)
            if ev_name == "submit_succeeded":
                qid = getattr(ev, "question_id", None)
                ev_dt = _parse_utc(getattr(ev, "at", None))
                if _is_strict_int(qid) and ev_dt is not None:
                    submits_by_run.setdefault(run_id, []).append((ev_dt, idx, qid))
            elif ev_name == "release_decision":
                releases_by_run.setdefault(run_id, []).append(ev)
            elif ev_name == "agent_finished":
                qid = getattr(ev, "question_id", None)
                data = getattr(ev, "data", None)
                if _is_strict_int(qid) and isinstance(data, Mapping):
                    agent_fin_by_run_q.setdefault((run_id, qid), []).append(data)
        except Exception:  # noqa: BLE001 - skip malformed events
            continue

    # Partition matching runs into rounds.
    grouped_runs: list[list[_StartedRun]] = []
    for run in matching_runs:
        if not grouped_runs or (run.at - grouped_runs[-1][0].at) >= round_length(
            len(grouped_runs) - 1
        ):
            grouped_runs.append([run])
        else:
            grouped_runs[-1].append(run)

    rounds: list[RehearsalRound] = []
    for runs in grouped_runs:
        round_start = runs[0].at
        tries_lists: dict[int, list[datetime]] = {}
        first_run_for_q: dict[int, _StartedRun] = {}
        for run in runs:
            for qid in run.question_ids:
                tries_lists.setdefault(qid, []).append(run.at)
                if qid not in first_run_for_q:
                    first_run_for_q[qid] = run

        # Earliest submit_succeeded per question in this round.
        sent: dict[int, datetime] = {}
        sent_order: dict[int, tuple[datetime, int]] = {}
        sent_run: dict[int, str] = {}
        submit_qids_by_run: dict[str, set[int]] = {}
        round_release_events: list[LogEvent] = []
        held_qids_by_run: dict[str, set[int]] = {}
        with_price: set[int] = set()

        for run in runs:
            for ev_dt, idx, qid in submits_by_run.get(run.run_id, ()):
                submit_qids_by_run.setdefault(run.run_id, set()).add(qid)
                prev = sent_order.get(qid)
                if prev is None or (ev_dt, idx) < prev:
                    sent_order[qid] = (ev_dt, idx)
                    sent[qid] = ev_dt
                    sent_run[qid] = run.run_id

            for rev in releases_by_run.get(run.run_id, ()):
                round_release_events.append(rev)
                data = getattr(rev, "data", None)
                qid = getattr(rev, "question_id", None)
                if (
                    isinstance(data, Mapping)
                    and data.get("publish") is True
                    and _is_strict_int(qid)
                ):
                    if data.get("action") in ("postpone", "withhold"):
                        held_qids_by_run.setdefault(run.run_id, set()).add(qid)
                    if _is_finite_number(data.get("price")):
                        with_price.add(qid)

        history = read_release_history(round_release_events)

        first_failed: set[int] = set()
        for qid, first_run in first_run_for_q.items():
            run_over = first_run.run_id in finished_runs or any(
                other_at > first_run.at and other_id != first_run.run_id
                for other_at, other_id in all_run_starts
            )
            if not run_over:
                continue
            if qid not in submit_qids_by_run.get(
                first_run.run_id, ()
            ) and qid not in held_qids_by_run.get(first_run.run_id, ()):
                first_failed.add(qid)

        nothing_read: set[int] = set()
        cut_short: set[int] = set()
        for qid, run_id in sent_run.items():
            fin_list = agent_fin_by_run_q.get((run_id, qid))
            if not fin_list:
                continue
            last_fin = fin_list[-1]
            if evidence_status(last_fin)[0] == "none":
                nothing_read.add(qid)
            if last_fin.get("forced_by") in _CUT_SHORT_REASONS:
                cut_short.add(qid)

        rounds.append(
            RehearsalRound(
                key=key,
                started_at=round_start,
                tries={qid: tuple(dts) for qid, dts in tries_lists.items()},
                sent=sent,
                first_failed=frozenset(first_failed),
                nothing_read=frozenset(nothing_read),
                cut_short=frozenset(cut_short),
                with_price=frozenset(with_price),
                history=history,
            )
        )

    now_utc = _to_utc(now)
    last_start = rounds[-1].started_at
    if last_start is not None and (now_utc - _to_utc(last_start)) >= round_length(len(rounds) - 1):
        rounds.append(_empty_round(key))

    return tuple(rounds)


def repeat_rank(
    question_id: int,
    last_forecast_at: datetime | None,
    round_: RehearsalRound,
    *,
    now: datetime,
) -> int | None:
    """Return the queue rank of an answered question (lower goes first), or None to skip it now."""
    if question_id in round_.sent or question_id in round_.history.withheld:
        return None
    if _is_waiting_postponed(question_id, round_):
        return 999
    tries = round_.tries.get(question_id, ())
    if len(tries) >= MAX_TRIES:
        return None
    now_utc = _to_utc(now)
    if last_forecast_at is None or (now_utc - _to_utc(last_forecast_at)) < RECENT_FORECAST:
        return None
    if len(tries) == 1:
        return 1000
    if len(tries) == 0:
        return 1001
    if (now_utc - _to_utc(tries[1])) < THIRD_TRY_WAIT:
        return None
    return 1002


def given_up(question_ids: Collection[int], round_: RehearsalRound) -> tuple[int, ...]:
    """Return sorted ids with 3 or more tries that are neither sent, withheld, nor waiting postponed."""
    out: list[int] = []
    for qid in sorted(set(question_ids)):
        if qid in round_.sent or qid in round_.history.withheld:
            continue
        if _is_waiting_postponed(qid, round_):
            continue
        if len(round_.tries.get(qid, ())) >= MAX_TRIES:
            out.append(qid)
    return tuple(out)


def _late_ids(question_ids: Collection[int], round_: RehearsalRound, *, now: datetime) -> list[int]:
    now_utc = _to_utc(now)
    late: list[int] = []
    for qid in sorted(set(question_ids)):
        tries = round_.tries.get(qid, ())
        if not tries:
            continue
        first_try = _to_utc(tries[0])
        done_candidates: list[datetime] = []
        if qid in round_.sent:
            done_candidates.append(_to_utc(round_.sent[qid]))
        if qid in round_.history.withheld:
            done_candidates.append(_to_utc(round_.history.withheld[qid]))
        if done_candidates:
            if (min(done_candidates) - first_try) > LATE_AFTER:
                late.append(qid)
        elif (now_utc - first_try) > LATE_AFTER:
            late.append(qid)
    return late


def verdict(question_ids: Collection[int], round_: RehearsalRound, *, now: datetime) -> str:
    """Return `'PASSED'`, `'NOT PASSED'`, or `'running'` for `round_` over `question_ids`."""
    qids = set(question_ids)
    late = _late_ids(qids, round_, now=now)
    first_failed = [q for q in qids if q in round_.first_failed]
    nothing_read = [q for q in qids if q in round_.nothing_read]
    if (
        len(late) > MAX_LATE
        or len(first_failed) > MAX_FIRST_FAILED
        or len(nothing_read) > MAX_NOTHING_READ
    ):
        return "NOT PASSED"

    done = (
        {q for q in qids if q in round_.sent}
        | {q for q in qids if q in round_.history.withheld}
        | set(given_up(qids, round_))
    )
    if qids - done:
        return "running"
    return "PASSED"


def _closed_round(round_: RehearsalRound, index: int) -> tuple[bool, int]:
    """Judge an earlier round over the questions it tried: `(passed, how many questions)`."""
    if round_.started_at is None:
        return False, 0
    tried = set(round_.tries) | set(round_.sent) | set(round_.history.withheld)
    end_at = _to_utc(round_.started_at) + round_length(index)
    return verdict(tried, round_, now=end_at) == "PASSED", len(tried)


def repeats_done(rounds: Sequence[RehearsalRound]) -> str | None:
    """Return why a paid version repeats no more questions, or None while it should go on.

    Looks only at the rounds before the current one. A round counts as passed
    here only with at least 5 questions, because one or two prove little.
    """
    passed = 0
    for index, round_ in enumerate(rounds[:-1]):
        ok, count = _closed_round(round_, index)
        if ok and count >= MIN_QUESTIONS_IN_PASSED_ROUND:
            passed += 1
    if passed >= PASSED_ROUNDS_NEEDED:
        return "passed twice"
    if len(rounds) - 1 >= MAX_PAID_ROUNDS:
        return "three rounds done"
    return None


def _fmt_count_ids(ids: Sequence[int]) -> str:
    if not ids:
        return "0"
    return f"{len(ids)} ({', '.join(str(q) for q in ids)})"


def describe_rounds(
    question_ids: Collection[int],
    rounds: Sequence[RehearsalRound],
    *,
    unknown_time: Collection[int] = (),
    now: datetime,
    repeats_off: str | None = None,
) -> list[str]:
    """Format the plain-text `REHEARSAL` report block for the current and earlier rounds.

    `repeats_off` is the reason of `repeats_done`, added as the last line.
    """
    if not rounds:
        return []

    current = rounds[-1]
    qids = sorted(set(question_ids))
    unk_ids = sorted(set(unknown_time))

    earlier_parts: list[str] = []
    for index in range(len(rounds) - 2, -1, -1):
        earlier = rounds[index]
        if earlier.started_at is None:
            continue
        passed, tried_count = _closed_round(earlier, index)
        day_str = _to_utc(earlier.started_at).strftime("%Y-%m-%d")
        earlier_parts.append(f"{day_str} {'PASSED' if passed else 'NOT PASSED'} ({tried_count})")
    earlier_line = "  earlier rounds of this version: " + (
        ", ".join(earlier_parts) if earlier_parts else "none"
    )

    if current.started_at is None:
        lines = [
            f"REHEARSAL {current.key.variant}, version {current.key.source_hash}, no round running",
            f"  to go {len(qids)}, waiting for questions whose last forecast is less than 12 hours old",
            earlier_line,
        ]
        if unk_ids:
            lines.append(f"  skipped, time of our last forecast unknown: {_fmt_count_ids(unk_ids)}")
        if repeats_off:
            lines.append(f"  repeats are off: {repeats_off}")
        return lines

    sent_ids = [q for q in qids if q in current.sent]
    withheld_ids = [q for q in qids if q not in current.sent and q in current.history.withheld]
    given_up_ids = list(given_up(qids, current))
    done_set = set(sent_ids) | set(withheld_ids) | set(given_up_ids)
    to_go_ids = [q for q in qids if q not in done_set]
    with_price_ids = [q for q in qids if q in current.with_price]
    late_ids = _late_ids(qids, current, now=now)
    first_failed_ids = [q for q in qids if q in current.first_failed]
    nothing_read_ids = [q for q in qids if q in current.nothing_read]
    cut_short_ids = [q for q in qids if q in current.cut_short]

    started_str = _to_utc(current.started_at).strftime("%Y-%m-%d %H:%M")
    lines = [
        f"REHEARSAL {current.key.variant}, version {current.key.source_hash}, "
        f"round since {started_str} UTC",
        f"  sent {len(sent_ids)}, withheld {len(withheld_ids)}, "
        f"given up {_fmt_count_ids(given_up_ids)}, to go {len(to_go_ids)}; "
        f"with a price {len(with_price_ids)}",
        f"  late: {_fmt_count_ids(late_ids)}, limit {MAX_LATE}",
        f"  first try failed: {_fmt_count_ids(first_failed_ids)}, limit {MAX_FIRST_FAILED}",
        f"  nothing read: {_fmt_count_ids(nothing_read_ids)}, limit {MAX_NOTHING_READ}",
        f"  cut short: {_fmt_count_ids(cut_short_ids)}, no limit",
        f"  round: {verdict(qids, current, now=now)}",
        earlier_line,
    ]
    if unk_ids:
        lines.append(f"  skipped, time of our last forecast unknown: {_fmt_count_ids(unk_ids)}")
    if repeats_off:
        lines.append(f"  repeats are off: {repeats_off}")
    return lines
