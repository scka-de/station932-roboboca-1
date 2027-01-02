"""Ask the real bot the questions of one form, each on its own past day, and save every try.

The bot is the live one: same texts, tools and profile. Only its clock, pages,
search and FRED come from `past_exam.world`. It never publishes. Paid models
run inside the usual spending gate and a total for the whole form, counted over
all earlier starts.
"""

from __future__ import annotations

import asyncio
import functools
import os
import time
import uuid
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from datetime import time as day_time
from pathlib import Path
from typing import Any

from agent.tools import Toolbox, build_toolbox
from bench.runner import _classify_status
from bot_runtime.agent_bot import build_agent_bot
from bot_runtime.profiles import Profile, ProfileBook, paid_key_name, run_metadata
from bot_runtime.spending import KeyStatus, SpendingGate, read_key_status
from forecast_log import ForecastLogStore, ForecastRecord, LogEvent
from forecast_log.store import append_jsonl, read_jsonl, redact, redact_json
from past_exam.data import PublicData, load
from past_exam.guards import (
    TOLERANCE,
    Locked,
    Refused,
    lost_usd,
    models_of,
    open_gate,
    part_lock,
    paying_key,
    require_total,
    usable_from,
)
from past_exam.memory import read_results, weakest
from past_exam.pool import HARD_DATES, PastQuestion, load_pool
from past_exam.score import Reference, load_references, score
from past_exam.world import FrozenFred, FrozenWorld, world_hash

SCHEMA_VERSION = 1
_RESERVE_USD = 0.10  # one call reserves about half of it for the reply, and more for the prompt
_MAX_OWN_FAILURES = 2
_OWN_FAILURES_IN_A_ROW = 3
_SETUP_FAILURES_IN_A_ROW = 2
_MAX_ERROR_CHARS = 300
_BROKEN_OFF = "broken off by a hard stop"
_print_now = functools.partial(print, flush=True)
_CALCULATIONS = frozenset(
    {"range_from_last", "range_from_values", "count_range", "count_from_totals", "fred_series"}
)


@dataclass(frozen=True)
class RunSummary:
    """What one start did, why it ended, and its exit code (0 done, 1 stopped, 2 refused, 3 locked)."""

    answered: int
    failed: int
    setup_failed: int
    left: int
    usd: float
    reason: str
    exit_code: int


def read_answers(folder: Path) -> list[dict[str, Any]]:
    """Read all saved tries of all parts; raises `Refused` when a line cannot be read.

    Every try has a line before its first call and one at its end. A try without
    an end is returned as a set-up failure that cost all it was allowed to cost.
    """
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(folder).glob("answers-*.jsonl")):
        found = read_jsonl(path, dict)
        if found.corrupt_lines or found.unsupported_lines:
            lines = [*found.corrupt_lines, *found.unsupported_lines]
            raise Refused(f"{path.name}: unreadable line(s) {lines}; repair the file first")
        rows += found.records
    ended = {r.get("attempt") for r in rows if r["status"] != "started"}
    out = []
    for r in rows:
        if r["status"] != "started":
            out.append(r)
        elif r["attempt"] not in ended:
            broken_off = {"status": "setup_failed", "error": _BROKEN_OFF, "usd": r["max_loss"]}
            out.append(r | broken_off | {"open": True})
    return sorted(out, key=lambda r: str(r.get("at")))


class _ExamLog(ForecastLogStore):
    """The forecast log of the live bot, which here also removes the secrets of the given environment."""

    def __init__(self, root: Path, environ: Mapping[str, str]) -> None:
        """Write under `root` and remove the secrets in `environ`."""
        super().__init__(root)
        self._environ = environ

    def append_forecast(self, record: ForecastRecord) -> None:
        """Save one forecast record."""
        append_jsonl(self.forecasts_path, redact_json(record.to_json_dict(), self._environ))

    def append_event(self, event: LogEvent) -> None:
        """Save one event."""
        append_jsonl(self.events_path, redact_json(event.to_json_dict(), self._environ))

    def save_text(self, text: str) -> str:
        """Save one text and return its checksum."""
        return super().save_text(redact(text, self._environ))


def _noon(day: date) -> datetime:
    return datetime.combine(day, day_time(12), tzinfo=UTC)


class _Desk:
    """One past day: its bot and the world that the bot sees for the current question."""

    def __init__(
        self,
        asked: date,
        data: PublicData,
        *,
        profile: Profile,
        book: ProfileBook,
        store: ForecastLogStore,
        environ: Mapping[str, str],
        gate: SpendingGate | None,
        build_bot: Callable[..., Any],
    ) -> None:
        """Build the bot of this day with its clock at noon UTC."""
        self._asked = asked
        self._data = data
        self._profile = profile
        self.new_world()
        self.bot = build_bot(
            profile=profile,
            run_metadata=run_metadata(book, profile),
            publish=False,
            reforecast=True,
            max_questions=None,
            store=store,
            run_label="past_exam",
            environ=environ,
            make_toolbox=self._toolbox,
            utc_now=lambda: _noon(asked),
            sources_text=None,
            gate=gate,
        )
        self.identity = self.bot.log_identity()

    def new_world(self) -> None:
        """Start with empty notes, so that they belong to one question."""
        self.world = FrozenWorld(self._data, self._asked, hard=self._asked in HARD_DATES)
        self.fred = FrozenFred(self._data, self._asked)

    def _toolbox(self) -> Toolbox:
        """Give the bot its usual tools, all of them over the frozen world."""
        assert self._profile.limits is not None
        return build_toolbox(
            self._profile.tools,
            self._profile.limits,
            read_page=self.world.read,
            search=self.world.search,
            fred=self.fred,  # type: ignore[arg-type]  # same two methods as FredClient
            today=self._asked,
        )


def _last_calculation(steps: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Return tool, kind, value and day of the last range the agent computed."""
    for step in reversed(steps):
        log = step.get("log") or {}
        if step.get("status") != "ok" or step.get("tool") not in _CALCULATIONS:
            continue
        if step["tool"] == "fred_series" and log.get("steps") is None:
            continue
        return {
            "tool": step["tool"],
            "kind": log.get("kind"),
            "value": (step.get("args") or {}).get("value"),
            "value_date": log.get("value_date") or log.get("last_date"),
        }
    return None


def _ask_one(
    item: PastQuestion, desk: _Desk, store: ForecastLogStore, reference: Reference
) -> dict[str, Any]:
    """Ask one question and return the facts of this try; raises `LookupError` without a record."""
    question = item.question()
    desk.new_world()
    asyncio.run(desk.bot.forecast_questions([question], return_exceptions=True))
    run_id = desk.bot.last_run_id or ""
    record = next(
        (
            r
            for r in reversed(store.read_forecasts().records)
            if r.run_id == run_id and r.question_id == question.id_of_question
        ),
        None,
    )
    if record is None:
        raise LookupError(f"the forecast log has no record of {item.item_id}")
    events = [e for e in store.read_events().records if e.run_id == run_id]
    steps = [e.data for e in events if e.event == "agent_step"]
    finished = next((e for e in reversed(events) if e.event == "agent_finished"), None)
    release = next((e.data for e in reversed(events) if e.event == "release_decision"), {})
    done = finished.data if finished is not None else {}

    calls = list(record.llm_calls or [])
    sent = [c for c in calls if c.attempt > 0 and not c.outcome.startswith("skipped_")]
    found = _classify_status(record, net_calls=sent, last_finished=finished)
    status = {"ok": "ok", "agent_failed": "failed", "service_failed": "setup_failed"}[found]
    error = str(record.error or done.get("error") or "") or None
    last_was_refused = bool(calls) and calls[-1].outcome.startswith("skipped_")
    if last_was_refused and (status != "ok" or done.get("kept_answer")):
        status = "setup_failed"
    if desk.world.broken:
        status = "setup_failed"
        error = f"our copy of the world failed: {desk.world.broken[0]}"
    payload = dict(record.payload) if record.payload is not None else None
    if status == "ok":
        try:
            score(item, payload or {}, reference)
        except (KeyError, TypeError, ValueError) as exc:
            status, error = "failed", f"unusable answer: {exc}"
    tools = Counter(f"{s.get('tool')}:{s.get('status')}" for s in steps)
    return {
        "run_id": run_id,
        "status": status,
        "error": None if status == "ok" else (error or "failed")[:_MAX_ERROR_CHARS],
        "payload": payload,
        "steps": done.get("steps"),
        "forced_by": done.get("forced_by"),
        "release": release.get("action"),
        "kept_answer": bool(done.get("kept_answer")),
        "outcomes": sorted({c.outcome for c in calls}),
        "models": sorted({c.response_model or c.model for c in sent if c.outcome == "ok"}),
        "providers": sorted({c.provider for c in sent if c.provider}),
        "tools": dict(sorted(tools.items())),
        "last_calc": _last_calculation(steps),
        "missed": list(desk.world.missed),
        "broken": list(desk.world.broken),
    }


def _version(row: Mapping[str, Any]) -> tuple[Any, ...]:
    keys = ("sha", "reference", "config_hash", "source_hash", "world_hash")
    return tuple(row.get(k) for k in keys)


def _check_start(
    *, form: int, profile: Profile, part: tuple[int, int], limit: int | None, max_usd: float | None
) -> None:
    """Raise `Refused` for arguments that may not start a run."""
    i, n = part
    if not 1 <= i <= n:
        raise Refused("--part must be i/n with 1 <= i <= n")
    if limit is not None and limit < 1:
        raise Refused("--limit must be at least 1")
    if form < 1:
        raise Refused("--form must be at least 1")
    if paid_key_name(profile) is not None:
        require_total(max_usd)
        if part != (1, 1):
            raise Refused("a paid profile runs in one part only")


def run_form(
    *,
    folder: Path,
    form: int,
    profile: Profile,
    book: ProfileBook,
    environ: Mapping[str, str],
    part: tuple[int, int] = (1, 1),
    limit: int | None = None,
    max_usd: float | None = None,
    again: bool = False,
    print_line: Callable[[str], None] = _print_now,
    build_bot: Callable[..., Any] = build_agent_bot,
    read_key: Callable[[str], KeyStatus] = read_key_status,
) -> RunSummary:
    """Ask the open questions of one form and part, one at a time, and save every try.

    `max_usd` is the total for this form and profile over all starts. Stops when
    the set-up fails twice in a row, when the bot fails three times in a row, and
    at once for a money alarm, a used-up quota, changed code or a failed write.
    """
    folder = Path(folder)
    os.environ["METACULUS_TOKEN"] = ""
    try:
        first_day = usable_from(profile)
        _check_start(form=form, profile=profile, part=part, limit=limit, max_usd=max_usd)
        with part_lock(folder, part):
            return _run_locked(
                folder=folder,
                form=form,
                profile=profile,
                book=book,
                environ=environ,
                part=part,
                limit=limit,
                max_usd=max_usd,
                again=again,
                first_day=first_day,
                print_line=lambda text: print_line(redact(text, environ)),
                build_bot=build_bot,
                read_key=read_key,
            )
    except Refused as exc:
        return _refuse(str(exc), 2, print_line, environ)
    except Locked as exc:
        return _refuse(str(exc), 3, print_line, environ)


def _refuse(
    reason: str, code: int, print_line: Callable[[str], None], environ: Mapping[str, str]
) -> RunSummary:
    """Say why nothing was started and return that as the result."""
    text = redact(reason, environ)
    print_line(f"Not started: {text}")
    return RunSummary(0, 0, 0, 0, 0.0, text, code)


def _run_locked(
    *,
    folder: Path,
    form: int,
    profile: Profile,
    book: ProfileBook,
    environ: Mapping[str, str],
    part: tuple[int, int],
    limit: int | None,
    max_usd: float | None,
    again: bool,
    first_day: date,
    print_line: Callable[[str], None],
    build_bot: Callable[..., Any],
    read_key: Callable[[str], KeyStatus],
) -> RunSummary:
    """The loop of `run_form`, with the lock held."""
    data = load(folder / "data")
    pool = load_pool(folder / "pool.json")
    if pool.data_sha256 != data.sha256:
        raise Refused("pool.json was built from other data")
    if form not in pool.forms:
        raise Refused(f"there is no form {form}")
    references = load_references(
        folder / "references.json", [q for items in pool.forms.values() for q in items]
    )
    paid = paid_key_name(profile) is not None
    if paid:
        memory = weakest(read_results(folder, data.sha256), models_of(profile))
        if memory in ("leak", "no_answer", "not_run"):
            raise Refused(f"memory test of this profile: {memory}")
    early = sorted({q.asked_on for q in pool.forms[form] if q.asked_on < first_day})
    if early:
        names = ", ".join(d.isoformat() for d in early)
        print_line(f"Left out, before the model was published: {names}")
    usable = [q for q in pool.forms[form] if q.asked_on not in early]
    mine = _by_rounds(usable)[part[0] - 1 :: part[1]]

    label = f"{part[0]}of{part[1]}"
    answers_path = folder / f"answers-{label}.jsonl"
    key, key_status = paying_key(profile, environ, read_key) if paid else ("", None)
    rows = [r for r in read_answers(folder) if r["form"] == form and r["profile"] == profile.name]
    if key_status is not None:
        for row in (r for r in rows if r.get("open")):
            row["usd"] = round(lost_usd(row, key_status), 6)
            del row["open"]
            append_jsonl(answers_path, redact_json(row, environ))
            print_line(f"{row['item_id']}: broken off earlier, counted as ${row['usd']:.4f}")
    used = sum(float(r.get("usd") or 0.0) for r in rows)
    gate: SpendingGate | None = None
    if key_status is not None and max_usd is not None:
        if max_usd - used < _RESERVE_USD - TOLERANCE:
            raise Refused(f"the money of this form is used (${used:.4f} of ${max_usd:.2f})")
        gate = open_gate(book, key, key_status, max_usd - used)

    store = _ExamLog(folder / f"log-{label}", environ)
    world = world_hash()
    desks = {
        asked: _Desk(
            asked,
            data,
            profile=profile,
            book=book,
            store=store,
            environ=environ,
            gate=gate,
            build_bot=build_bot,
        )
        for asked in sorted({q.asked_on for q in mine})
    }
    for desk in desks.values():
        if not all(desk.identity) or "unknown" in desk.identity:
            raise Refused("the version of the code is unknown")
    want = {q.item_id: (q.sha, references.sha, *desks[q.asked_on].identity, world) for q in mine}

    done = {
        r["item_id"] for r in rows if r["status"] == "ok" and _version(r) == want.get(r["item_id"])
    }
    void = [
        r for r in rows if r["status"] == "ok" and r["item_id"] in want and r["item_id"] not in done
    ]
    if void and not again:
        cost = sum(float(r.get("usd") or 0.0) for r in void)
        raise Refused(
            f"{len(void)} saved answer(s) (${cost:.4f}) belong to another version of the bot or "
            "the exam; use --again to ask these questions again"
        )
    own_failures = Counter(
        r["item_id"]
        for r in rows
        if r["status"] == "failed" and _version(r) == want.get(r["item_id"])
    )
    queue = deque(
        q for q in mine if q.item_id not in done and own_failures[q.item_id] < _MAX_OWN_FAILURES
    )
    print_line(
        f"Form {form}, {profile.name}, part {part[0]}/{part[1]}: {len(queue)} questions open"
    )

    counts: Counter[str] = Counter()
    in_a_row: Counter[str] = Counter()
    spent, started, reason, code = 0.0, 0, "all questions asked", 0
    try:
        while queue:
            if limit is not None and started >= limit:
                reason = f"limit of {limit} reached"
                break
            if gate is not None and max_usd is not None:
                left = min(max_usd - used, gate.caps.per_run) - spent
                if left < _RESERVE_USD - TOLERANCE:
                    reason, code = f"money of this form used, ${max(0.0, left):.4f} left", 1
                    break
            item = queue[0]  # stays in the queue when the try breaks off
            desk = desks[item.asked_on]
            started += 1
            log_failures = desk.bot.log_failures
            before = gate.spent_usd if gate is not None else 0.0
            clock = time.monotonic()
            row = {
                "schema_version": SCHEMA_VERSION,
                "attempt": uuid.uuid4().hex,
                "item_id": item.item_id,
                "sha": item.sha,
                "reference": references.sha,
                "form": form,
                "profile": profile.name,
                "asked_models": models_of(profile),
                "config_hash": desk.identity[0],
                "source_hash": desk.identity[1],
                "world_hash": world,
            }
            may_cost = {"key_left": None, "max_loss": 0.0}
            if gate is not None and key_status is not None:
                may_cost = {
                    "key_left": key_status.remaining_usd - before,
                    "max_loss": min(gate.caps.per_question, gate.caps.per_run - before),
                }
            opened = {"status": "started", "at": datetime.now(UTC).isoformat()}
            append_jsonl(answers_path, redact_json(row | opened | may_cost, environ))
            row |= {"status": "setup_failed", "error": "interrupted or not logged"}
            try:
                facts = _ask_one(item, desk, store, references.by_id[item.item_id])
                row |= facts
            finally:  # money that was spent is always written down, also without an answer
                usd = (gate.spent_usd if gate is not None else 0.0) - before
                spent += usd
                row |= {
                    "at": datetime.now(UTC).isoformat(),
                    "usd": round(usd, 6),
                    "seconds": round(time.monotonic() - clock, 1),
                }
                append_jsonl(answers_path, redact_json(row, environ))
            for call in (*desk.world.calls, *desk.fred.calls):
                append_jsonl(
                    folder / f"world-{label}.jsonl",
                    redact_json({"run_id": facts["run_id"], **call}, environ),
                )
            queue.popleft()
            status = facts["status"]
            counts[status] += 1
            in_a_row = Counter({status: in_a_row[status] + 1})
            note = f" | {facts['error']}" if facts["error"] else ""
            print_line(f"{started}. {item.item_id} {status} {row['seconds']:.0f}s ${usd:.4f}{note}")
            if status == "failed":
                own_failures[item.item_id] += 1
            if status == "setup_failed" or (
                status == "failed" and own_failures[item.item_id] < _MAX_OWN_FAILURES
            ):
                queue.append(item)

            stop = _stop_reason(facts, in_a_row, desk, log_failures, world, list(desks.values()))
            if stop is not None:
                reason, code = stop, 1
                break
    except KeyboardInterrupt:
        reason, code = "interrupted", 1
    except (OSError, LookupError) as exc:
        reason, code = f"{type(exc).__name__}: {exc}", 1

    summary = RunSummary(
        answered=counts["ok"],
        failed=counts["failed"],
        setup_failed=counts["setup_failed"],
        left=len(queue),
        usd=round(spent, 6),
        reason=redact(reason, environ),
        exit_code=code,
    )
    print_line(
        f"END: {reason}. Answered {summary.answered}, failed {summary.failed}, set-up failures "
        f"{summary.setup_failed}, still open {summary.left}, ${spent:.4f} now, ${used + spent:.4f} "
        "for this form. The same command goes on where it stopped."
    )
    return summary


def _by_rounds(items: Sequence[PastQuestion]) -> list[PastQuestion]:
    """Order the questions so that every round has one of each date."""
    days: dict[date, list[PastQuestion]] = {}
    for q in items:
        days.setdefault(q.asked_on, []).append(q)
    longest = max((len(v) for v in days.values()), default=0)
    return [v[k] for k in range(longest) for _, v in sorted(days.items()) if k < len(v)]


def _stop_reason(
    facts: Mapping[str, Any],
    in_a_row: Mapping[str, int],
    desk: _Desk,
    log_failures: int,
    world: str,
    desks: Sequence[_Desk],
) -> str | None:
    """Return why the run must end after this question, or None."""
    if any(d.bot.money_alarms for d in desks):
        return "money alarm: a call was not priced as expected"
    if facts["broken"]:
        return "our copy of the world failed"
    if desk.bot.log_failures > log_failures:
        return "the forecast log could not be written"
    if desk.bot.log_identity() != desk.identity or world_hash() != world:
        return "the code changed during the run"
    if facts["status"] != "ok" and "daily_quota" in facts["outcomes"]:
        return "the daily quota is used"
    if in_a_row["setup_failed"] >= _SETUP_FAILURES_IN_A_ROW:
        return "the set-up failed twice in a row"
    if in_a_row["failed"] >= _OWN_FAILURES_IN_A_ROW:
        return "the bot failed three times in a row"
    return None
