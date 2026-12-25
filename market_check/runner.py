"""Run the forecasting agent on a round of economic-series questions with safety and stop guards.

Called by `market_check.__main__` (`python -m market_check run`). Validates
profiles (Google `gemini/` models with `fred` tool only), selects or creates
rounds, asks open questions one at a time via `build_agent_bot` with publishing
disabled, detects calculator usage and same-day data drift, persists results to
`results.jsonl`, and enforces failure, version-change, quota, and money-alarm
stops.
"""

from __future__ import annotations

import asyncio
import math
import os
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from agent.calc import steps_between
from agent.fred import FredClient, FredSeries
from bot_runtime.agent_bot import AgentBot, build_agent_bot
from bot_runtime.profiles import Profile, ProfileBook, run_metadata
from forecast_log.records import ForecastRecord, LlmCall, LogEvent
from forecast_log.store import ForecastLogStore
from market_check.questions import (
    SCHEMA_VERSION,
    SERIES,
    CheckError,
    CheckResult,
    Round,
    RoundItem,
    RoundStore,
    Version,
    Yardstick,
    check_hash,
    make_round,
    read_series,
    to_question,
    yardstick,
)
from run_bot import FRED_API_NOTICE

_MIN_DAYS_BEFORE_TARGET = 4
_MAX_ERROR_CHARS = 300


@dataclass(frozen=True)
class Choice:
    """Decision from `choose_round`: use an existing round, create a new one, or stop."""

    action: str
    round: Round | None
    number: int | None
    message: str


def refusal(profile: Profile) -> str | None:
    """Return why `profile` may not run in `market_check`, or None when allowed.

    Refuses non-agent profiles, profiles without the `fred` tool, profiles with
    `second_opinion` or `early_answer`, and profiles containing any model whose
    name does not start with `gemini/`.
    """
    reasons: list[str] = []
    if profile.engine != "agent" or profile.limits is None:
        reasons.append("profile is not an agent")
    if "fred" not in profile.tools:
        reasons.append("profile does not enable the 'fred' tool")
    if profile.second_opinion is not None:
        reasons.append("profile enables second_opinion, which is not allowed here")
    if profile.early_answer:
        reasons.append("profile enables early_answer, which is not allowed here")

    non_gemini = [
        link.model
        for link in (*profile.forecast, *profile.parser)
        if not link.model.startswith("gemini/")
    ]
    if non_gemini:
        reasons.append(
            "FRED data may only go to gemini/ models, not: " + ", ".join(dict.fromkeys(non_gemini))
        )
    return "; ".join(reasons) if reasons else None


def open_items(
    round_: Round,
    results: Sequence[CheckResult],
    *,
    version: Version,
) -> list[RoundItem]:
    """Return questions of `round_` still open for `version`, fewest earlier tries first."""
    same = [
        r
        for r in results
        if r.round_number == round_.number
        and r.profile == version.profile
        and r.config_hash == version.config_hash
        and r.source_hash == version.source_hash
        and r.check_hash == version.check_hash
    ]
    done = {r.series_id for r in same if r.status in ("ok", "expired")}
    tries = Counter(r.series_id for r in same)
    ranked = [
        (tries[item.series_id], idx, item)
        for idx, item in enumerate(round_.items)
        if item.series_id not in done
    ]
    ranked.sort(key=lambda entry: (entry[0], entry[1]))
    return [item for _, _, item in ranked]


def choose_round(
    rounds: Sequence[Round],
    results: Sequence[CheckResult],
    *,
    version: Version,
    today: date,
    new_round: bool,
) -> Choice:
    """Choose whether to use the newest round, create a new round, or do nothing."""
    max_num = max(
        [0, *(r.number for r in rounds), *(res.round_number for res in results)],
    )
    if new_round:
        next_num = max_num + 1
        return Choice(
            action="create",
            round=None,
            number=next_num,
            message=f"Creating round {next_num}.",
        )
    if not rounds:
        return Choice(
            action="create",
            round=None,
            number=1,
            message="Creating round 1.",
        )

    newest = max(rounds, key=lambda r: r.number)
    days_left = (date.fromisoformat(newest.target_date) - today).days
    if days_left < _MIN_DAYS_BEFORE_TARGET:
        return Choice(
            action="nothing",
            round=None,
            number=None,
            message=(
                f"Round {newest.number} targets {newest.target_date} "
                f"({days_left} day(s) away, minimum {_MIN_DAYS_BEFORE_TARGET}); "
                "pass --new-round to create a new round."
            ),
        )
    if not open_items(newest, results, version=version):
        return Choice(
            action="nothing",
            round=None,
            number=None,
            message=(
                f"Round {newest.number} has no open questions left for this version; "
                "pass --new-round to create a new round."
            ),
        )
    return Choice(
        action="use",
        round=newest,
        number=None,
        message=f"Using round {newest.number} (target {newest.target_date}).",
    )


def _last_try_steps(events: Sequence[LogEvent]) -> list[LogEvent]:
    """Extract `agent_step` events belonging to the last `agent_finished` try."""
    finished_indices = [i for i, ev in enumerate(events) if ev.event == "agent_finished"]
    if not finished_indices:
        return [ev for ev in events if ev.event == "agent_step"]

    last_idx = finished_indices[-1]
    last_run = events[last_idx].data.get("agent_run")
    if isinstance(last_run, str) and last_run:
        return [
            ev for ev in events if ev.event == "agent_step" and ev.data.get("agent_run") == last_run
        ]

    start_idx = finished_indices[-2] + 1 if len(finished_indices) >= 2 else 0
    return [ev for ev in events[start_idx : last_idx + 1] if ev.event == "agent_step"]


def _matches_series(args: Mapping[str, Any], series_id: str) -> bool:
    raw = args.get("series_id")
    return isinstance(raw, str) and raw.strip() == series_id


def _matches_steps(log: Mapping[str, Any], yard_steps: int) -> bool:
    raw = log.get("steps")
    if isinstance(raw, bool) or not isinstance(raw, int):
        return False
    return raw >= 1 and raw in (yard_steps, yard_steps - 1)


def _matches_threshold(args: Mapping[str, Any], limit: float) -> bool:
    raw = args.get("threshold")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return False
    val = float(raw)
    if not math.isfinite(val):
        return False
    tol = 1e-9 * max(1.0, abs(limit))
    return abs(val - limit) <= tol


def use_of_calculator(
    steps: Sequence[LogEvent],
    *,
    item: RoundItem,
    target: date,
    yard: Yardstick,
) -> str:
    """Classify calculator usage from the last try's `agent_step` events.

    Returns the first applicable level: `"asked"`, `"ranged"`, `"read"`, or
    `"none"`. Accepts either raw run events (including `agent_finished`) or an
    already-filtered sequence of `agent_step` events.
    """
    _ = target
    step_events = _last_try_steps(steps)

    has_asked = False
    has_ranged = False
    first_read_idx: int | None = None
    has_range_after_read = False

    for idx, ev in enumerate(step_events):
        data = ev.data
        tool = data.get("tool")
        status = data.get("status")
        args = data.get("args") if isinstance(data.get("args"), Mapping) else {}
        log = data.get("log") if isinstance(data.get("log"), Mapping) else {}

        if tool == "fred_series" and status == "ok" and _matches_series(args, item.series_id):
            if first_read_idx is None:
                first_read_idx = idx
            if _matches_steps(log, yard.steps):
                if _matches_threshold(args, item.limit):
                    has_asked = True
                else:
                    has_ranged = True
        elif tool == "range_from_values" and status == "ok" and first_read_idx is not None:
            has_range_after_read = True

    if has_asked:
        return "asked"
    if has_ranged or has_range_after_read:
        return "ranged"
    if first_read_idx is not None:
        return "read"
    return "none"


def _step_last_date_for_calc_use(
    steps: Sequence[LogEvent],
    *,
    item: RoundItem,
    yard: Yardstick,
    use: str,
) -> str | None:
    """Return `log['last_date']` from the last `asked` or `ranged` step, or None."""
    if use not in ("asked", "ranged"):
        return None
    step_events = _last_try_steps(steps)
    direct_last_date: str | None = None
    any_read_last_date: str | None = None

    for ev in step_events:
        data = ev.data
        if data.get("tool") != "fred_series" or data.get("status") != "ok":
            continue
        args = data.get("args") if isinstance(data.get("args"), Mapping) else {}
        log = data.get("log") if isinstance(data.get("log"), Mapping) else {}
        if not _matches_series(args, item.series_id):
            continue
        raw_ld = log.get("last_date")
        if not isinstance(raw_ld, str) or not raw_ld.strip():
            continue
        any_read_last_date = raw_ld.strip()
        if _matches_steps(log, yard.steps) and (
            (use == "asked" and _matches_threshold(args, item.limit)) or use == "ranged"
        ):
            direct_last_date = raw_ld.strip()

    return direct_last_date if direct_last_date is not None else any_read_last_date


def _has_fred_service_error(steps: Sequence[LogEvent]) -> bool:
    """Return True if the last try had a `fred_series` error not caused by invalid arguments."""
    for ev in _last_try_steps(steps):
        data = ev.data
        if data.get("tool") != "fred_series" or data.get("status") != "error":
            continue
        log = data.get("log") if isinstance(data.get("log"), Mapping) else {}
        err_text = str(log.get("error") or "").strip()
        if not err_text.lower().startswith("invalid"):
            return True
    return False


def _classify_bot_status(
    rec: ForecastRecord,
    *,
    net_calls: Sequence[LlmCall],
    last_finished: LogEvent | None,
) -> str:
    """Classify one agent run as `ok`, `agent_failed`, or `service_failed`."""
    rec_err = str(rec.error or "")
    fin_err = str(last_finished.data.get("error") or "") if last_finished else ""
    if "CallBudgetExceeded" in rec_err or "CallBudgetExceeded" in fin_err:
        return "service_failed"

    last_call = net_calls[-1] if net_calls else None
    kept_answer = bool(last_finished.data.get("kept_answer")) if last_finished else False

    if rec.status == "ok" and rec.payload is not None:
        if kept_answer and (last_call is None or last_call.outcome != "ok"):
            return "service_failed"
        return "ok"

    if (
        last_call is not None
        and last_call.outcome == "ok"
        and "TimeoutError" not in rec_err
        and "CancelledError" not in rec_err
        and "TimeoutError" not in fin_err
        and "CancelledError" not in fin_err
    ):
        return "agent_failed"

    return "service_failed"


def _format_error(rec: ForecastRecord | None, last_finished: LogEvent | None) -> str:
    fin_err = str(last_finished.data.get("error") or "").strip() if last_finished else ""
    rec_err = str(rec.error or "").strip() if rec is not None else ""
    raw = fin_err or rec_err or "failed"
    return " ".join(raw.split())[:_MAX_ERROR_CHARS]


def _to_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def create_round(
    number: int,
    *,
    fred: FredClient,
    now: datetime,
    series_ids: Sequence[str] = SERIES,
) -> Round:
    """Fetch all series from FRED and build round `number` without touching disk on error."""
    loaded: list[FredSeries] = [read_series(fred, sid) for sid in series_ids]
    return make_round(number, loaded, now=now)


def _format_progress_line(result: CheckResult) -> str:
    y_str = f"{result.yardstick * 100.0:.1f}%" if result.yardstick is not None else "-"
    a_str = f"{result.answer * 100.0:.1f}%" if result.answer is not None else "-"
    use_str = result.use or "-"
    run_str = result.run_id or "-"
    mins = result.seconds / 60.0
    return (
        f"{result.series_id} | y={y_str} | a={a_str} | use={use_str} | "
        f"{result.status} | calls={result.calls} | {mins:.1f}m | run={run_str}"
    )


def run_round(
    round_: Round,
    *,
    book: ProfileBook,
    profile: Profile,
    store: RoundStore,
    limit: int,
    fred: FredClient,
    environ: Mapping[str, str],
    print_line: Callable[[str], None],
    utc_now: Callable[[], datetime],
    bot: AgentBot | None = None,
) -> int:
    """Ask the open questions of `round_`; return the exit code. `bot` is injected only by tests."""
    os.environ["METACULUS_TOKEN"] = ""
    safe_env = dict(environ)
    safe_env["METACULUS_TOKEN"] = ""

    fc_store = ForecastLogStore(store.root / "forecast_log")
    active_bot = (
        bot
        if bot is not None
        else build_agent_bot(
            profile=profile,
            run_metadata=run_metadata(book, profile),
            publish=False,
            reforecast=True,
            max_questions=None,
            store=fc_store,
            run_label="market_check",
            environ=safe_env,
            utc_now=utc_now,
        )
    )

    cfg_hash, src_hash = active_bot.log_identity()
    try:
        c_hash = check_hash()
    except OSError:
        c_hash = "unknown"

    if (
        not cfg_hash
        or cfg_hash == "unknown"
        or not src_hash
        or src_hash == "unknown"
        or not c_hash
        or c_hash == "unknown"
    ):
        print_line("Stopped: missing or unknown version hash.")
        return 1

    version = Version(
        profile=profile.name,
        config_hash=cfg_hash,
        source_hash=src_hash,
        check_hash=c_hash,
    )

    existing_res = store.results()
    unreadable = len(existing_res.corrupt_lines) + len(existing_res.unsupported_lines)
    if unreadable > 0:
        print_line(f"Error: {unreadable} unreadable line(s) in {store.results_path}.")
        return 1

    queue = open_items(round_, existing_res.records, version=version)
    target_day = date.fromisoformat(round_.target_date)

    answered = 0
    failed = 0
    consecutive_service_failed = 0
    stop_reason = "no question left"
    exit_code = 0
    hard_stop = False
    daily_quota_stop = False
    notice_printed = False

    def _safe_append(res: CheckResult) -> bool:
        try:
            store.append_result(res)
        except OSError as exc:
            print_line(f"Stopped: could not write results ({type(exc).__name__}).")
            return False
        return True

    try:
        for started, item in enumerate(queue, start=1):
            if started > limit:
                stop_reason = f"limit reached ({limit})"
                break

            if not notice_printed:
                print_line(FRED_API_NOTICE)
                notice_printed = True

            t0 = time.monotonic()
            # 1. Read series and compute yardstick before invoking the agent.
            try:
                fs = read_series(fred, item.series_id)
            except CheckError as exc:
                elapsed = max(0.0, time.monotonic() - t0)
                res = CheckResult(
                    schema_version=SCHEMA_VERSION,
                    round_number=round_.number,
                    series_id=item.series_id,
                    target_date=round_.target_date,
                    limit=item.limit,
                    chance=item.chance,
                    profile=version.profile,
                    config_hash=version.config_hash,
                    source_hash=version.source_hash,
                    check_hash=version.check_hash,
                    run_id=None,
                    at=_to_utc(utc_now()).isoformat(),
                    status="service_failed",
                    error=str(exc)[:_MAX_ERROR_CHARS],
                    yardstick=None,
                    yardstick_steps=None,
                    yardstick_last_date=None,
                    answer=None,
                    use=None,
                    forced_by=None,
                    models=[],
                    calls=0,
                    seconds=round(elapsed, 3),
                )
                if not _safe_append(res):
                    stop_reason = "result write failed"
                    hard_stop = True
                    break
                print_line(_format_progress_line(res))
                failed += 1
                consecutive_service_failed += 1
                if consecutive_service_failed >= 2:
                    stop_reason = "two service failures in a row"
                    hard_stop = True
                    break
                continue

            # Distinguish expired (steps_between raises) from service_failed (series_range raises).
            try:
                steps_between(fs.dates[-1], target_day, fs.frequency)
            except ValueError as exc:
                elapsed = max(0.0, time.monotonic() - t0)
                res = CheckResult(
                    schema_version=SCHEMA_VERSION,
                    round_number=round_.number,
                    series_id=item.series_id,
                    target_date=round_.target_date,
                    limit=item.limit,
                    chance=item.chance,
                    profile=version.profile,
                    config_hash=version.config_hash,
                    source_hash=version.source_hash,
                    check_hash=version.check_hash,
                    run_id=None,
                    at=_to_utc(utc_now()).isoformat(),
                    status="expired",
                    error=str(exc)[:_MAX_ERROR_CHARS],
                    yardstick=None,
                    yardstick_steps=None,
                    yardstick_last_date=None,
                    answer=None,
                    use=None,
                    forced_by=None,
                    models=[],
                    calls=0,
                    seconds=round(elapsed, 3),
                )
                if not _safe_append(res):
                    stop_reason = "result write failed"
                    hard_stop = True
                    break
                print_line(_format_progress_line(res))
                continue

            try:
                yard = yardstick(fs, item.limit, target_day)
            except ValueError as exc:
                elapsed = max(0.0, time.monotonic() - t0)
                res = CheckResult(
                    schema_version=SCHEMA_VERSION,
                    round_number=round_.number,
                    series_id=item.series_id,
                    target_date=round_.target_date,
                    limit=item.limit,
                    chance=item.chance,
                    profile=version.profile,
                    config_hash=version.config_hash,
                    source_hash=version.source_hash,
                    check_hash=version.check_hash,
                    run_id=None,
                    at=_to_utc(utc_now()).isoformat(),
                    status="service_failed",
                    error=str(exc)[:_MAX_ERROR_CHARS],
                    yardstick=None,
                    yardstick_steps=None,
                    yardstick_last_date=None,
                    answer=None,
                    use=None,
                    forced_by=None,
                    models=[],
                    calls=0,
                    seconds=round(elapsed, 3),
                )
                if not _safe_append(res):
                    stop_reason = "result write failed"
                    hard_stop = True
                    break
                print_line(_format_progress_line(res))
                failed += 1
                consecutive_service_failed += 1
                if consecutive_service_failed >= 2:
                    stop_reason = "two service failures in a row"
                    hard_stop = True
                    break
                continue

            # 2. Run the agent on the BinaryQuestion.
            question = to_question(round_, item)
            log_failures_before = active_bot.log_failures
            os.environ["METACULUS_TOKEN"] = ""
            asyncio.run(active_bot.forecast_questions([question], return_exceptions=True))
            elapsed = max(0.0, time.monotonic() - t0)
            run_id = active_bot.last_run_id or ""

            cfg_after, src_after = active_bot.log_identity()
            try:
                c_after = check_hash()
            except OSError:
                c_after = "unknown"
            if (cfg_after, src_after, c_after) != (cfg_hash, src_hash, c_hash):
                stop_reason = "version changed during the run"
                hard_stop = True
                break

            if active_bot.log_failures > log_failures_before:
                stop_reason = f"log write failed ({active_bot.log_failures} failure(s))"
                hard_stop = True
                break

            fc_records = fc_store.read_forecasts().records
            rec = next(
                (
                    r
                    for r in reversed(fc_records)
                    if r.run_id == run_id and r.question_id == question.id_of_question
                ),
                None,
            )
            if rec is None:
                stop_reason = f"forecast log missing record for {item.series_id}"
                hard_stop = True
                break

            ev_records = [
                e
                for e in fc_store.read_events().records
                if e.run_id == run_id
                and (e.question_id is None or e.question_id == question.id_of_question)
            ]
            finished_events = [e for e in ev_records if e.event == "agent_finished"]
            last_finished = finished_events[-1] if finished_events else None

            net_calls = [
                c
                for c in (rec.llm_calls or [])
                if c.attempt > 0 and not c.outcome.startswith("skipped_")
            ]
            models = sorted({c.model for c in net_calls if c.outcome == "ok" and c.model})

            use = use_of_calculator(ev_records, item=item, target=target_day, yard=yard)
            status = _classify_bot_status(rec, net_calls=net_calls, last_finished=last_finished)

            if status == "ok" and use == "none" and _has_fred_service_error(ev_records):
                status = "service_failed"

            # Same-data verification: if the agent saw a different last_date, re-read once.
            if status == "ok" and use in ("asked", "ranged"):
                step_ld = _step_last_date_for_calc_use(ev_records, item=item, yard=yard, use=use)
                if step_ld is not None and step_ld != yard.last_date.isoformat():
                    try:
                        fs2 = read_series(fred, item.series_id)
                        yard2 = yardstick(fs2, item.limit, target_day)
                    except (CheckError, ValueError):
                        status = "stale"
                    else:
                        yard = yard2
                        use = use_of_calculator(ev_records, item=item, target=target_day, yard=yard)
                        step_ld2 = _step_last_date_for_calc_use(
                            ev_records, item=item, yard=yard, use=use
                        )
                        if step_ld2 is None or step_ld2 != yard.last_date.isoformat():
                            status = "stale"

            answer: float | None = None
            if status in ("ok", "stale") and isinstance(rec.payload, Mapping):
                p_yes = rec.payload.get("probability_yes")
                if isinstance(p_yes, (int, float)) and not isinstance(p_yes, bool):
                    answer = float(p_yes)

            error_text: str | None = None
            if status == "stale":
                error_text = "data changed between yardstick and agent tool call"
            elif status != "ok":
                error_text = _format_error(rec, last_finished)

            forced_by = (
                str(last_finished.data["forced_by"])
                if last_finished and last_finished.data.get("forced_by") is not None
                else None
            )

            res = CheckResult(
                schema_version=SCHEMA_VERSION,
                round_number=round_.number,
                series_id=item.series_id,
                target_date=round_.target_date,
                limit=item.limit,
                chance=item.chance,
                profile=version.profile,
                config_hash=version.config_hash,
                source_hash=version.source_hash,
                check_hash=version.check_hash,
                run_id=run_id,
                at=_to_utc(utc_now()).isoformat(),
                status=status,
                error=error_text,
                yardstick=yard.chance,
                yardstick_steps=yard.steps,
                yardstick_last_date=yard.last_date.isoformat(),
                answer=answer,
                use=use,
                forced_by=forced_by,
                models=models,
                calls=len(net_calls),
                seconds=round(elapsed, 3),
            )
            if not _safe_append(res):
                stop_reason = "result write failed"
                hard_stop = True
                break

            print_line(_format_progress_line(res))

            if status == "ok":
                answered += 1
                consecutive_service_failed = 0
            elif status == "service_failed":
                failed += 1
                consecutive_service_failed += 1
            else:
                failed += 1
                consecutive_service_failed = 0

            if active_bot.money_alarms:
                for alarm in active_bot.money_alarms:
                    model_name = alarm.get("model", "unknown")
                    usd = alarm.get("usd")
                    usd_str = f"${float(usd):.6f}" if isinstance(usd, (int, float)) else "n/a"
                    print_line(
                        f"MONEY ALARM: {model_name}: {usd_str}. "
                        "This model should be free. Stop and check."
                    )
                stop_reason = "money alarm"
                hard_stop = True
                break

            if status != "ok" and any(c.outcome == "daily_quota" for c in net_calls):
                stop_reason = "daily quota reached"
                daily_quota_stop = True
                break

            if consecutive_service_failed >= 2:
                stop_reason = "two service failures in a row"
                hard_stop = True
                break

        if hard_stop:
            exit_code = 1
        elif daily_quota_stop:
            exit_code = 0
        elif failed > 0:
            exit_code = 1
        else:
            exit_code = 0
        return exit_code
    except KeyboardInterrupt:
        stop_reason = "interrupted (Ctrl-C)"
        return 1
    finally:
        try:
            latest_res = store.results().records
            left = len(open_items(round_, latest_res, version=version))
        except OSError:
            left = -1
        left_str = str(left) if left >= 0 else "unknown"
        print_line(
            f"Summary ({stop_reason}): answered={answered}, failed={failed}, left={left_str}. "
            f"Continue: uv run python -m market_check run --profile {profile.name}"
        )
