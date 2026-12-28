"""Command-line entry point for running `RoboBot` and `AgentBot` safely in testing modes.

Run directly with `uv run python run_bot.py --mode ...`. Enforces an explicit
mode (no default tournament run), loads and validates profiles from
`bot_profiles.toml`, checks API keys before starting, takes a non-blocking lock
file to prevent overlapping runs, redacts secrets from logs and output, and
prints a readable per-question report (plus technical details on `--verbose` or
non-zero exit).
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import logging
import math
import os
import shutil
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import dotenv

from agent.fred import FRED_API_NOTICE
from bot_runtime.profiles import (
    ProfileBook,
    ProfileError,
    check_runnable,
    load_profiles,
    paid_key_name,
    run_metadata,
)
from bot_runtime.settings import ALLOWED_TOURNAMENT_SLUG, QUESTION_BUDGET_S
from bot_runtime.spending import (
    KeyStatus,
    SpendingCaps,
    SpendingError,
    SpendingGate,
    check_key,
    read_key_status,
)
from ops.target import DEFAULT_TARGET_PATH, Target, TargetError, load_target

DEFAULT_LOG_DIR = Path("benchmarks/forecast_log")
DEFAULT_LOCK_PATH = Path("benchmarks/run_bot.lock")
DEFAULT_PROFILES_PATH = Path(__file__).resolve().parent / "bot_profiles.toml"
_MIN_WIDTH = 60
_MAX_WIDTH = 100


class _RedactingFormatter(logging.Formatter):
    """UTC log formatter that scrubs secrets from every rendered log line."""

    converter = time.gmtime

    def __init__(self, *args: Any, redact_fn: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._redact = redact_fn

    def format(self, record: logging.LogRecord) -> str:
        return self._redact(super().format(record))


def _configure_logging(redact_fn: Any, *, verbose: bool = False) -> None:
    """Attach the redacting stderr handler at `INFO` (`verbose=True`) or `WARNING`."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        _RedactingFormatter(
            fmt="%(asctime)sZ %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
            redact_fn=redact_fn,
        )
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO if verbose else logging.WARNING)


def _terminal_width(width: int | None = None) -> int:
    """Return the active terminal column width clamped to `[60, 100]`."""
    cols = width if width is not None else shutil.get_terminal_size((80, 24)).columns
    return max(_MIN_WIDTH, min(_MAX_WIDTH, cols))


def _start_heartbeat(
    *,
    interval_s: float = 60.0,
    limit_min: int | None = None,
) -> tuple[threading.Event, threading.Thread]:
    """Start a daemon thread that writes a periodic sign-of-life line to stderr."""
    budget_min = limit_min if limit_min is not None else max(1, round(QUESTION_BUDGET_S / 60.0))
    stop_event = threading.Event()
    started = time.monotonic()

    def _loop() -> None:
        while not stop_event.wait(interval_s):
            elapsed_min = max(1, round((time.monotonic() - started) / 60.0))
            with suppress(Exception):
                print(
                    f"Still running: {elapsed_min} min (limit {budget_min} min per question)",
                    file=sys.stderr,
                    flush=True,
                )

    thread = threading.Thread(target=_loop, name="run-bot-heartbeat", daemon=True)
    thread.start()
    return stop_event, thread


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_bot.py",
        description="Run the forecasting bot against the bot-testing-area.",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["test_questions", "tournament", "question", "profiles"],
        help=(
            "Execution mode (no default): test_questions, tournament (from bot_target.toml), "
            "question, or profiles."
        ),
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Profile name from bot_profiles.toml (defaults to default_profile).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help=(
            "Maximum number of unforecasted questions to attempt in test_questions or "
            "tournament mode (default: 1)."
        ),
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help=(
            "Publish forecasts in test_questions (optional) or tournament (required) mode "
            "(default profile only; off by default)."
        ),
    )
    parser.add_argument(
        "--reforecast",
        action="store_true",
        help="Include previously forecasted questions in test_questions mode.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Metaculus question URL (required with --mode question).",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory for forecast log files (defaults to benchmarks/forecast_log).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show INFO logs and technical summary lines after the report.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> str | None:
    """Check CLI flag combinations and return an error message, or None if valid."""
    if args.limit < 1:
        return "--limit must be >= 1"
    if args.mode == "profiles":
        if args.publish:
            return "--publish cannot be used with --mode profiles"
        if args.url is not None:
            return "--url cannot be used with --mode profiles"
    elif args.mode == "question":
        if args.publish:
            return "--publish cannot be used with --mode question"
        if not args.url:
            return "--url is required with --mode question"
    elif args.mode == "test_questions" and args.url is not None:
        return "--url cannot be used with --mode test_questions"
    elif args.mode == "tournament":
        if not args.publish:
            return "--publish is required with --mode tournament"
        if args.url is not None:
            return "--url cannot be used with --mode tournament"
        if args.reforecast:
            return "--reforecast cannot be used with --mode tournament"
    return None


def _print_profiles(book: ProfileBook, environ: Mapping[str, str]) -> None:
    """Print every configured profile, its engine, chains or tools, and whether it can run now."""
    for name, profile in book.profiles.items():
        mark = " [default]" if name == book.default_profile else ""
        forecast_chain = " -> ".join(link.key or link.model for link in profile.forecast)
        rounds_note = (
            "" if any(link.retry_in_rounds for link in profile.forecast) else " | no outage rounds"
        )
        reasons = check_runnable(book, name, environ)
        status = "ready" if not reasons else "not runnable: " + "; ".join(reasons)
        print(f"{name}{mark}: {profile.description}")
        if profile.engine == "agent":
            tools_str = ", ".join(profile.tools)
            extras = ""
            if profile.method != "playbook":
                extras += f" | method: {profile.method}"
            if profile.second_opinion is not None:
                so_label = profile.second_opinion.key or profile.second_opinion.model
                extras += f" | second_opinion: {so_label}"
            if profile.early_answer:
                extras += " | early_answer: on"
            if profile.low_confidence != "publish":
                extras += f" | low_confidence: {profile.low_confidence}"
            print(
                f"  engine: {profile.engine} | forecast: {forecast_chain} | "
                f"tools: {tools_str} | members: {profile.members}{extras}{rounds_note}"
            )
        else:
            parser_chain = " -> ".join(link.key or link.model for link in profile.parser)
            print(
                f"  engine: {profile.engine} | forecast: {forecast_chain} | "
                f"parser: {parser_chain} | members: {profile.members}{rounds_note}"
            )
        print(f"  status: {status}")


def _format_alarm(alarm: Mapping[str, Any]) -> str:
    """Format one money alarm dict as `<model>: $0.002000`."""
    model = str(alarm.get("model") or "unknown")
    usd = alarm.get("usd")
    if isinstance(usd, (int, float)) and not isinstance(usd, bool) and math.isfinite(usd):
        return f"{model}: ${float(usd):.6f}"
    return model


def _format_agent_finished_line(data: Mapping[str, Any]) -> str:
    """Format one `agent_finished` event payload as a compact technical line."""
    from forecast_log.checks import evidence_status

    outcomes = data.get("outcomes")
    failed_tools = 0
    if isinstance(outcomes, Mapping):
        for tool_counts in outcomes.values():
            if isinstance(tool_counts, Mapping):
                for status, count in tool_counts.items():
                    if status != "ok" and isinstance(count, int):
                        failed_tools += count
    forced = data.get("forced_by") or "none"
    ev_by, reason = evidence_status(data)
    if data.get("early_from") == "earlier_try":
        evidence = "first_try"
        reason = None
    elif ev_by == "model":
        evidence = "yes"
    elif ev_by == "auto":
        evidence = "auto"
    else:
        evidence = "NO"

    line = (
        f"agent: steps={data.get('steps', 0)} searches={data.get('searches', 0)} "
        f"pages={data.get('pages', 0)} failed_tools={failed_tools} "
        f"bad_replies={data.get('bad_replies', 0)} forced_by={forced} "
        f"evidence={evidence} bad_answers={data.get('bad_answers', 0)} "
        f"unchecked={data.get('unchecked', 0)}"
    )
    if reason:
        line += f" reason={reason}"
    if data.get("kept_answer"):
        line += " kept_answer=yes"
    if data.get("early_answer"):
        line += " early_answer=yes"
    return line


def _print_technical_details(
    *,
    records: Sequence[Any],
    agent_finished_events: Sequence[Any],
    started: Any,
    reports: Sequence[Any],
    skipped_ids: Sequence[Any],
    deferred_ids: Sequence[Any],
    money_alarm_count: int,
    store: Any,
    run_id: str | None,
    redact_fn: Any,
    profile_name: str,
) -> None:
    """Print the unchanged technical summary lines below `TECHNICAL DETAILS`."""
    from forecast_log import degraded_reasons, run_totals

    log = logging.getLogger("run_bot")
    print()
    print("TECHNICAL DETAILS")

    printed_agent_events: set[int] = set()
    degraded_count = 0
    failed_count = 0

    for rec in records:
        reasons = degraded_reasons(rec)
        if reasons:
            degraded_count += 1
        if rec.status != "ok":
            failed_count += 1

        models_used = sorted({m.model for m in rec.members if m.status == "ok" and m.model})
        if not models_used and rec.llm_calls:
            models_used = sorted({c.model for c in rec.llm_calls if c.outcome == "ok"})
        models_str = ",".join(models_used) if models_used else "none"
        research_str = ",".join(r.status for r in rec.research) if rec.research else "none"
        degraded_str = ",".join(reasons) if reasons else "none"
        print(
            redact_fn(
                f"question={rec.question_id} status={rec.status} "
                f"members={rec.members_used}/{rec.members_configured} "
                f"models={models_str} research={research_str} "
                f"degraded={degraded_str} submit={rec.submit_status}"
            )
        )
        for idx, ev in enumerate(agent_finished_events):
            if ev.question_id == rec.question_id and idx not in printed_agent_events:
                printed_agent_events.add(idx)
                print(redact_fn(_format_agent_finished_line(ev.data)))

    for idx, ev in enumerate(agent_finished_events):
        if idx not in printed_agent_events:
            print(redact_fn(_format_agent_finished_line(ev.data)))

    attempted = (
        len(started.data.get("question_ids", []))
        if started is not None
        else max(len(records), len(reports))
    )
    missing_records = max(0, attempted - len(records))
    failed_count += missing_records

    if attempted > 0:
        rate_str = f"{failed_count}/{attempted} ({100.0 * failed_count / attempted:.1f}%)"
    else:
        rate_str = "n/a"

    totals: Any = None
    try:
        totals = run_totals(records)
    except Exception as exc:  # noqa: BLE001 - totals failures must never break a run summary
        log.warning("Could not compute run totals (%s)", type(exc).__name__)

    if totals is not None:
        cost_str = f"{totals.reported_usd:.6f}" if totals.reported_usd is not None else "n/a"
        list_str = f"{totals.list_price_usd:.6f}" if totals.list_price_usd is not None else "n/a"
        print(
            redact_fn(
                f"Summary: profile={profile_name} attempted={attempted} failed={failed_count} "
                f"degraded={degraded_count} skipped={len(skipped_ids)} "
                f"deferred={len(deferred_ids)} attempt_failure_rate={rate_str} "
                f"cost_usd={cost_str} money_alarms={money_alarm_count} "
                f"calls={totals.calls} calls_not_ok={totals.calls_not_ok} "
                f"assumed_free_calls={totals.assumed_free_calls} list_price_usd={list_str}"
            )
        )
        if totals.list_price_usd is not None:
            print(
                "list_price_usd is an estimate at public prices. No provider reported a charge; "
                "it is free only while billing is off on the key's project."
            )
    else:
        print(
            redact_fn(
                f"Summary: profile={profile_name} attempted={attempted} failed={failed_count} "
                f"degraded={degraded_count} skipped={len(skipped_ids)} "
                f"deferred={len(deferred_ids)} attempt_failure_rate={rate_str} "
                f"cost_usd=n/a money_alarms={money_alarm_count} totals=unavailable"
            )
        )
    if agent_finished_events:
        no_evidence = sum(
            1
            for e in agent_finished_events
            if not e.data.get("evidence") and e.data.get("early_from") != "earlier_try"
        )
        forced_count = sum(1 for e in agent_finished_events if e.data.get("forced_by"))
        auto_evidence = sum(1 for e in agent_finished_events if e.data.get("evidence_by") == "auto")
        early_answers = sum(1 for e in agent_finished_events if e.data.get("early_answer"))
        kept_answers = sum(
            1
            for e in agent_finished_events
            if e.data.get("kept_answer") and not e.data.get("early_answer")
        )
        print(
            redact_fn(
                f"Agent summary: runs={len(agent_finished_events)} "
                f"no_evidence={no_evidence} forced={forced_count} "
                f"auto_evidence={auto_evidence} kept_answers={kept_answers} "
                f"early_answers={early_answers}"
            )
        )
    print(f"Forecast log: {store.forecasts_path}")
    print(f"Run ID: {run_id}")


def _print_summary(
    *,
    store: Any,
    run_id: str | None,
    reports: Sequence[Any],
    redact_fn: Any,
    profile_name: str,
    verbose: bool = False,
    width: int | None = None,
    log_failures: int = 0,
    money_alarms: Sequence[Mapping[str, Any]] = (),
) -> None:
    """Print the readable run report (with per-block error guards) and optional technical details."""
    from forecast_log import (
        RunCounts,
        describe_checks,
        describe_forecast,
        describe_reasoning,
        describe_run,
        fit_lines,
    )

    log = logging.getLogger("run_bot")
    cols = _terminal_width(width)
    rule = "─" * cols

    fc_res = store.read_forecasts()
    ev_res = store.read_events()
    unreadable_lines = (
        len(fc_res.corrupt_lines)
        + len(fc_res.unsupported_lines)
        + len(ev_res.corrupt_lines)
        + len(ev_res.unsupported_lines)
    )

    records = [r for r in fc_res.records if run_id is not None and r.run_id == run_id]
    events = [e for e in ev_res.records if run_id is not None and e.run_id == run_id]
    started = next((e for e in events if e.event == "run_started"), None)
    question_ids = list(started.data.get("question_ids", [])) if started else []
    skipped_ids = list(started.data.get("skipped_question_ids", [])) if started else []
    deferred_ids = list(started.data.get("deferred_question_ids", [])) if started else []
    agent_finished_events = [e for e in events if e.event == "agent_finished"]
    confidence_events = [e for e in events if e.event == "forecast_confidence"]
    release_events = [e for e in events if e.event == "release_decision"]

    event_alarm_strs = [_format_alarm(e.data) for e in events if e.event == "money_alarm"]
    bot_alarm_strs = [_format_alarm(a) for a in money_alarms]
    chosen_alarms = tuple(
        bot_alarm_strs if len(bot_alarm_strs) >= len(event_alarm_strs) else event_alarm_strs
    )

    record_qids = {rec.question_id for rec in records}
    missing_ids = tuple(
        qid for qid in question_ids if isinstance(qid, int) and qid not in record_qids
    )
    attempted = len(question_ids) if started is not None else max(len(records), len(reports))
    failed_count = sum(1 for rec in records if rec.status != "ok") + max(
        0, attempted - len(records)
    )

    for rec in records:
        print(rule)
        try:
            forecast_lines = describe_forecast(rec)
        except Exception as exc:  # noqa: BLE001 - display failures must never break a run report
            log.warning(
                "Could not render forecast for question %s (%s)",
                rec.question_id,
                type(exc).__name__,
            )
            forecast_lines = ["FORECAST: could not be shown"]
        for line in fit_lines(forecast_lines, width=cols, redact=redact_fn):
            print(line)

        print()
        try:
            reasoning_lines = describe_reasoning(rec, store.load_text)
        except Exception as exc:  # noqa: BLE001 - display failures must never break a run report
            log.warning(
                "Could not render reasoning for question %s (%s)",
                rec.question_id,
                type(exc).__name__,
            )
            reasoning_lines = ["REASONING: not available"]
        for line in fit_lines(reasoning_lines, width=cols, redact=redact_fn):
            print(line)

        print()
        q_agent_events = [
            ev.data for ev in agent_finished_events if ev.question_id == rec.question_id
        ]
        conf_by_part: dict[Any, Mapping[str, Any]] = {}
        for ev in confidence_events:
            if ev.question_id == rec.question_id:
                raw_part = ev.data.get("forecast_question_id")
                part_key = (
                    raw_part
                    if isinstance(raw_part, (int, str)) and not isinstance(raw_part, bool)
                    else None
                )
                conf_by_part[part_key] = ev.data
        q_conf_events = list(conf_by_part.values())
        q_release_events = [ev.data for ev in release_events if ev.question_id == rec.question_id]
        try:
            checks_lines = describe_checks(rec, q_agent_events, q_conf_events, q_release_events)
        except Exception as exc:  # noqa: BLE001 - display failures must never break a run report
            log.warning(
                "Could not render checks for question %s (%s)",
                rec.question_id,
                type(exc).__name__,
            )
            checks_lines = ["CHECKS: not available"]
        for line in fit_lines(checks_lines, width=cols, redact=redact_fn):
            print(line)

    print(rule)
    counts = RunCounts(
        attempted=attempted,
        failed=failed_count,
        skipped=len(skipped_ids),
        deferred=len(deferred_ids),
        missing_ids=missing_ids,
        log_failures=log_failures,
        money_alarms=chosen_alarms,
        unreadable_lines=unreadable_lines,
    )
    try:
        run_lines = describe_run(run_id, counts, records, str(store.root), verbose_hint=not verbose)
    except Exception as exc:  # noqa: BLE001 - display failures must never break a run report
        log.warning("Could not render run footer (%s)", type(exc).__name__)
        run_lines = [f"Run {run_id}" if run_id else "Run without an ID"]
    for line in fit_lines(run_lines, width=cols, redact=redact_fn):
        print(line)

    if verbose:
        _print_technical_details(
            records=records,
            agent_finished_events=agent_finished_events,
            started=started,
            reports=reports,
            skipped_ids=skipped_ids,
            deferred_ids=deferred_ids,
            money_alarm_count=len(chosen_alarms),
            store=store,
            run_id=run_id,
            redact_fn=redact_fn,
            profile_name=profile_name,
        )


def _settle_and_log_comments(
    *,
    bot: Any,
    pending: Any,
    store: Any,
) -> None:
    """Settle any saved pending comments via `bot.metaculus_client` and log `comment_settled` events."""
    from bot_runtime.posting import settle_comments
    from forecast_log.records import SCHEMA_VERSION, LogEvent

    client = getattr(bot, "metaculus_client", None)
    if client is None:
        return
    settle_res = settle_comments(client, pending, now=lambda: datetime.now(UTC))
    run_id = getattr(bot, "last_run_id", None) or uuid.uuid4().hex
    for outcome, qids in (
        ("sent", settle_res.sent),
        ("already_there", settle_res.already_there),
        ("dropped", settle_res.dropped),
        ("refused", settle_res.refused),
    ):
        for qid in qids:
            with suppress(OSError):
                store.append_event(
                    LogEvent(
                        schema_version=SCHEMA_VERSION,
                        event="comment_settled",
                        run_id=run_id,
                        at=datetime.now(UTC).isoformat(),
                        question_id=qid,
                        data={"result": outcome},
                    )
                )


def _write_spending_event(store: Any, event: str, run_id: str, data: Mapping[str, Any]) -> None:
    """Append one spending event of the whole run; a failed write never stops the run."""
    from forecast_log.records import SCHEMA_VERSION, LogEvent

    with suppress(OSError):
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event=event,
                run_id=run_id,
                at=datetime.now(UTC).isoformat(),
                question_id=None,
                data=dict(data),
            )
        )


def _open_spending_gate(
    book: ProfileBook,
    api_key: str,
    *,
    store: Any,
    run_id: str,
    read_key: Callable[[str], KeyStatus],
) -> SpendingGate | None:
    """Read and check the key that pays, and return the run's gate, or None when it may not pay.

    A problem is printed and written as `spending_stopped`, because an exit
    before the bot starts would otherwise leave no trace in the log.
    """
    caps = SpendingCaps(
        per_question=book.max_usd_per_question,
        per_run=book.max_usd_per_run,
        per_day=book.max_usd_per_day,
        key_limit=book.max_key_limit_usd,
    )
    status: KeyStatus | None = None
    try:
        status = read_key(api_key)
        reasons = check_key(status, caps)
    except SpendingError as exc:
        reasons = [str(exc)]
    if status is None or reasons:
        text = "; ".join(reasons)
        print(f"Spending error: {text}", file=sys.stderr)
        _write_spending_event(
            store,
            "spending_stopped",
            run_id,
            {
                "stage": "start",
                "cap": "key_check",
                "needed_usd": None,
                "left_usd": None if status is None else max(0.0, status.remaining_usd),
                "text": text,
            },
        )
        return None
    _write_spending_event(
        store,
        "spending_started",
        run_id,
        {
            "key_limit_usd": status.limit_usd,
            "key_remaining_usd": status.remaining_usd,
            "used_today_usd": status.used_today_usd,
            "max_usd_per_question": caps.per_question,
            "max_usd_per_run": caps.per_run,
            "max_usd_per_day": caps.per_day,
            "max_key_limit_usd": caps.key_limit,
        },
    )
    return SpendingGate(api_key, status, caps)


def main(
    argv: Sequence[str] | None = None,
    *,
    log_dir: Path = DEFAULT_LOG_DIR,
    lock_path: Path = DEFAULT_LOCK_PATH,
    profiles_path: Path = DEFAULT_PROFILES_PATH,
    target_path: Path = DEFAULT_TARGET_PATH,
    load_dotenv_file: bool = True,
    heartbeat_interval_s: float = 60.0,
    read_key: Callable[[str], KeyStatus] | None = None,
) -> int:
    """Parse CLI arguments, verify profiles and keys, lock, run the bot, and return an exit code.

    Bridges the synchronous CLI into the bot's `async` forecasting methods via
    `asyncio.run(...)` and uses `fcntl.flock` to ensure only one process runs
    at a time. Computes the exit code before rendering the summary so display
    problems never mask run outcomes. A profile with a paid model first reads
    its key with `read_key` (default: `read_key_status`) and starts only as many
    questions as its caps can pay for in full.

    Exit codes:
        0: All attempted questions succeeded with zero logging failures and no
           money alarms (or `--mode profiles` succeeded).
        1: One or more questions failed, a logging failure or money alarm
           occurred, no question can start inside the money caps, or an
           unexpected runtime exception was caught.
        2: Invalid CLI flags, invalid profile file, unrunnable profile,
           non-default `--publish`, invalid target file, a season outside
           GitHub Actions, missing `METACULUS_TOKEN`, a paid profile that was
           not named on this computer or whose key may not pay, unsupported group URL,
           or question outside `ALLOWED_TOURNAMENT_SLUG`.
        3: Another process currently holds `lock_path`.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with suppress(Exception):
                reconfigure(errors="replace")

    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 2

    arg_err = _validate_args(args)
    if arg_err is not None:
        print(f"Error: {arg_err}", file=sys.stderr)
        return 2

    if load_dotenv_file:
        dotenv.load_dotenv()

    try:
        book = load_profiles(profiles_path)
    except ProfileError as exc:
        for problem in exc.problems:
            print(f"Profile error: {problem}", file=sys.stderr)
        return 2

    if args.mode == "profiles":
        _print_profiles(book, os.environ)
        return 0

    profile_name = args.profile if args.profile is not None else book.default_profile
    if args.publish and profile_name != book.default_profile:
        print("Error: only the default profile may publish", file=sys.stderr)
        return 2

    target: Target | None = None
    if args.mode == "tournament":
        try:
            target = load_target(target_path)
        except TargetError as exc:
            print(f"Target error: {exc}", file=sys.stderr)
            return 2
        if (
            target.tournaments != (ALLOWED_TOURNAMENT_SLUG,)
            and os.environ.get("GITHUB_ACTIONS") != "true"
        ):
            print(
                "Error: --mode tournament with non-testing tournaments may only run on "
                "GitHub Actions (GITHUB_ACTIONS=true)",
                file=sys.stderr,
            )
            return 2

    problems = check_runnable(book, profile_name, os.environ)
    if not os.environ.get("METACULUS_TOKEN", "").strip():
        problems.append("missing provider key METACULUS_TOKEN")
    if problems:
        for problem in problems:
            print(f"Configuration error: {problem}", file=sys.stderr)
        return 2

    profile = book.profiles[profile_name]
    meta = run_metadata(book, profile)
    key_name = paid_key_name(profile)
    if key_name is not None and args.profile is None and os.environ.get("GITHUB_ACTIONS") != "true":
        print(
            "Error: a paid profile must be named with --profile on this computer", file=sys.stderr
        )
        return 2

    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(
                f"Another run holds the lock at {lock_path}; exiting.",
                file=sys.stderr,
            )
            return 3

        if not args.verbose:
            logging.getLogger("forecasting_tools.ai_models.model_tracker").setLevel(logging.ERROR)

        from forecast_log.store import redact

        _configure_logging(redact, verbose=bool(args.verbose))

        bot: Any = None
        store: Any = None
        gate: SpendingGate | None = None
        spending_run_id = uuid.uuid4().hex
        try:
            from bot_runtime.bot import GuardedMetaculusClient, build_bot
            from bot_runtime.posting import PendingComments
            from forecast_log import ForecastLogStore
            from forecast_log.records import SCHEMA_VERSION, LogEvent

            effective_log_dir = args.log_dir if args.log_dir is not None else log_dir
            store = ForecastLogStore(effective_log_dir)
            pending = PendingComments(effective_log_dir)
            max_questions = None if args.mode == "question" else int(args.limit)
            if key_name is not None:
                gate = _open_spending_gate(
                    book,
                    os.environ[key_name].strip(),
                    store=store,
                    run_id=spending_run_id,
                    read_key=read_key if read_key is not None else read_key_status,
                )
                if gate is None:
                    return 2
                startable = gate.startable_questions()
                if startable < 1:
                    refusal = gate.start_refusal()
                    text = f"no question can start: {refusal.describe()}"
                    print(f"Spending stopped: {text}", file=sys.stderr)
                    _write_spending_event(
                        store,
                        "spending_stopped",
                        spending_run_id,
                        {
                            "stage": "start",
                            "cap": refusal.cap,
                            "needed_usd": refusal.needed_usd,
                            "left_usd": refusal.left_usd,
                            "text": text,
                        },
                    )
                    if args.publish:
                        _settle_and_log_comments(
                            bot=SimpleNamespace(metaculus_client=GuardedMetaculusClient()),
                            pending=pending,
                            store=store,
                        )
                    return 1
                if max_questions is not None:
                    max_questions = min(max_questions, startable)
            bot = build_bot(
                profile=profile,
                run_metadata=meta,
                publish=bool(args.publish),
                reforecast=True if args.mode == "question" else bool(args.reforecast),
                max_questions=max_questions,
                store=store,
                run_label=args.mode,
                gate=gate,
            )
            rehearsal_key: Any = None
            repeats_off: str | None = None
            capped_ids: frozenset[int] = frozenset()
            if args.publish:
                pub_tournaments = (
                    target.tournaments
                    if (args.mode == "tournament" and target is not None)
                    else (ALLOWED_TOURNAMENT_SLUG,)
                )
                pub_minibench = (
                    target.minibench_allowed
                    if (args.mode == "tournament" and target is not None)
                    else False
                )
                if hasattr(bot, "configure_publishing"):
                    bot.configure_publishing(
                        tournaments=pub_tournaments,
                        minibench_allowed=pub_minibench,
                        pending=pending,
                    )
                all_events: list[Any] | None = None
                attempts: Any = None
                release_history: Any = None
                use_cool_down = (args.mode != "tournament") or (
                    target is not None and target.tournaments == (ALLOWED_TOURNAMENT_SLUG,)
                )
                try:
                    from forecast_log.releases import read_release_history
                    from ops.queue import queue_rank, read_attempts, stopped_by_question_cap

                    now_utc = datetime.now(UTC)
                    all_events = store.read_events().records
                    attempts = read_attempts(all_events, now=now_utc)
                    if gate is not None:
                        capped_ids = stopped_by_question_cap(all_events, now=now_utc)
                    if profile.low_confidence == "withhold":
                        release_history = read_release_history(all_events)
                        if hasattr(bot, "set_release_history"):
                            bot.set_release_history(release_history)
                    bot.queue_rank = (
                        lambda qid, _a=attempts, _n=now_utc, _cd=use_cool_down, _h=release_history, _c=capped_ids: (
                            None
                            if qid in _c
                            else queue_rank(qid, _a, now=_n, cool_down=_cd, history=_h)
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - fall back to default queue order
                    logging.getLogger("run_bot").warning(
                        "Could not read attempt history for queue order (%s); using default order",
                        type(exc).__name__,
                    )

                if (
                    args.mode == "tournament"
                    and target is not None
                    and target.tournaments == (ALLOWED_TOURNAMENT_SLUG,)
                    and os.environ.get("GITHUB_ACTIONS") == "true"
                ):
                    try:
                        from forecast_log.releases import read_release_history
                        from ops.queue import queue_rank, read_attempts
                        from ops.rehearsal import (
                            VersionKey,
                            read_rounds,
                            repeat_rank,
                            repeats_done,
                        )

                        cfg_hash, src_hash = bot.log_identity()
                        if not cfg_hash or cfg_hash == "unknown" or src_hash is None:
                            logging.getLogger("run_bot").warning(
                                "Rehearsal is off for this run "
                                "(unusable log identity: config_hash=%s source_hash=%s)",
                                cfg_hash,
                                src_hash,
                            )
                        else:
                            r_now = datetime.now(UTC)
                            r_events = (
                                all_events
                                if all_events is not None
                                else store.read_events().records
                            )
                            r_key = VersionKey(profile.name, cfg_hash, src_hash)
                            r_rounds = read_rounds(r_events, r_key, now=r_now)
                            current_round = r_rounds[-1]
                            if gate is not None:
                                repeats_off = repeats_done(r_rounds)
                            r_attempts = (
                                attempts
                                if attempts is not None
                                else read_attempts(r_events, now=r_now)
                            )
                            r_round_hist = (
                                current_round.history
                                if profile.low_confidence == "withhold"
                                else None
                            )
                            r_limit_hist = (
                                release_history
                                if release_history is not None
                                else (
                                    read_release_history(r_events)
                                    if profile.low_confidence == "withhold"
                                    else None
                                )
                            )

                            def _rehearsal_queue_rank(
                                qid: int,
                                _a: Any = r_attempts,
                                _n: datetime = r_now,
                                _cd: bool = use_cool_down,
                                _h: Any = r_round_hist,
                                _c: frozenset[int] = capped_ids,
                            ) -> int | None:
                                if qid in _c:
                                    return None
                                return queue_rank(qid, _a, now=_n, cool_down=_cd, history=_h)

                            def _rehearsal_repeat_rank(
                                qid: int,
                                last_at: datetime | None,
                                _rd: Any = current_round,
                                _n: datetime = r_now,
                                _off: bool = repeats_off is not None,
                                _c: frozenset[int] = capped_ids,
                            ) -> int | None:
                                if _off or qid in _c:
                                    return None
                                return repeat_rank(qid, last_at, _rd, now=_n)

                            if profile.low_confidence == "withhold" and hasattr(
                                bot, "set_release_history"
                            ):
                                bot.set_release_history(
                                    current_round.history, limit_history=r_limit_hist
                                )
                            bot.queue_rank = _rehearsal_queue_rank
                            bot.repeat_rank = _rehearsal_repeat_rank
                            rehearsal_key = r_key
                    except Exception as exc:  # noqa: BLE001 - fall back to step 1 on rehearsal error
                        logging.getLogger("run_bot").warning(
                            "Rehearsal is off for this run (%s)", type(exc).__name__
                        )

            print(f"Forecasting with {profile_name}. This can take several minutes.")
            if "fred" in profile.tools:
                print(FRED_API_NOTICE)

            unreadable_tournaments: list[tuple[str, str]] = []
            stop_hb, hb_thread = _start_heartbeat(interval_s=heartbeat_interval_s)
            try:
                if args.mode == "test_questions":
                    reports = asyncio.run(
                        bot.forecast_on_tournament(ALLOWED_TOURNAMENT_SLUG, return_exceptions=True)
                    )
                elif args.mode == "tournament":
                    assert target is not None
                    seen_qids: set[int] = set()
                    combined_questions: list[Any] = []
                    for slug in target.tournaments:
                        try:
                            qs = bot.metaculus_client.get_all_open_questions_from_tournament(slug)
                        except Exception as exc:  # noqa: BLE001 - keep forecasting other tournaments
                            err_text = redact(f"{type(exc).__name__}: {exc}")
                            unreadable_tournaments.append((slug, err_text))
                            print(
                                f"Error fetching tournament {slug!r}: {err_text}",
                                file=sys.stderr,
                            )
                            continue
                        for q in qs:
                            qid = getattr(q, "id_of_question", None)
                            if qid is not None and qid in seen_qids:
                                continue
                            if qid is not None:
                                seen_qids.add(qid)
                            combined_questions.append(q)

                    run_meta = getattr(bot, "run_metadata", None)
                    if isinstance(run_meta, dict):
                        run_meta["tournaments"] = list(target.tournaments)
                        run_meta["minibench_allowed"] = target.minibench_allowed
                        run_meta["tournaments_unreadable"] = [s for s, _ in unreadable_tournaments]

                    if len(unreadable_tournaments) == len(target.tournaments):
                        fail_run_id = uuid.uuid4().hex
                        for slug, err_text in unreadable_tournaments:
                            with suppress(OSError):
                                store.append_event(
                                    LogEvent(
                                        schema_version=SCHEMA_VERSION,
                                        event="fetch_failed",
                                        run_id=fail_run_id,
                                        at=datetime.now(UTC).isoformat(),
                                        question_id=None,
                                        data={"tournament_id": slug, "error": err_text},
                                    )
                                )
                        _settle_and_log_comments(bot=bot, pending=pending, store=store)
                        return 1

                    reports = asyncio.run(
                        bot.forecast_questions(combined_questions, return_exceptions=True)
                    )
                    ev_run_id = bot.last_run_id or uuid.uuid4().hex
                    for slug, err_text in unreadable_tournaments:
                        with suppress(OSError):
                            store.append_event(
                                LogEvent(
                                    schema_version=SCHEMA_VERSION,
                                    event="fetch_failed",
                                    run_id=ev_run_id,
                                    at=datetime.now(UTC).isoformat(),
                                    question_id=None,
                                    data={"tournament_id": slug, "error": err_text},
                                )
                            )
                else:
                    question = bot.metaculus_client.get_question_by_url(args.url)
                    if isinstance(question, list):
                        print(
                            "Error: group question URLs are not supported in --mode question",
                            file=sys.stderr,
                        )
                        return 2
                    slugs = question.tournament_slugs or []
                    if ALLOWED_TOURNAMENT_SLUG not in slugs:
                        print(
                            redact(
                                f"Refusing to forecast question {question.id_of_question}: "
                                f"not in {ALLOWED_TOURNAMENT_SLUG!r} (slugs={slugs!r})"
                            ),
                            file=sys.stderr,
                        )
                        return 2
                    reports = asyncio.run(
                        bot.forecast_questions([question], return_exceptions=True)
                    )
            finally:
                stop_hb.set()
                hb_thread.join(timeout=1.0)

            if args.publish:
                _settle_and_log_comments(bot=bot, pending=pending, store=store)

            has_failure = any(isinstance(r, BaseException) for r in reports)
            has_unreadable_tournament = bool(unreadable_tournaments)
            bot_alarms = tuple(getattr(bot, "money_alarms", ()))
            event_alarms: list[Mapping[str, Any]] = []
            with suppress(Exception):
                event_alarms = [
                    e.data
                    for e in store.read_events().records
                    if bot.last_run_id is not None
                    and e.run_id == bot.last_run_id
                    and e.event == "money_alarm"
                ]
            has_alarm = bool(bot_alarms) or bool(event_alarms)
            exit_code = (
                1
                if (has_failure or has_unreadable_tournament or bot.log_failures > 0 or has_alarm)
                else 0
            )

            try:
                _print_summary(
                    store=store,
                    run_id=bot.last_run_id,
                    reports=reports,
                    redact_fn=redact,
                    profile_name=profile_name,
                    verbose=bool(args.verbose) or exit_code != 0,
                    log_failures=bot.log_failures,
                    money_alarms=bot_alarms,
                )
            except Exception as exc:  # noqa: BLE001 - display errors must never alter exit_code
                logging.getLogger("run_bot").warning(
                    "Could not print run summary (%s)", type(exc).__name__
                )
                print(f"Run ID: {bot.last_run_id}")
                fallback_alarms = (
                    bot_alarms if len(bot_alarms) >= len(event_alarms) else event_alarms
                )
                for alarm in fallback_alarms:
                    print(
                        redact(
                            f"MONEY ALARM: {_format_alarm(alarm)}. Unexpected cost. Stop and check."
                        )
                    )

            if rehearsal_key is not None:
                try:
                    from ops.rehearsal import describe_rounds, given_up, read_rounds

                    post_now = datetime.now(UTC)
                    post_events = store.read_events().records
                    post_rounds = read_rounds(post_events, rehearsal_key, now=post_now)
                    post_current = post_rounds[-1]
                    answered_ids = tuple(getattr(bot, "answered_question_ids", ()))
                    unknown_ids = tuple(getattr(bot, "unknown_time_ids", ()))

                    this_run_id = getattr(bot, "last_run_id", None)
                    this_run_qids: set[int] = set()
                    if this_run_id is not None:
                        for ev in post_events:
                            if ev.event == "run_started" and ev.run_id == this_run_id:
                                for raw_qid in ev.data.get("question_ids") or ():
                                    if isinstance(raw_qid, int) and not isinstance(raw_qid, bool):
                                        this_run_qids.add(raw_qid)
                    newly_given_up = [
                        qid for qid in given_up(answered_ids, post_current) if qid in this_run_qids
                    ]
                    if newly_given_up:
                        store.append_event(
                            LogEvent(
                                schema_version=SCHEMA_VERSION,
                                event="rehearsal_given_up",
                                run_id=this_run_id or uuid.uuid4().hex,
                                at=post_now.isoformat(),
                                question_id=None,
                                data={"question_ids": newly_given_up},
                            )
                        )

                    report_lines = describe_rounds(
                        answered_ids,
                        post_rounds,
                        unknown_time=unknown_ids,
                        now=post_now,
                        repeats_off=repeats_off,
                    )
                    if report_lines:
                        print()
                        for line in report_lines:
                            print(redact(line))
                except Exception as exc:  # noqa: BLE001 - rehearsal reporting never changes exit_code
                    logging.getLogger("run_bot").warning(
                        "Could not finish rehearsal report (%s)", type(exc).__name__
                    )

            return exit_code
        except Exception as exc:
            logging.getLogger("run_bot").exception("Run failed")
            print(redact(f"Run failed: {type(exc).__name__}: {exc}"), file=sys.stderr)
            run_id = getattr(bot, "last_run_id", None)
            if run_id is not None:
                print(f"Run ID: {run_id}", file=sys.stderr)
            return 1
        finally:
            if gate is not None:
                _write_spending_event(
                    store,
                    "spending_finished",
                    getattr(bot, "last_run_id", None) or spending_run_id,
                    {"reported_usd": gate.reported_usd, "reserved_usd": gate.reserved_usd},
                )
                print(gate.describe())
            with suppress(OSError):
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    raise SystemExit(main())
