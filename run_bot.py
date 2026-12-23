"""Command-line entry point for running `RoboBot` safely in testing modes.

Run directly with `uv run python run_bot.py --mode ...`. Enforces an explicit
mode (no default tournament run), loads and validates profiles from
`bot_profiles.toml`, checks API keys before starting, takes a non-blocking lock
file to prevent overlapping runs, redacts secrets from logs and output, and
prints a per-question summary.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import logging
import os
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import dotenv

from bot_runtime.profiles import (
    ProfileBook,
    ProfileError,
    check_runnable,
    load_profiles,
    run_metadata,
)
from bot_runtime.settings import ALLOWED_TOURNAMENT_SLUG

DEFAULT_LOG_DIR = Path("benchmarks/forecast_log")
DEFAULT_LOCK_PATH = Path("benchmarks/run_bot.lock")
DEFAULT_PROFILES_PATH = Path(__file__).resolve().parent / "bot_profiles.toml"
FRED_API_NOTICE = (
    "This product uses the FRED® API but is not endorsed or certified "
    "by the Federal Reserve Bank of St. Louis."
)


class _RedactingFormatter(logging.Formatter):
    """UTC log formatter that scrubs secrets from every rendered log line."""

    converter = time.gmtime

    def __init__(self, *args: Any, redact_fn: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._redact = redact_fn

    def format(self, record: logging.LogRecord) -> str:
        return self._redact(super().format(record))


def _configure_logging(redact_fn: Any) -> None:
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
    root.setLevel(logging.INFO)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_bot.py",
        description="Run the forecasting bot against the bot-testing-area.",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["test_questions", "question", "profiles"],
        help="Execution mode (no default; only testing modes and profile listing are supported).",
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
        help="Maximum number of unforecasted questions to attempt in test_questions mode (default: 1).",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Publish forecasts in test_questions mode (default profile only; off by default).",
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
            print(
                f"  engine: {profile.engine} | forecast: {forecast_chain} | "
                f"tools: {tools_str} | members: {profile.members}{rounds_note}"
            )
        else:
            parser_chain = " -> ".join(link.key or link.model for link in profile.parser)
            print(
                f"  engine: {profile.engine} | forecast: {forecast_chain} | "
                f"parser: {parser_chain} | members: {profile.members}{rounds_note}"
            )
        print(f"  status: {status}")


def _format_agent_finished_line(data: Mapping[str, Any]) -> str:
    """Format one `agent_finished` event payload as a compact summary line."""
    outcomes = data.get("outcomes")
    failed_tools = 0
    if isinstance(outcomes, Mapping):
        for tool_counts in outcomes.values():
            if isinstance(tool_counts, Mapping):
                for status, count in tool_counts.items():
                    if status != "ok" and isinstance(count, int):
                        failed_tools += count
    forced = data.get("forced_by") or "none"
    evidence_by = data.get("evidence_by")
    if evidence_by == "model":
        evidence = "yes"
    elif evidence_by == "auto":
        evidence = "auto"
    elif evidence_by == "none":
        evidence = "NO"
    else:
        evidence = "yes" if data.get("evidence") else "NO"

    line = (
        f"agent: steps={data.get('steps', 0)} searches={data.get('searches', 0)} "
        f"pages={data.get('pages', 0)} failed_tools={failed_tools} "
        f"bad_replies={data.get('bad_replies', 0)} forced_by={forced} "
        f"evidence={evidence} bad_answers={data.get('bad_answers', 0)} "
        f"unchecked={data.get('unchecked', 0)}"
    )
    reason = data.get("no_evidence_reason")
    if reason:
        line += f" reason={reason}"
    if data.get("kept_answer"):
        line += " kept_answer=yes"
    return line


def _print_summary(
    *,
    store: Any,
    run_id: str | None,
    reports: Sequence[Any],
    redact_fn: Any,
    profile_name: str,
) -> None:
    """Print redacted per-question status lines, forecast/reasoning blocks, and run totals."""
    from forecast_log import (
        degraded_reasons,
        describe_forecast,
        describe_reasoning,
        run_totals,
    )

    log = logging.getLogger("run_bot")
    records = [
        r for r in store.read_forecasts().records if run_id is not None and r.run_id == run_id
    ]
    events = [e for e in store.read_events().records if run_id is not None and e.run_id == run_id]
    started = next((e for e in events if e.event == "run_started"), None)
    skipped_ids = started.data.get("skipped_question_ids", []) if started else []
    deferred_ids = started.data.get("deferred_question_ids", []) if started else []
    money_alarms = sum(1 for e in events if e.event == "money_alarm")
    agent_finished_events = [e for e in events if e.event == "agent_finished"]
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

        print()
        try:
            forecast_lines = describe_forecast(rec)
        except Exception as exc:  # noqa: BLE001 - display failures must never break a run summary
            log.warning(
                "Could not render forecast for question %s (%s)",
                rec.question_id,
                type(exc).__name__,
            )
            forecast_lines = ["FORECAST: could not be shown"]
        for line in forecast_lines:
            print(redact_fn(line))

        try:
            reasoning_lines = describe_reasoning(rec, store.load_text)
        except Exception as exc:  # noqa: BLE001 - display failures must never break a run summary
            log.warning(
                "Could not render reasoning for question %s (%s)",
                rec.question_id,
                type(exc).__name__,
            )
            reasoning_lines = ["REASONING: not available"]
        for line in reasoning_lines:
            print(redact_fn(line))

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
                f"cost_usd={cost_str} money_alarms={money_alarms} "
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
                f"cost_usd=n/a money_alarms={money_alarms} totals=unavailable"
            )
        )
    if agent_finished_events:
        no_evidence = sum(1 for e in agent_finished_events if not e.data.get("evidence"))
        forced_count = sum(1 for e in agent_finished_events if e.data.get("forced_by"))
        auto_evidence = sum(1 for e in agent_finished_events if e.data.get("evidence_by") == "auto")
        kept_answers = sum(1 for e in agent_finished_events if e.data.get("kept_answer"))
        print(
            redact_fn(
                f"Agent summary: runs={len(agent_finished_events)} "
                f"no_evidence={no_evidence} forced={forced_count} "
                f"auto_evidence={auto_evidence} kept_answers={kept_answers}"
            )
        )
    print(f"Forecast log: {store.forecasts_path}")
    print(f"Run ID: {run_id}")


def main(
    argv: Sequence[str] | None = None,
    *,
    log_dir: Path = DEFAULT_LOG_DIR,
    lock_path: Path = DEFAULT_LOCK_PATH,
    profiles_path: Path = DEFAULT_PROFILES_PATH,
    load_dotenv_file: bool = True,
) -> int:
    """Parse CLI arguments, verify profiles and keys, lock, run the bot, and return an exit code.

    Bridges the synchronous CLI into the bot's `async` forecasting methods via
    `asyncio.run(...)` and uses `fcntl.flock` to ensure only one process runs
    at a time.

    Exit codes:
        0: All attempted questions succeeded with zero logging failures and no
           money alarms (or `--mode profiles` succeeded).
        1: One or more questions failed, a logging failure or money alarm
           occurred, or an unexpected runtime exception was caught.
        2: Invalid CLI flags, invalid profile file, unrunnable profile,
           non-default `--publish`, missing `METACULUS_TOKEN`, unsupported
           group URL, or question outside `ALLOWED_TOURNAMENT_SLUG`.
        3: Another process currently holds `lock_path`.
    """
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

    problems = check_runnable(book, profile_name, os.environ)
    if not os.environ.get("METACULUS_TOKEN", "").strip():
        problems.append("missing provider key METACULUS_TOKEN")
    if problems:
        for problem in problems:
            print(f"Configuration error: {problem}", file=sys.stderr)
        return 2

    profile = book.profiles[profile_name]
    meta = run_metadata(book, profile)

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

        from forecast_log.store import redact

        _configure_logging(redact)

        try:
            from bot_runtime.bot import build_bot
            from forecast_log import ForecastLogStore

            store = ForecastLogStore(log_dir)
            bot = build_bot(
                profile=profile,
                run_metadata=meta,
                publish=bool(args.publish),
                reforecast=True if args.mode == "question" else bool(args.reforecast),
                max_questions=None if args.mode == "question" else int(args.limit),
                store=store,
                run_label=args.mode,
            )

            if "fred" in profile.tools:
                print(FRED_API_NOTICE)

            if args.mode == "test_questions":
                reports = asyncio.run(
                    bot.forecast_on_tournament(ALLOWED_TOURNAMENT_SLUG, return_exceptions=True)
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
                reports = asyncio.run(bot.forecast_questions([question], return_exceptions=True))

            _print_summary(
                store=store,
                run_id=bot.last_run_id,
                reports=reports,
                redact_fn=redact,
                profile_name=profile_name,
            )

            has_failure = any(isinstance(r, BaseException) for r in reports)
            has_alarm = bool(getattr(bot, "money_alarms", ())) or any(
                e.event == "money_alarm"
                for e in store.read_events().records
                if bot.last_run_id is not None and e.run_id == bot.last_run_id
            )
            if has_failure or bot.log_failures > 0 or has_alarm:
                return 1
            return 0
        except Exception as exc:
            logging.getLogger("run_bot").exception("Run failed")
            print(redact(f"Run failed: {type(exc).__name__}: {exc}"), file=sys.stderr)
            return 1
        finally:
            with suppress(OSError):
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    raise SystemExit(main())
