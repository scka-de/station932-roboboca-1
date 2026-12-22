"""Command-line entry point for running `RoboBot` safely in testing modes.

Run directly with `uv run python run_bot.py --mode ...`. Enforces an explicit
mode (no default tournament run), validates free models and API keys before
starting, takes a non-blocking lock file to prevent overlapping runs, redacts
secrets from logs and output, and prints a per-question summary.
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

from bot_runtime.settings import (
    ALLOWED_TOURNAMENT_SLUG,
    DEFAULT_VARIANT,
    check_models,
    default_model_map,
)

DEFAULT_LOG_DIR = Path("benchmarks/forecast_log")
DEFAULT_LOCK_PATH = Path("benchmarks/run_bot.lock")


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
        choices=["test_questions", "question"],
        help="Execution mode (no default; only testing modes are supported).",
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
        help="Publish forecasts in test_questions mode (off by default).",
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
    if args.mode == "question":
        if args.publish:
            return "--publish cannot be used with --mode question"
        if not args.url:
            return "--url is required with --mode question"
    elif args.mode == "test_questions" and args.url is not None:
        return "--url cannot be used with --mode test_questions"
    return None


def _print_summary(
    *,
    store: Any,
    run_id: str | None,
    reports: Sequence[Any],
    redact_fn: Any,
) -> None:
    """Print redacted per-question status lines and an overall failure-rate summary."""
    from forecast_log import degraded_reasons

    records = [
        r for r in store.read_forecasts().records if run_id is not None and r.run_id == run_id
    ]
    events = [e for e in store.read_events().records if run_id is not None and e.run_id == run_id]
    started = next((e for e in events if e.event == "run_started"), None)
    skipped_ids = started.data.get("skipped_question_ids", []) if started else []
    deferred_ids = started.data.get("deferred_question_ids", []) if started else []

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

    print(
        redact_fn(
            f"Summary: attempted={attempted} failed={failed_count} "
            f"degraded={degraded_count} skipped={len(skipped_ids)} "
            f"deferred={len(deferred_ids)} attempt_failure_rate={rate_str}"
        )
    )
    print(f"Forecast log: {store.forecasts_path}")
    print(f"Run ID: {run_id}")


def main(
    argv: Sequence[str] | None = None,
    *,
    log_dir: Path = DEFAULT_LOG_DIR,
    lock_path: Path = DEFAULT_LOCK_PATH,
    model_map: Mapping[str, Sequence[str]] | None = None,
    load_dotenv_file: bool = True,
) -> int:
    """Parse CLI arguments, verify configuration, lock, run the bot, and return an exit code.

    Bridges the synchronous CLI into the bot's `async` forecasting methods via
    `asyncio.run(...)` and uses `fcntl.flock` to ensure only one process runs
    at a time.

    Exit codes:
        0: All attempted questions succeeded with zero logging failures.
        1: One or more questions failed, a logging failure occurred, or an
           unexpected runtime exception was caught.
        2: Invalid CLI flags, configuration/API-key problem, unsupported group
           URL, or question outside `ALLOWED_TOURNAMENT_SLUG`.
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

    models_to_check = model_map if model_map is not None else default_model_map()
    problems = check_models(models_to_check, os.environ)
    if not os.environ.get("METACULUS_TOKEN", "").strip():
        problems.append("missing provider key METACULUS_TOKEN")
    if problems:
        for problem in problems:
            print(f"Configuration error: {problem}", file=sys.stderr)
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

        from forecast_log.store import redact

        _configure_logging(redact)

        try:
            from bot_runtime.bot import build_bot
            from forecast_log import ForecastLogStore

            store = ForecastLogStore(log_dir)
            bot = build_bot(
                publish=bool(args.publish),
                reforecast=True if args.mode == "question" else bool(args.reforecast),
                max_questions=None if args.mode == "question" else int(args.limit),
                store=store,
                variant=DEFAULT_VARIANT,
                run_label=args.mode,
            )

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
            )

            has_failure = any(isinstance(r, BaseException) for r in reports)
            if has_failure or bot.log_failures > 0:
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
