"""Command-line entry point for the economic-series calculator check (`python -m market_check`).

Supports `run` (select or create a round and ask open questions through
`AgentBot` without publishing) and `report` (print the operational summary and
pre-registered reading rules for the newest version of a profile).
Exit codes: 0 ok, 1 stopped by a problem, 2 bad arguments or refused profile,
3 another run holds the lock.
"""

from __future__ import annotations

import argparse
import fcntl
import logging
import os
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import dotenv

from agent.fred import FredClient
from bot_runtime.profiles import ProfileError, check_runnable, load_profiles, run_metadata
from market_check.questions import CheckError, RoundStore, Version, check_hash
from market_check.runner import choose_round, create_round, refusal, run_round
from run_bot import (
    DEFAULT_LOCK_PATH,
    DEFAULT_PROFILES_PATH,
    FRED_API_NOTICE,
    _configure_logging,
)

if TYPE_CHECKING:
    from bot_runtime.agent_bot import AgentBot

DEFAULT_MARKET_CHECK_ROOT = Path("benchmarks/market_check")
_QUOTA_REMINDER = "Note: the unattended bot shares the Google Gemma quota."


def _default_utc_now() -> datetime:
    return datetime.now(UTC)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m market_check",
        description="Check whether the agent uses its FRED calculator on weekly economic series.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run open questions of a round for one agent profile.")
    run_p.add_argument("--profile", required=True, help="Agent profile name from bot_profiles.toml")
    run_p.add_argument(
        "--limit",
        type=int,
        default=12,
        help="Maximum questions to start in this run (default: 12).",
    )
    run_p.add_argument(
        "--new-round",
        action="store_true",
        help="Create a new round instead of continuing the newest one.",
    )

    rep_p = sub.add_parser("report", help="Print the report for the newest version of a profile.")
    rep_p.add_argument("--profile", required=True, help="Profile name to report.")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    root: Path = DEFAULT_MARKET_CHECK_ROOT,
    lock_path: Path = DEFAULT_LOCK_PATH,
    profiles_path: Path = DEFAULT_PROFILES_PATH,
    load_dotenv_file: bool = True,
    fred_factory: Callable[[str], FredClient] = FredClient,
    utc_now: Callable[[], datetime] = _default_utc_now,
    bot: AgentBot | None = None,
) -> int:
    """Parse CLI arguments, dispatch `run` or `report`, and return an exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if args.command == "report":
        from market_check.report import check_report

        store = RoundStore(Path(root))
        rounds_res = store.rounds()
        results_res = store.results()
        bad_rounds = len(rounds_res.corrupt_lines) + len(rounds_res.unsupported_lines)
        bad_results = len(results_res.corrupt_lines) + len(results_res.unsupported_lines)
        if bad_rounds or bad_results:
            print(
                f"Error: unreadable or unsupported lines found "
                f"(rounds.jsonl={bad_rounds}, results.jsonl={bad_results}).",
                file=sys.stderr,
            )
            return 1
        print(check_report(rounds_res.records, results_res.records, profile=args.profile))
        return 0

    if args.command != "run":
        return 2

    if args.limit < 1:
        print("Error: --limit must be >= 1", file=sys.stderr)
        return 2

    if load_dotenv_file:
        dotenv.load_dotenv()

    try:
        book = load_profiles(profiles_path)
    except ProfileError as exc:
        for problem in exc.problems:
            print(f"Profile error: {problem}", file=sys.stderr)
        return 2

    profile = book.profiles.get(args.profile)
    if profile is None:
        print(f"Configuration error: unknown profile {args.profile!r}", file=sys.stderr)
        return 2

    refuse_reason = refusal(profile)
    if refuse_reason is not None:
        print(f"Refused profile {profile.name!r}: {refuse_reason}", file=sys.stderr)
        return 2

    runnable_reasons = check_runnable(book, args.profile, os.environ)
    if runnable_reasons:
        for reason in runnable_reasons:
            print(f"Configuration error: {reason}", file=sys.stderr)
        return 2

    fred_key = os.environ.get("FRED_API_KEY", "").strip()
    if not fred_key:
        print("Configuration error: FRED_API_KEY is not set", file=sys.stderr)
        return 2

    # First barrier before late imports: keep METACULUS_TOKEN present and empty.
    os.environ["METACULUS_TOKEN"] = ""

    from bot_runtime.agent_bot import build_agent_bot
    from forecast_log.store import ForecastLogStore, redact

    # Second barrier after all imports so dotenv cannot re-inject a real token.
    os.environ["METACULUS_TOKEN"] = ""

    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Another run holds the lock at {lock_path}; exiting.", file=sys.stderr)
            return 3

        logging.getLogger("forecasting_tools.ai_models.model_tracker").setLevel(logging.ERROR)
        _configure_logging(redact, verbose=False)
        print(_QUOTA_REMINDER)

        try:
            store = RoundStore(Path(root))
            rounds_res = store.rounds()
            results_res = store.results()
            bad_rounds = len(rounds_res.corrupt_lines) + len(rounds_res.unsupported_lines)
            bad_results = len(results_res.corrupt_lines) + len(results_res.unsupported_lines)
            if bad_rounds or bad_results:
                print(
                    f"Error: unreadable or unsupported lines found "
                    f"(rounds.jsonl={bad_rounds}, results.jsonl={bad_results}).",
                    file=sys.stderr,
                )
                return 1

            safe_env = dict(os.environ)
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
                print("Stopped: missing or unknown version hash.", file=sys.stderr)
                return 1

            version = Version(
                profile=profile.name,
                config_hash=cfg_hash,
                source_hash=src_hash,
                check_hash=c_hash,
            )
            now_dt = utc_now()
            now_utc = (
                now_dt.replace(tzinfo=UTC) if now_dt.tzinfo is None else now_dt.astimezone(UTC)
            )

            choice = choose_round(
                rounds_res.records,
                results_res.records,
                version=version,
                today=now_utc.date(),
                new_round=args.new_round,
            )
            print(choice.message)
            if choice.action == "nothing":
                return 0

            fred = fred_factory(fred_key)
            if choice.action == "create":
                assert choice.number is not None
                print(FRED_API_NOTICE)
                round_to_run = create_round(choice.number, fred=fred, now=now_utc)
                store.append_round(round_to_run)
            else:
                assert choice.round is not None
                round_to_run = choice.round

            return run_round(
                round_to_run,
                book=book,
                profile=profile,
                store=store,
                limit=args.limit,
                fred=fred,
                environ=safe_env,
                print_line=print,
                utc_now=utc_now,
                bot=active_bot,
            )
        except CheckError as exc:
            print(f"Error: {redact(str(exc), os.environ)}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("Interrupted by user (Ctrl-C).", file=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001 - redact every unexpected failure to one line
            print(
                f"Error: {type(exc).__name__}: {redact(str(exc), os.environ)}",
                file=sys.stderr,
            )
            return 1
        finally:
            print(_QUOTA_REMINDER)


if __name__ == "__main__":
    raise SystemExit(main())
