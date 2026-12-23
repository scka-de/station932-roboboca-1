"""Command-line entry point for the synthetic test bench (`python -m bench`).

Supports `check` (offline self-test), `run` (resumable benchmark runner), and
`report` (single-profile text report). Exit codes: 0 ok, 1 failure, 2 bad
arguments or invalid profile, 3 lock held.
"""

from __future__ import annotations

import argparse
import fcntl
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import dotenv

from bot_runtime.profiles import ProfileError, check_runnable, load_profiles
from run_bot import DEFAULT_LOCK_PATH, DEFAULT_LOG_DIR, DEFAULT_PROFILES_PATH, _configure_logging

DEFAULT_BENCH_ROOT = Path("benchmarks/bench")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bench",
        description="Synthetic test bench for the forecasting agent.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Run the offline bench self-test without models or network.")

    run_p = sub.add_parser("run", help="Run bench items for one agent profile.")
    run_p.add_argument("--profile", required=True, help="Agent profile name from bot_profiles.toml")
    run_p.add_argument(
        "--split",
        choices=("practice", "final"),
        default="practice",
        help="Bench split to run (default: practice).",
    )
    run_p.add_argument(
        "--limit",
        type=int,
        default=6,
        help="Maximum items to start in this run (default: 6).",
    )
    run_p.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help="Daily call limit before stopping (default depends on profile models).",
    )
    run_p.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of repeats per item (default: 1).",
    )

    rep_p = sub.add_parser("report", help="Print a text report for one profile.")
    rep_p.add_argument("--profile", required=True, help="Profile name to report.")
    rep_p.add_argument(
        "--split",
        choices=("practice", "final"),
        default="practice",
        help="Bench split to report (default: practice).",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    bench_root: Path = DEFAULT_BENCH_ROOT,
    real_log: Path = DEFAULT_LOG_DIR,
    lock_path: Path = DEFAULT_LOCK_PATH,
    profiles_path: Path = DEFAULT_PROFILES_PATH,
    load_dotenv_file: bool = True,
) -> int:
    """Parse CLI arguments, dispatch the bench subcommand, and return its exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if args.command == "check":
        from bench.check import run_check

        return 0 if run_check(print) else 1

    if args.command == "run":
        if args.limit < 1 or args.repeats < 1:
            print("Error: --limit and --repeats must be >= 1", file=sys.stderr)
            return 2
        if args.max_calls is not None and args.max_calls < 1:
            print("Error: --max-calls must be >= 1", file=sys.stderr)
            return 2

        if load_dotenv_file:
            dotenv.load_dotenv()

        try:
            book = load_profiles(profiles_path)
        except ProfileError as exc:
            for problem in exc.problems:
                print(f"Profile error: {problem}", file=sys.stderr)
            return 2

        reasons = [
            r
            for r in check_runnable(book, args.profile, os.environ)
            if not r.startswith("missing tool key")
        ]
        if reasons:
            for reason in reasons:
                print(f"Configuration error: {reason}", file=sys.stderr)
            return 2

        profile = book.profiles[args.profile]
        from bench.runner import bench_profile, run_items
        from bench.world import SEEDS, make_world
        from forecast_log.store import redact

        try:
            bench_profile(profile)
        except ValueError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2

        # Second barrier after all imports: keep METACULUS_TOKEN present and empty so
        # any later dotenv.load_dotenv() cannot restore a real token.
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

            if args.split == "final":
                print(
                    "WARNING: running the final split. Do not inspect it while tuning.",
                    file=sys.stderr,
                )

            worlds = [make_world(seed, args.split) for seed in SEEDS[args.split]]
            summary = run_items(
                worlds,
                book=book,
                profile=profile,
                root=Path(bench_root),
                real_log=Path(real_log),
                repeats=args.repeats,
                limit=args.limit,
                max_calls=args.max_calls,
                environ=os.environ,
                print_line=print,
            )
            return summary.exit_code

    if args.command == "report":
        from datetime import UTC, datetime

        from bench.items import ResultStore
        from bench.report import bench_report, newest_version
        from forecast_log.store import append_jsonl

        root_path = Path(bench_root)
        loaded = ResultStore(root_path).read()
        unreadable = len(loaded.corrupt_lines) + len(loaded.unsupported_lines)
        if unreadable > 0:
            print(
                f"Warning: {unreadable} unreadable line(s) in {root_path / 'results.jsonl'}.",
                file=sys.stderr,
            )

        if args.split == "final":
            ver, cur, _ = newest_version(loaded.records, profile=args.profile, split=args.split)
            append_jsonl(
                root_path / "looks.jsonl",
                {
                    "at": datetime.now(UTC).isoformat(),
                    "split": args.split,
                    "profile": args.profile,
                    "config_hash": ver[0] if ver else None,
                    "source_hash": ver[1] if ver else None,
                    "bench_hash": ver[2] if ver else None,
                    "items": len(cur),
                },
            )

        text, exit_code = bench_report(loaded.records, profile=args.profile, split=args.split)
        print(text)
        return exit_code

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
