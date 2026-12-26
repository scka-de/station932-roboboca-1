"""Command-line interface for fetching resolutions, scoring forecasts, profile reports, and coverage.

Run with `uv run python -m evaluation fetch ...`, `score ...`, `profiles ...`,
or `coverage ...`. Reads logs via `ForecastLogStore`, fetches due resolutions
or live tournament coverage from Metaculus, prints reports, and appends an
audit line to `looks.jsonl` on each `score` run.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import dotenv
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from evaluation.agent_runs import agent_report, load_runs
from evaluation.coverage import (
    CoverageError,
    check_coverage,
    fetch_states,
    format_coverage,
    read_known_questions,
)
from evaluation.operations import pair_report, profile_report
from evaluation.records import ResolutionRecord, parse_utc_datetime
from evaluation.report import score_report
from evaluation.resolutions import fetch_resolutions, load_latest
from forecast_log.releases import read_release_history
from forecast_log.store import ForecastLogStore, ReadResult, append_jsonl, read_jsonl, redact

DEFAULT_LOG_DIR = Path("benchmarks/forecast_log")
DEFAULT_LOOKS_PATH = Path("benchmarks/comparisons/looks.jsonl")
DEFAULT_DRY_RUNS_DIR = Path("benchmarks/dry_runs")


def _warn_read_issues(path: Path, result: ReadResult) -> None:
    if result.corrupt_lines:
        print(
            f"WARNING: {path} has corrupt lines at {result.corrupt_lines}; continuing",
            file=sys.stderr,
        )
    if result.unsupported_lines:
        print(
            f"WARNING: {path} has unsupported schema lines at {result.unsupported_lines}; continuing",
            file=sys.stderr,
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation",
        description="Fetch resolutions and score logged forecasts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch_p = subparsers.add_parser("fetch", help="Fetch due resolutions from Metaculus")
    fetch_p.add_argument("--max-posts", type=int, default=50)
    fetch_p.add_argument("--account", type=str, default="main")
    fetch_p.add_argument("--token-env", type=str, default="METACULUS_TOKEN")
    fetch_p.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)

    score_p = subparsers.add_parser("score", help="Score logged forecasts")
    score_p.add_argument("--variant", type=str, default=None)
    score_p.add_argument("--worst", type=int, default=10)
    score_p.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    score_p.add_argument("--looks-path", type=Path, default=DEFAULT_LOOKS_PATH)

    profiles_p = subparsers.add_parser("profiles", help="Show operational metrics per profile")
    profiles_p.add_argument("--variant", type=str, default=None)
    profiles_p.add_argument("--pair", nargs=2, metavar=("NAME_A", "NAME_B"), default=None)
    profiles_p.add_argument("--since", type=str, default=None)
    profiles_p.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)

    cov_p = subparsers.add_parser(
        "coverage", help="Check unanswered and missed tournament questions"
    )
    cov_p.add_argument("--since", type=str, required=True)
    cov_p.add_argument("--tournament", type=str, default="bot-testing-area")
    cov_p.add_argument("--known", type=Path, default=None)
    cov_p.add_argument("--log-dir", type=Path, default=None)

    agents_p = subparsers.add_parser("agents", help="Summarize paired agent dry runs")
    agents_p.add_argument("--dir", type=Path, default=DEFAULT_DRY_RUNS_DIR)

    return parser


def _run_fetch(args: argparse.Namespace) -> int:
    """Execute the `fetch` subcommand and return an exit code (0 ok, 1 error, 2 bad args)."""
    if args.max_posts < 0:
        print("Error: --max-posts must be >= 0", file=sys.stderr)
        return 2

    dotenv.load_dotenv()
    token = os.environ.get(args.token_env)
    if not token:
        print(
            f"Error: environment variable {args.token_env!r} is not set",
            file=sys.stderr,
        )
        return 1

    store = ForecastLogStore(args.log_dir)
    resolutions_path = store.root / "resolutions.jsonl"
    try:
        forecasts_res = store.read_forecasts()
    except OSError as exc:
        print(f"Error reading {store.forecasts_path}: {exc}", file=sys.stderr)
        return 1
    _warn_read_issues(store.forecasts_path, forecasts_res)

    client = MetaculusClient(token=token)
    try:
        summary = fetch_resolutions(
            client,
            forecasts_res.records,
            resolutions_path,
            account=args.account,
            now=datetime.now(UTC),
            max_posts=args.max_posts,
        )
    except OSError as exc:
        print(f"Error writing {resolutions_path}: {exc}", file=sys.stderr)
        return 1

    print(
        f"Fetched resolutions (account={args.account}): checked={summary.checked} "
        f"resolved={summary.resolved} hidden={summary.hidden} "
        f"unresolved={summary.unresolved} left_out_by_cap={summary.left_out_by_cap} "
        f"skipped_conditional={summary.skipped_conditional} errors={len(summary.errors)}"
    )
    for post_id, err in sorted(summary.errors.items()):
        print(f"ERROR post {post_id}: {err}", file=sys.stderr)

    return 1 if summary.errors else 0


def _run_score(args: argparse.Namespace) -> int:
    """Execute the `score` subcommand, record a look entry, and return an exit code."""
    if args.worst < 0:
        print("Error: --worst must be >= 0", file=sys.stderr)
        return 2

    store = ForecastLogStore(args.log_dir)
    resolutions_path = store.root / "resolutions.jsonl"
    try:
        forecasts_res = store.read_forecasts()
        resolutions_res = read_jsonl(resolutions_path, ResolutionRecord.from_json_dict)
    except OSError as exc:
        print(f"Error reading log files: {exc}", file=sys.stderr)
        return 1

    _warn_read_issues(store.forecasts_path, forecasts_res)
    _warn_read_issues(resolutions_path, resolutions_res)

    latest = load_latest(resolutions_res.records)
    report_text = score_report(
        forecasts_res.records,
        latest,
        variant=args.variant,
        worst=args.worst,
    )

    filtered_qids = {
        r.question_id
        for r in forecasts_res.records
        if args.variant is None or r.variant == args.variant
    }
    look_entry = {
        "at": datetime.now(UTC).isoformat(),
        "command": "score",
        "variant": args.variant,
        "spec_name": None,
        "spec_sha256": None,
        "n_questions": len(filtered_qids),
        "label": None,
    }
    try:
        append_jsonl(args.looks_path, look_entry)
    except OSError as exc:
        print(f"Error writing look log {args.looks_path}: {exc}", file=sys.stderr)
        return 1

    print(report_text)
    return 0


def _run_profiles(args: argparse.Namespace) -> int:
    """Execute the `profiles` subcommand and return an exit code (0 ok, 1 I/O, 2 bad args)."""
    if args.pair is not None and args.variant is not None:
        print("Error: --pair cannot be used with --variant", file=sys.stderr)
        return 2

    since_dt: datetime | None = None
    if args.since is not None:
        try:
            since_dt = parse_utc_datetime(args.since)
        except ValueError as exc:
            print(f"Error: invalid --since value {args.since!r}: {exc}", file=sys.stderr)
            return 2
        if since_dt is None:
            print("Error: --since cannot be empty", file=sys.stderr)
            return 2

    store = ForecastLogStore(args.log_dir)
    try:
        forecasts_res = store.read_forecasts()
        events_res = store.read_events()
    except OSError as exc:
        print(f"Error reading log files: {exc}", file=sys.stderr)
        return 1

    _warn_read_issues(store.forecasts_path, forecasts_res)
    _warn_read_issues(store.events_path, events_res)

    if args.pair is not None:
        try:
            text = pair_report(
                forecasts_res.records,
                events_res.records,
                args.pair[0],
                args.pair[1],
                since=since_dt,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
    else:
        text = profile_report(
            forecasts_res.records,
            events_res.records,
            variant=args.variant,
            since=since_dt,
        )

    print(text)
    return 0


def _run_coverage(args: argparse.Namespace) -> int:
    """Execute the `coverage` subcommand (0 ok, 1 attention, 2 could not check)."""
    try:
        since_dt = parse_utc_datetime(args.since)
        if since_dt is None:
            print("Error: --since cannot be empty", file=sys.stderr)
            return 2

        known_ids: set[int] = set()
        if args.known is not None:
            known_ids = read_known_questions(args.known)

        withheld_ids: set[int] = set()
        if args.log_dir is not None:
            store = ForecastLogStore(args.log_dir)
            events_res = store.read_events()
            _warn_read_issues(store.events_path, events_res)
            withheld_ids = set(read_release_history(events_res.records).withheld.keys())

        dotenv.load_dotenv()
        token = os.environ.get("METACULUS_TOKEN", "").strip()
        if not token:
            print("Error: environment variable 'METACULUS_TOKEN' is not set", file=sys.stderr)
            return 2

        states = fetch_states(args.tournament, token=token)
        report = check_coverage(
            states,
            now=datetime.now(UTC),
            since=since_dt,
            known=known_ids,
            withheld=withheld_ids,
        )
        print(format_coverage(report))
        return 0 if report.ok else 1
    except CoverageError as exc:
        print(redact(f"Coverage error: {exc}"), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - every coverage check error exits 2
        print(redact(f"Error: {type(exc).__name__}: {exc}"), file=sys.stderr)
        return 2


def _run_agents(args: argparse.Namespace) -> int:
    """Execute the `agents` subcommand over paired dry-run folders and return exit code 0."""
    runs = load_runs(args.dir)
    print(agent_report(runs))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments (`fetch`, `score`, `profiles`, `coverage`, or `agents`), run, and return an exit code.

    Returns 0 on success, 1 on missing token, I/O error, per-post fetch errors,
    or coverage needing attention, and 2 on invalid CLI flags or coverage check
    failures.
    """
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 2

    if args.command == "fetch":
        return _run_fetch(args)
    if args.command == "score":
        return _run_score(args)
    if args.command == "profiles":
        return _run_profiles(args)
    if args.command == "coverage":
        return _run_coverage(args)
    if args.command == "agents":
        return _run_agents(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
