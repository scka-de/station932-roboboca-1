"""Command-line interface for fetching resolutions, scoring forecasts, and profile reports.

Run with `uv run python -m evaluation fetch ...`, `score ...`, or
`profiles ...`. Reads logs via `ForecastLogStore`, fetches due resolutions
from Metaculus, prints score or operational reports, and appends an audit line
to `looks.jsonl` on each `score` run.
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

from evaluation.operations import pair_report, profile_report
from evaluation.records import ResolutionRecord, parse_utc_datetime
from evaluation.report import score_report
from evaluation.resolutions import fetch_resolutions, load_latest
from forecast_log.store import ForecastLogStore, ReadResult, append_jsonl, read_jsonl

DEFAULT_LOG_DIR = Path("benchmarks/forecast_log")
DEFAULT_LOOKS_PATH = Path("benchmarks/comparisons/looks.jsonl")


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


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments (`fetch`, `score`, or `profiles`), run the subcommand, and return an exit code.

    Returns 0 on success, 1 on missing token, I/O error, or per-post fetch
    errors, and 2 on invalid CLI flags or arguments.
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
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
