"""Run paired agent dry runs one question at a time, with budget, time, and safety stops.

Run with `uv run python -m ops.dry_runs`. Reads questions and profile pairs from
`ops/dry_runs.toml`, launches `run_bot.py --mode question` into a per-run
folder without ever publishing, redacts console output, and prints resume
instructions on every exit.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import tomllib
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import dotenv

from evaluation.agent_runs import (
    RunKey,
    StudyRun,
    complete_pairs,
    error_preview,
    load_run_folder,
    load_runs,
    real_calls,
)
from evaluation.records import parse_utc_datetime
from forecast_log.store import redact
from ops.unattended import run_bot_process

DEFAULT_STUDY_PATH = Path(__file__).resolve().with_name("dry_runs.toml")
DEFAULT_DRY_RUNS_DIR = Path("benchmarks/dry_runs")
_PAIR_NAME_RE = re.compile(r"^[a-z0-9_]+$")
_PER_RUN_LIMIT_S = 1500
_TIME_RESERVE_MIN = 50.0
_OPENROUTER_PAIR_RESERVE = 8
_REMINDER_LINE = "If you paused the unattended bot, turn it on again: BOT_ENABLED=true"


@dataclass(frozen=True)
class PairSpec:
    """One paired comparison defined in `ops/dry_runs.toml`."""

    name: str
    without_profile: str
    with_profile: str
    openrouter: bool


@dataclass(frozen=True)
class Study:
    """Validated study configuration loaded from `ops/dry_runs.toml`."""

    posts: tuple[int, ...]
    pairs: tuple[PairSpec, ...]

    def pair_by_name(self, name: str) -> PairSpec:
        """Return the `PairSpec` matching `name`, or raise `KeyError`."""
        for spec in self.pairs:
            if spec.name == name:
                return spec
        raise KeyError(f"Unknown pair: {name!r}")


@dataclass(frozen=True)
class PlannedPair:
    """One scheduled paired attempt: pass, pair, post, try number, and ordered arms."""

    pass_no: int
    pair: str
    post_id: int
    pair_try: int
    arms: tuple[tuple[str, str], tuple[str, str]]


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def load_study(path: Path = DEFAULT_STUDY_PATH) -> Study:
    """Load and validate `posts` and `[pairs.*]` from a TOML study file.

    Raises `ValueError` when required keys are missing, malformed, or duplicated.
    """
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    raw_posts = raw.get("posts")
    if not isinstance(raw_posts, list) or not raw_posts:
        raise ValueError("Study TOML requires a non-empty list of integer 'posts'")
    posts: list[int] = []
    seen_posts: set[int] = set()
    for item in raw_posts:
        if not isinstance(item, int) or isinstance(item, bool) or item < 1:
            raise ValueError(f"Invalid post id in study TOML: {item!r}")
        if item in seen_posts:
            raise ValueError(f"Duplicate post id in study TOML: {item}")
        seen_posts.add(item)
        posts.append(item)

    raw_pairs = raw.get("pairs")
    if not isinstance(raw_pairs, dict) or not raw_pairs:
        raise ValueError("Study TOML requires at least one [pairs.<name>] table")

    pairs: list[PairSpec] = []
    for name, table in raw_pairs.items():
        if not isinstance(name, str) or not _PAIR_NAME_RE.fullmatch(name):
            raise ValueError(f"Invalid pair name in study TOML: {name!r}")
        if not isinstance(table, dict):
            raise ValueError(f"Pair {name!r} must be a TOML table")
        wo = table.get("without")
        wi = table.get("with")
        is_or = table.get("openrouter")
        if not isinstance(wo, str) or not wo.strip():
            raise ValueError(f"Pair {name!r} requires a non-empty 'without' profile")
        if not isinstance(wi, str) or not wi.strip():
            raise ValueError(f"Pair {name!r} requires a non-empty 'with' profile")
        if not isinstance(is_or, bool):
            raise ValueError(f"Pair {name!r} requires boolean 'openrouter'")
        pairs.append(
            PairSpec(
                name=name,
                without_profile=wo.strip(),
                with_profile=wi.strip(),
                openrouter=is_or,
            )
        )

    return Study(posts=tuple(posts), pairs=tuple(pairs))


def next_pairs(
    study: Study,
    runs: Sequence[StudyRun],
    *,
    passes: int,
    pair: str | None,
) -> list[PlannedPair]:
    """Compute the remaining ordered `PlannedPair` items for `passes` passes of `study`.

    Excludes questions with any `refused` run and pairs already satisfied by
    `complete_pairs(runs)`. Reverses both pairs and questions on even passes,
    alternates arm order by `(question_index + pass_no) % 2`, and assigns the
    next unused `pair_try` so partial tries are never completed piecemeal.
    """
    if passes < 1:
        raise ValueError(f"passes must be >= 1, got {passes}")
    if pair is not None and all(p.name != pair for p in study.pairs):
        raise ValueError(f"Unknown pair: {pair!r}")

    refused_posts = {r.key.post_id for r in runs if r.outcome == "refused"}
    done_slots = {(wo.key.pass_no, wo.key.pair, wo.key.post_id) for wo, _ in complete_pairs(runs)}
    max_try: dict[tuple[int, str, int], int] = {}
    for run in runs:
        slot = (run.key.pass_no, run.key.pair, run.key.post_id)
        prev = max_try.get(slot, 0)
        if run.key.pair_try > prev:
            max_try[slot] = run.key.pair_try

    planned: list[PlannedPair] = []
    for pass_no in range(1, passes + 1):
        pair_list = [p for p in study.pairs if pair is None or p.name == pair]
        indexed_posts = list(enumerate(study.posts))
        if pass_no % 2 == 0:
            pair_list = list(reversed(pair_list))
            indexed_posts = list(reversed(indexed_posts))

        for spec in pair_list:
            for q_idx, post_id in indexed_posts:
                if post_id in refused_posts:
                    continue
                slot = (pass_no, spec.name, post_id)
                if slot in done_slots:
                    continue
                pair_try = max_try.get(slot, 0) + 1
                if (q_idx + pass_no) % 2 == 1:
                    arms = (
                        ("without", spec.without_profile),
                        ("with", spec.with_profile),
                    )
                else:
                    arms = (
                        ("with", spec.with_profile),
                        ("without", spec.without_profile),
                    )
                planned.append(
                    PlannedPair(
                        pass_no=pass_no,
                        pair=spec.name,
                        post_id=post_id,
                        pair_try=pair_try,
                        arms=arms,
                    )
                )
    return planned


def _money_alarm_folders(runs: Sequence[StudyRun]) -> list[str]:
    found: list[str] = []
    for run in runs:
        if any(ev.event == "money_alarm" for ev in run.events):
            found.append(run.key.folder())
    return found


def _openrouter_calls_today(runs: Sequence[StudyRun], now_utc: datetime) -> int:
    """Count non-skipped `openrouter/...` calls sent since 00:00 UTC of `now_utc`'s day."""
    day_start = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    total = 0
    for run in runs:
        for call in real_calls(run.record):
            if not call.model.startswith("openrouter/"):
                continue
            try:
                dt = parse_utc_datetime(call.started_at)
            except ValueError:
                dt = None
            if dt is not None and dt >= day_start:
                total += 1
    return total


def _continue_command(args: argparse.Namespace) -> str:
    parts = ["uv run python -m ops.dry_runs"]
    if args.pair is not None:
        parts.extend(["--pair", args.pair])
    if args.passes != 1:
        parts.extend(["--passes", str(args.passes)])
    if args.max_minutes != 150:
        parts.extend(["--max-minutes", str(args.max_minutes)])
    if args.max_openrouter_calls != 40:
        parts.extend(["--max-openrouter-calls", str(args.max_openrouter_calls)])
    if args.dir != DEFAULT_DRY_RUNS_DIR:
        parts.extend(["--dir", str(args.dir)])
    return " ".join(parts)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ops.dry_runs",
        description="Run paired agent dry runs locally without publishing.",
    )
    parser.add_argument("--pair", type=str, default=None)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--max-minutes", type=int, default=150)
    parser.add_argument("--max-openrouter-calls", type=int, default=40)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DRY_RUNS_DIR)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    run_bot: Callable[..., int | None] = run_bot_process,
    now: Callable[[], datetime] = utc_now,
    echo: Callable[[str], None] = print,
    load_dotenv_file: bool = True,
) -> int:
    """Run one dry-run session according to `ops/dry_runs.toml` and return an exit code.

    Returns 0 on normal completion or planned time-limit stop, 1 on safety or
    operational stops (`money_alarm`, exit code 2/3, repeated `not_started`, or
    `KeyboardInterrupt`), and 2 on invalid CLI arguments.
    """
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 2

    if args.passes < 1 or args.max_minutes < 1 or args.max_openrouter_calls < 0:
        echo("Error: --passes >= 1, --max-minutes >= 1, and --max-openrouter-calls >= 0 required")
        return 2

    study = load_study()
    if args.pair is not None and all(p.name != args.pair for p in study.pairs):
        valid = ", ".join(p.name for p in study.pairs)
        echo(f"Error: unknown --pair {args.pair!r} (expected one of: {valid})")
        return 2

    if load_dotenv_file:
        dotenv.load_dotenv()
    environ = dict(os.environ)

    root: Path = args.dir
    run_bot_py = (Path(__file__).resolve().parents[1] / "run_bot.py").resolve()
    session_start = _to_utc(now())
    planned_end = session_start + timedelta(minutes=args.max_minutes)

    all_runs = load_runs(root)
    exit_code = 0

    try:
        alarm_folders = _money_alarm_folders(all_runs)
        if alarm_folders:
            echo(
                "Refusing to start: money_alarm found in "
                + ", ".join(alarm_folders)
                + ". Check billing and continue with a new --dir."
            )
            exit_code = 1
            return exit_code

        interrupted = [r.key.folder() for r in all_runs if r.outcome == "interrupted"]
        echo(f"Planned latest end (UTC): {planned_end.strftime('%Y-%m-%dT%H:%M:%SZ')}")
        if interrupted:
            echo("Interrupted folders found: " + ", ".join(interrupted))
        else:
            echo("Interrupted folders found: none")

        planned = next_pairs(study, all_runs, passes=args.passes, pair=args.pair)
        if not planned:
            echo("Nothing left to run.")
            return 0

        total_runs = len(planned) * 2
        run_counter = 0
        skip_openrouter = False
        refused_posts = {r.key.post_id for r in all_runs if r.outcome == "refused"}
        not_started_posts: set[int] = set()
        stop_session = False

        for item in planned:
            if stop_session:
                break
            if item.post_id in refused_posts:
                continue

            elapsed_min = (_to_utc(now()) - session_start).total_seconds() / 60.0
            if elapsed_min > args.max_minutes - _TIME_RESERVE_MIN:
                echo(
                    f"Stopping before next pair: elapsed {elapsed_min:.1f}m > "
                    f"{args.max_minutes - _TIME_RESERVE_MIN:.1f}m limit."
                )
                break

            spec = study.pair_by_name(item.pair)
            if spec.openrouter:
                if skip_openrouter:
                    continue
                used_today = _openrouter_calls_today(all_runs, _to_utc(now()))
                if used_today + _OPENROUTER_PAIR_RESERVE > args.max_openrouter_calls:
                    echo(
                        f"Skipping OpenRouter pairs for this session: "
                        f"{used_today} calls since 00:00 UTC + {_OPENROUTER_PAIR_RESERVE} "
                        f"> {args.max_openrouter_calls}."
                    )
                    skip_openrouter = True
                    continue

            for pos, (arm, profile_name) in enumerate(item.arms, start=1):
                run_counter += 1
                key = RunKey(
                    pass_no=item.pass_no,
                    pair=item.pair,
                    post_id=item.post_id,
                    pair_try=item.pair_try,
                    position=pos,
                    arm=arm,
                )
                folder = root / key.folder()
                folder.mkdir(parents=True, exist_ok=True)
                log_dir = folder / "forecast_log"

                cmd = [
                    sys.executable,
                    str(run_bot_py),
                    "--mode",
                    "question",
                    "--url",
                    f"https://www.metaculus.com/questions/{item.post_id}/",
                    "--profile",
                    profile_name,
                    "--log-dir",
                    str(log_dir),
                    "--verbose",
                ]

                started_at = _to_utc(now())
                tmp_dir = Path(tempfile.mkdtemp(prefix="dry-run-"))
                raw_output_path = tmp_dir / "raw_output.txt"
                rc: int | None = None
                completed_normally = False
                try:
                    rc = run_bot(cmd, raw_output_path, environ, limit_s=_PER_RUN_LIMIT_S)
                    completed_normally = True
                finally:
                    if raw_output_path.exists():
                        raw_text = raw_output_path.read_text(encoding="utf-8", errors="replace")
                        (folder / "output.txt").write_text(
                            redact(raw_text, environ), encoding="utf-8"
                        )
                    elif completed_normally:
                        (folder / "output.txt").write_text("", encoding="utf-8")
                    shutil.rmtree(tmp_dir, ignore_errors=True)

                finished_at = _to_utc(now())
                result_payload = {
                    "schema_version": 1,
                    "profile": profile_name,
                    "started_at": started_at.isoformat(),
                    "finished_at": finished_at.isoformat(),
                    "exit_code": rc,
                }
                (folder / "result.json").write_text(
                    json.dumps(result_payload, indent=2) + "\n", encoding="utf-8"
                )

                study_run = load_run_folder(folder, key)
                all_runs.append(study_run)

                run_min = max(0.0, (finished_at - started_at).total_seconds() / 60.0)
                n_calls = len(real_calls(study_run.record))
                line = (
                    f"[{run_counter}/{total_runs}] {item.pair} post={item.post_id} "
                    f"{arm} {study_run.outcome} {run_min:.1f}m calls={n_calls}"
                )
                if study_run.outcome == "failed":
                    err_prev = error_preview(study_run)
                    if err_prev:
                        line += f" error={err_prev}"
                echo(line)

                if any(ev.event == "money_alarm" for ev in study_run.events):
                    echo(
                        f"Stopping immediately: money_alarm recorded in {folder.name}. "
                        "Check billing before continuing with a new --dir."
                    )
                    exit_code = 1
                    stop_session = True
                    break

                if rc in (2, 3):
                    echo(f"Stopping immediately: run_bot exited with code {rc}.")
                    exit_code = 1
                    stop_session = True
                    break

                if study_run.outcome == "not_started":
                    not_started_posts.add(item.post_id)
                    if len(not_started_posts) >= 2:
                        echo(
                            "Stopping immediately: not_started on 2 different questions "
                            "in one session."
                        )
                        exit_code = 1
                        stop_session = True
                        break

                if spec.openrouter and study_run.outcome == "no_quota":
                    echo("Skipping remaining OpenRouter pairs for this session after no_quota.")
                    skip_openrouter = True

                if study_run.outcome == "refused":
                    refused_posts.add(item.post_id)

                if pos == 1 and not study_run.counts:
                    break

        return exit_code
    except KeyboardInterrupt:
        echo("Interrupted by user (Ctrl-C); current run left without result.json.")
        exit_code = 1
        return exit_code
    finally:
        latest_runs = load_runs(root)
        remaining = next_pairs(study, latest_runs, passes=args.passes, pair=args.pair)
        if remaining:
            rem_counts = Counter(p.pair for p in remaining)
            detail = ", ".join(f"{name}={cnt}" for name, cnt in sorted(rem_counts.items()))
            echo(f"Remaining pairs: {len(remaining)} ({detail})")
        else:
            echo("Remaining pairs: 0 (all planned pairs complete)")
        if _money_alarm_folders(latest_runs):
            echo("Check billing, then continue with a new --dir.")
        else:
            echo(f"Continue with: {_continue_command(args)}")
        echo(_REMINDER_LINE)


if __name__ == "__main__":
    raise SystemExit(main())
