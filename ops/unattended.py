"""Run one unattended forecasting cycle: rehearse save, run bot, check coverage, save, and signal.

Run directly with `python -m ops.unattended --log-repo DIR [--limit 2]`.
Keeps all raw output and secrets out of stdout so public runner logs show only
one fixed-vocabulary status line while full redacted reports and forecast logs
are committed to a private repository.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal as _signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

import dotenv
import requests

from bot_runtime.posting import PendingComments
from bot_runtime.profiles import load_profiles
from bot_runtime.release import MAX_WITHHELD_24H
from evaluation.coverage import (
    NoPosts,
    QuestionState,
    check_coverage,
    fetch_states,
    format_coverage,
    read_known_questions,
)
from evaluation.records import parse_utc_datetime
from forecast_log.releases import ReleaseHistory, read_release_history
from forecast_log.store import ForecastLogStore, redact
from ops.target import (
    DEFAULT_TARGET_PATH,
    Target,
    TargetCheck,
    TargetError,
    check_target,
    load_target,
)

_HEARTBEAT_CYCLE_ENV = "HEARTBEAT_CYCLE_SECRET"
_HEARTBEAT_COVERAGE_ENV = "HEARTBEAT_COVERAGE_SECRET"
_STRIPPED_ENV_KEYS = frozenset({_HEARTBEAT_CYCLE_ENV, _HEARTBEAT_COVERAGE_ENV})
_GIT_TIMEOUT_S = 60.0
_PUSH_TRIES = 3
_SIGNAL_TRIES = 3
_SIGNAL_TIMEOUT_S = 10.0
_GIT_NEUTRAL_IDENTITY = {
    "GIT_AUTHOR_NAME": "forecast-bot",
    "GIT_AUTHOR_EMAIL": "forecast-bot@users.noreply.github.com",
    "GIT_COMMITTER_NAME": "forecast-bot",
    "GIT_COMMITTER_EMAIL": "forecast-bot@users.noreply.github.com",
    "GIT_TERMINAL_PROMPT": "0",
}
_DEFAULT_PROFILES_PATH = Path(__file__).resolve().parents[1] / "bot_profiles.toml"


def _withholding_off() -> bool:
    return False


def _default_profile_withholds(profiles_path: Path = _DEFAULT_PROFILES_PATH) -> bool:
    """Return True if `default_profile` in `profiles_path` enables `low_confidence = 'withhold'`."""
    try:
        book = load_profiles(profiles_path)
        profile = book.profiles.get(book.default_profile)
        return profile is not None and profile.low_confidence == "withhold"
    except Exception:  # noqa: BLE001 - unreadable profile file counts as withholding off
        return False


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _strip_heartbeat_env(environ: Mapping[str, str]) -> dict[str, str]:
    return {k: v for k, v in environ.items() if k not in _STRIPPED_ENV_KEYS}


def _git_env(environ: Mapping[str, str]) -> dict[str, str]:
    env = _strip_heartbeat_env(environ)
    env.update(_GIT_NEUTRAL_IDENTITY)
    return env


def _run_git(
    args: Sequence[str],
    *,
    cwd: Path,
    environ: Mapping[str, str],
    capture_stdout: bool = False,
) -> tuple[bool, str]:
    """Run one git subprocess with a 60-second limit and neutral author identity."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            env=_git_env(environ),
            stdout=subprocess.PIPE if capture_stdout else subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False, ""
    out = proc.stdout.decode("utf-8", errors="replace").strip() if capture_stdout else ""
    return proc.returncode == 0, out


def _rebase_in_progress(repo: Path, environ: Mapping[str, str]) -> bool:
    ok, raw_git_dir = _run_git(
        ["rev-parse", "--git-dir"], cwd=repo, environ=environ, capture_stdout=True
    )
    if not ok or not raw_git_dir:
        return False
    git_dir = Path(raw_git_dir)
    if not git_dir.is_absolute():
        git_dir = repo / git_dir
    return (git_dir / "rebase-merge").exists() or (git_dir / "rebase-apply").exists()


def _code_commit(code_dir: Path, environ: Mapping[str, str]) -> str:
    ok, sha = _run_git(["rev-parse", "HEAD"], cwd=code_dir, environ=environ, capture_stdout=True)
    return sha if ok and sha else "unknown"


def _rehearse_push(log_repo: Path, environ: Mapping[str, str]) -> bool:
    """Verify remote write access with `git push --dry-run --porcelain` before running the bot.

    Accepts exit 0 and a non-fast-forward `[rejected]` response (meaning remote
    authentication succeeded and a rebase at save time will integrate the
    upstream commit). Rejects transport/auth failures and timeouts.
    """
    try:
        proc = subprocess.run(
            ["git", "push", "--dry-run", "--porcelain"],
            cwd=str(log_repo),
            env=_git_env(environ),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=_GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if proc.returncode == 0:
        return True
    if proc.returncode == 1:
        out = proc.stdout.decode("utf-8", errors="replace")
        return "[rejected]" in out and ("(fetch first)" in out or "(non-fast-forward)" in out)
    return False


def _save_log_repo(log_repo: Path, *, cycle_start: datetime, environ: Mapping[str, str]) -> str:
    """Stage, commit, and push `log_repo` with up to 3 rebase-and-push tries.

    Returns one of `"saved"`, `"failed (commit)"`, `"failed (rebase)"`, or
    `"failed (push)"`. Aborts any failed rebase so the working tree is left clean.
    """
    ok_add, _ = _run_git(["add", "-A"], cwd=log_repo, environ=environ)
    if not ok_add:
        return "failed (commit)"

    msg = f"Cycle {cycle_start.strftime('%Y-%m-%dT%H:%M:%SZ')}"
    ok_commit, _ = _run_git(["commit", "-m", msg], cwd=log_repo, environ=environ)
    if not ok_commit:
        return "failed (commit)"

    for attempt in range(1, _PUSH_TRIES + 1):
        ok_push, _ = _run_git(["push"], cwd=log_repo, environ=environ)
        if ok_push:
            return "saved"
        if attempt >= _PUSH_TRIES:
            break
        ok_pull, _ = _run_git(["pull", "--rebase"], cwd=log_repo, environ=environ)
        if not ok_pull and _rebase_in_progress(log_repo, environ):
            _run_git(["rebase", "--abort"], cwd=log_repo, environ=environ)
            return "failed (rebase)"

    return "failed (push)"


def run_bot_process(
    command: Sequence[str],
    output: Path,
    environ: Mapping[str, str],
    *,
    limit_s: float = 2700,
    grace_s: float = 60,
) -> int | None:
    """Run the bot with its output in a file. Returns the exit code, or None if it was stopped at the limit."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "wb") as out_file:
        proc = subprocess.Popen(
            list(command),
            stdout=out_file,
            stderr=subprocess.STDOUT,
            env=dict(environ),
        )
        try:
            return proc.wait(timeout=limit_s)
        except subprocess.TimeoutExpired:
            with suppress(OSError):
                proc.send_signal(_signal.SIGINT)
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                with suppress(OSError):
                    proc.kill()
                proc.wait()
            return None


def send_signal(url: str) -> bool:
    """GET the address, 3 tries of 10 seconds. True if one got a 2xx. Never raises, never prints the address."""
    if not url or not url.strip():
        return False
    for attempt in range(1, _SIGNAL_TRIES + 1):
        try:
            resp = requests.get(url, timeout=_SIGNAL_TIMEOUT_S)
            if 200 <= resp.status_code < 300:
                return True
        except Exception:  # noqa: BLE001 - heartbeats must never raise or expose URLs
            pass
        if attempt < _SIGNAL_TRIES:
            time.sleep(1.0)
    return False


def _allocate_report_path(log_repo: Path, cycle_start: datetime) -> Path:
    day_dir = log_repo / "reports" / cycle_start.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    stem = cycle_start.strftime("%H%M%S")
    candidate = day_dir / f"{stem}.txt"
    suffix = 1
    while candidate.exists():
        candidate = day_dir / f"{stem}-{suffix}.txt"
        suffix += 1
    return candidate


def _read_cycle_events(
    forecast_log_dir: Path,
    cycle_start: datetime,
) -> tuple[list[str], bool, tuple[int, ...]]:
    """Inspect log events written at or after `cycle_start` for alarms, clean finish, and rehearsal give-ups."""
    store = ForecastLogStore(forecast_log_dir)
    try:
        events = store.read_events().records
    except OSError:
        return [], False, ()

    alarm_models: list[str] = []
    clean_finish = False
    given_up_ids: set[int] = set()
    for ev in events:
        try:
            ev_dt = parse_utc_datetime(ev.at)
        except ValueError:
            continue
        if ev_dt is None or ev_dt < cycle_start:
            continue
        if ev.event == "money_alarm":
            model = str(ev.data.get("model") or "unknown")
            if model not in alarm_models:
                alarm_models.append(model)
        elif ev.event == "run_finished":
            lf = ev.data.get("log_failures")
            if isinstance(lf, int) and not isinstance(lf, bool) and lf == 0:
                clean_finish = True
        elif ev.event == "rehearsal_given_up":
            raw_ids = ev.data.get("question_ids")
            if isinstance(raw_ids, list):
                for item in raw_ids:
                    if isinstance(item, int) and not isinstance(item, bool):
                        given_up_ids.add(item)

    return alarm_models, clean_finish, tuple(sorted(given_up_ids))


def _read_spending_causes(forecast_log_dir: Path, cycle_start: datetime) -> list[str]:
    """Return urgent causes for money stops and refused paid models since `cycle_start`.

    One line per cap, with the ids of all questions it stopped.
    """
    store = ForecastLogStore(forecast_log_dir)
    try:
        events = store.read_events().records
    except OSError:
        return []

    stops: dict[str, tuple[str, set[int]]] = {}
    refused: list[str] = []
    for ev in events:
        if ev.event not in ("spending_stopped", "paid_model_refused"):
            continue
        try:
            ev_dt = parse_utc_datetime(ev.at)
        except ValueError:
            continue
        if ev_dt is None or ev_dt < cycle_start:
            continue
        if ev.event == "paid_model_refused":
            line = (
                f"paid model refused: {ev.data.get('model') or 'unknown'}, "
                f"HTTP {ev.data.get('http_status')}"
            )
            if line not in refused:
                refused.append(line)
            continue
        cap = str(ev.data.get("cap") or "unknown")
        _, ids = stops.setdefault(cap, (str(ev.data.get("text") or "no reason given"), set()))
        if isinstance(ev.question_id, int) and not isinstance(ev.question_id, bool):
            ids.add(ev.question_id)

    causes: list[str] = []
    for cap, (text, ids) in stops.items():
        line = f"spending stopped: {cap}, {text}"
        if ids:
            line += ", questions " + ", ".join(str(q) for q in sorted(ids))
        causes.append(line)
    return causes + refused


def _read_release_events(
    forecast_log_dir: Path,
    cycle_start: datetime,
) -> tuple[ReleaseHistory, tuple[int, ...], tuple[int, ...]]:
    """Read release history and ids withheld or limit-reached during the current cycle."""
    store = ForecastLogStore(forecast_log_dir)
    try:
        events = store.read_events().records
    except OSError:
        return ReleaseHistory(postponed={}, withheld={}), (), ()

    history = read_release_history(events)
    cycle_withheld: set[int] = set()
    cycle_limit: set[int] = set()
    for ev in events:
        if ev.event != "release_decision" or ev.data.get("publish") is not True:
            continue
        qid = ev.question_id
        if not isinstance(qid, int) or isinstance(qid, bool):
            continue
        try:
            ev_dt = parse_utc_datetime(ev.at)
        except ValueError:
            continue
        if ev_dt is None or ev_dt < cycle_start:
            continue
        if ev.data.get("action") == "withhold":
            cycle_withheld.add(qid)
        if ev.data.get("reason") == "limit_reached":
            cycle_limit.add(qid)

    return history, tuple(sorted(cycle_withheld)), tuple(sorted(cycle_limit))


def run_cycle(
    log_repo: Path,
    *,
    limit: int,
    environ: Mapping[str, str],
    now: Callable[[], datetime],
    run_bot: Callable[[Sequence[str], Path, Mapping[str, str]], int | None],
    load: Callable[[], Target],
    check: Callable[[Target], TargetCheck],
    fetch: Callable[[str], Sequence[QuestionState]],
    signal: Callable[[str], bool],
    withholding_on: Callable[[], bool] = _withholding_off,
    echo: Callable[[str], None] = print,
) -> int:
    """One cycle: target check, run bot, coverage across tournaments, save, signal. Returns exit code."""
    step = "init"
    tmp_dir: Path | None = None
    cycle_start: datetime | None = None
    saved_log = False
    try:
        log_repo = Path(log_repo)
        cycle_start = _to_utc(now())
        child_env = _strip_heartbeat_env(environ)
        code_dir = Path(__file__).resolve().parents[1]

        started_path = log_repo / "started_at.txt"
        stopped_path = log_repo / "STOPPED"
        known_path = log_repo / "known_questions.txt"
        forecast_log_dir = log_repo / "forecast_log"

        # 1. Read or initialize started_at.txt (never overwrite an existing unreadable file).
        step = "started_at"
        since_dt: datetime | None = None
        if not started_path.exists():
            started_path.write_text(cycle_start.isoformat() + "\n", encoding="utf-8")
            since_dt = cycle_start
        else:
            try:
                raw_since = started_path.read_text(encoding="utf-8").strip()
                since_dt = parse_utc_datetime(raw_since)
            except (OSError, ValueError):
                since_dt = None

        # 2. Load and check bot_target.toml.
        step = "target"
        target: Target | None = None
        target_check = TargetCheck(problems=(), notes=(), not_started=frozenset())
        target_error: str | None = None
        urgent_causes: list[str] = []

        try:
            target = load()
        except TargetError as exc:
            target_error = str(exc)
            urgent_causes.append(f"invalid target file: {target_error}")
        else:
            target_check = check(target)
            for prob in target_check.problems:
                urgent_causes.append(prob)

        # 3. Check STOPPED, rehearse git push, and run the bot (only if target is valid).
        step = "bot"
        stopped_existed = stopped_path.exists()
        access_failed = False
        bot_rc: int | None = None
        bot_ran = False
        raw_output_path: Path | None = None

        if target is None:
            bot_status = "not started"
        elif stopped_existed:
            bot_status = "stopped"
        else:
            if not _rehearse_push(log_repo, environ):
                access_failed = True
                bot_status = "not started"
            else:
                tmp_dir = Path(tempfile.mkdtemp(prefix="bot-cycle-"))
                raw_output_path = tmp_dir / "bot_output.txt"
                bot_cmd = [
                    sys.executable,
                    str(code_dir / "run_bot.py"),
                    "--mode",
                    "tournament",
                    "--publish",
                    "--limit",
                    str(limit),
                    "--log-dir",
                    str(forecast_log_dir),
                ]
                bot_rc = run_bot(bot_cmd, raw_output_path, child_env)
                bot_ran = True
                bot_status = "timeout" if bot_rc is None else str(bot_rc)

        # 4. Check for money_alarm, run_finished, rehearsal_given_up, and refused comments in this cycle.
        step = "money_alarm"
        alarm_models, has_clean_finish, rehearsal_given_up = _read_cycle_events(
            forecast_log_dir, cycle_start
        )
        stopped_written_now = False
        if alarm_models and not stopped_existed:
            models_text = redact(", ".join(alarm_models), environ)
            stopped_path.write_text(
                f"time: {_to_utc(now()).isoformat()}\nmodel: {models_text}\n",
                encoding="utf-8",
            )
            stopped_written_now = True
        if alarm_models:
            urgent_causes.append("money alarm: " + ", ".join(alarm_models))
        if rehearsal_given_up:
            ids_str = ", ".join(str(q) for q in rehearsal_given_up)
            urgent_causes.append(f"rehearsal: given up after 3 tries: {ids_str}")
        urgent_causes.extend(_read_spending_causes(forecast_log_dir, cycle_start))

        refused_now = PendingComments(forecast_log_dir).refused_since(cycle_start)
        if refused_now:
            urgent_causes.append("comment refused in this cycle: " + ", ".join(refused_now))

        try:
            use_withholding = bool(withholding_on())
        except Exception:  # noqa: BLE001 - unreadable profile status counts as off
            use_withholding = False

        withheld_for_coverage: Collection[int] = ()
        if use_withholding:
            rel_history, cycle_withheld, cycle_limit = _read_release_events(
                forecast_log_dir, cycle_start
            )
            withheld_for_coverage = rel_history.withheld.keys()
            recent_withheld = rel_history.withheld_since(cycle_start - timedelta(hours=24))
            if len(recent_withheld) >= MAX_WITHHELD_24H and cycle_withheld:
                ids_str = ", ".join(str(q) for q in recent_withheld)
                urgent_causes.append(
                    f"withheld too often: {len(recent_withheld)} in 24 hours ({ids_str})"
                )
            if cycle_limit:
                ids_str = ", ".join(str(q) for q in cycle_limit)
                urgent_causes.append(
                    f"far from a price but sent, limit of withheld questions reached: {ids_str}"
                )

        # 5. Check coverage across every configured tournament.
        step = "coverage"
        coverage_status = "unknown"
        coverage_text = "coverage: unknown"
        if target is not None and since_dt is not None:
            try:
                known_ids = read_known_questions(known_path) if known_path.exists() else set()
            except Exception as exc:  # noqa: BLE001 - unreadable known file yields unknown
                coverage_status = "unknown"
                coverage_text = f"coverage: unknown ({type(exc).__name__})"
            else:
                combined_states: list[QuestionState] = []
                seen_qids: set[int] = set()
                per_tournament_lines: list[str] = []
                any_unreadable_tournament = False

                for slug in target.tournaments:
                    try:
                        slug_states = list(fetch(slug))
                    except NoPosts:
                        if slug in target_check.not_started:
                            per_tournament_lines.append(f"  {slug}: 0 posts (not started)")
                            continue
                        any_unreadable_tournament = True
                        per_tournament_lines.append(f"  {slug}: error (NoPosts)")
                        continue
                    except Exception as exc:  # noqa: BLE001 - keep checking other tournaments
                        any_unreadable_tournament = True
                        per_tournament_lines.append(f"  {slug}: error ({type(exc).__name__})")
                        continue

                    post_count = len({s.post_id for s in slug_states})
                    per_tournament_lines.append(f"  {slug}: {post_count} posts")
                    for st in slug_states:
                        if st.question_id not in seen_qids:
                            seen_qids.add(st.question_id)
                            combined_states.append(st)

                cov_report = check_coverage(
                    combined_states,
                    now=_to_utc(now()),
                    since=since_dt,
                    known=known_ids,
                    withheld=withheld_for_coverage,
                )
                if cov_report.closing_soon:
                    ids_str = ", ".join(str(q) for q in cov_report.closing_soon)
                    urgent_causes.append(f"closing soon: {ids_str}")
                if cov_report.missed:
                    ids_str = ", ".join(str(q) for q in cov_report.missed)
                    urgent_causes.append(f"missed: {ids_str}")

                if any_unreadable_tournament:
                    coverage_status = "unknown"
                elif cov_report.ok:
                    coverage_status = "ok"
                else:
                    coverage_status = "attention"

                cov_parts = ["tournaments:", *per_tournament_lines, format_coverage(cov_report)]
                coverage_text = "\n".join(cov_parts)

        # 6. Write the redacted report into the private repository (nothing written after this).
        step = "report"
        raw_bot_text = ""
        if raw_output_path is not None and raw_output_path.exists():
            raw_bot_text = raw_output_path.read_text(encoding="utf-8", errors="replace")

        run_id_str = environ.get("GITHUB_RUN_ID", "local")
        commit_sha = _code_commit(code_dir, environ)

        target_lines: list[str] = []
        if target_error is not None:
            target_lines.append(f"error: {target_error}")
        elif target is not None:
            target_lines.append(f"tournaments: {', '.join(target.tournaments)}")
            target_lines.append(f"minibench_allowed: {target.minibench_allowed}")
            for prob in target_check.problems:
                target_lines.append(f"problem: {prob}")
            for note in target_check.notes:
                target_lines.append(f"note: {note}")

        report_parts = [
            f"github_run_id: {run_id_str}",
            f"code_commit: {commit_sha}",
            f"cycle_start: {cycle_start.isoformat()}",
            f"bot: {bot_status}",
            "",
            "--- TARGET ---",
            *target_lines,
        ]
        if urgent_causes:
            report_parts.extend(["", "--- URGENT ---", *(f"- {cause}" for cause in urgent_causes)])
        report_parts.extend(
            [
                "",
                "--- BOT OUTPUT ---",
                raw_bot_text.rstrip(),
                "",
                "--- COVERAGE ---",
                coverage_text,
                "",
            ]
        )
        redacted_report = redact("\n".join(report_parts), environ)
        report_path = _allocate_report_path(log_repo, cycle_start)
        report_path.write_text(redacted_report, encoding="utf-8")

        # 7. Commit and push to the private repository.
        step = "save"
        if access_failed:
            log_status = "failed (access)"
        else:
            log_status = _save_log_repo(log_repo, cycle_start=cycle_start, environ=environ)
        saved_log = True

        # 8. Send Better Stack signals.
        step = "signals"
        cycle_due = (
            target is not None
            and log_status == "saved"
            and (stopped_existed or (bot_ran and bot_rc in (0, 1) and has_clean_finish))
        )
        is_urgent = bool(urgent_causes)
        coverage_ok_due = not is_urgent and coverage_status == "ok" and not stopped_path.exists()

        accepted_signals: list[str] = []
        if cycle_due:
            cycle_url = environ.get(_HEARTBEAT_CYCLE_ENV, "").strip()
            if cycle_url and signal(cycle_url):
                accepted_signals.append("cycle")

        cov_url = environ.get(_HEARTBEAT_COVERAGE_ENV, "").strip()
        if cov_url:
            if is_urgent:
                if signal(cov_url.rstrip("/") + "/fail"):
                    accepted_signals.append("coverage failed")
            elif coverage_ok_due and signal(cov_url):
                accepted_signals.append("coverage")

        # 9. Print the single public summary line.
        step = "summary"
        signals_str = ", ".join(accepted_signals) if accepted_signals else "none"
        echo(
            f"bot: {bot_status} | log: {log_status} | "
            f"coverage: {coverage_status} | signals: {signals_str}"
        )

        if not cycle_due or coverage_status == "unknown" or stopped_written_now:
            return 1
        return 0
    except Exception as exc:  # noqa: BLE001 - never emit traceback or secrets on public stdout
        if not saved_log:
            with suppress(Exception):
                _save_log_repo(
                    Path(log_repo),
                    cycle_start=cycle_start or datetime.now(UTC),
                    environ=environ,
                )
        echo(f"cycle failed: {step}, {type(exc).__name__}")
        return 1
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ops.unattended",
        description="Run one unattended forecasting cycle.",
    )
    parser.add_argument("--log-repo", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run one unattended cycle."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 2
    if args.limit < 1:
        print("cycle failed: args, ValueError")
        return 1

    dotenv.load_dotenv()
    environ = dict(os.environ)

    def _load() -> Target:
        return load_target(DEFAULT_TARGET_PATH)

    def _check(target: Target) -> TargetCheck:
        token = environ.get("METACULUS_TOKEN", "").strip()
        return check_target(target, token=token, now=datetime.now(UTC))

    def _fetch(slug: str) -> list[QuestionState]:
        token = environ.get("METACULUS_TOKEN", "").strip()
        return fetch_states(slug, token=token)

    return run_cycle(
        args.log_repo,
        limit=args.limit,
        environ=environ,
        now=lambda: datetime.now(UTC),
        run_bot=run_bot_process,
        load=_load,
        check=_check,
        fetch=_fetch,
        signal=send_signal,
        withholding_on=_default_profile_withholds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
