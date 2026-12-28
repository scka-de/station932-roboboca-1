from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from bot_runtime.posting import PendingComment, PendingComments
from evaluation.coverage import NoPosts, QuestionState
from forecast_log.records import SCHEMA_VERSION, LogEvent
from forecast_log.store import ForecastLogStore
from ops.target import Target, TargetCheck, TargetError
from ops.unattended import run_bot_process, run_cycle


def _git(
    args: Sequence[str], *, cwd: Path, env: Mapping[str, str]
) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=dict(env),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"git {args} failed: {res.stderr}\n{res.stdout}")
    return res


def _dt(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(UTC)


def _ok_state(
    qid: int = 1,
    *,
    waiting: bool = False,
    open_time: str = "2027-01-10T10:00:00Z",
    close_time: str = "2027-01-11T12:00:00Z",
) -> QuestionState:
    return QuestionState(
        question_id=qid,
        post_id=qid + 1000,
        open_time=_dt(open_time),
        close_time=_dt(close_time),
        forecasts=0 if waiting else 1,
        conditional=False,
    )


def _write_event(
    log_repo: Path,
    event: str,
    at: datetime,
    data: dict[str, Any],
    *,
    question_id: int | None = None,
) -> None:
    store = ForecastLogStore(log_repo / "forecast_log")
    store.append_event(
        LogEvent(
            schema_version=SCHEMA_VERSION,
            event=event,
            run_id="run-1",
            at=at.isoformat(),
            question_id=question_id,
            data=data,
        )
    )


def _default_target() -> Target:
    return Target(("bot-testing-area",), False)


def _empty_check(_t: Target) -> TargetCheck:
    return TargetCheck(problems=(), notes=(), not_started=frozenset())


class TestUnattendedCycle(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.empty_home = self.tmp / "empty_home"
        self.empty_home.mkdir()
        self.base_env: dict[str, str] = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(self.empty_home),
            "GIT_CONFIG_NOSYSTEM": "1",
            "METACULUS_TOKEN": "fake-metaculus-token-987654321",
            "GEMINI_API_KEY": "fake-gemini-key-123456789",
            "OPENROUTER_API_KEY": "fake-openrouter-key-111222333",
            "HEARTBEAT_CYCLE_SECRET": "https://uptime.example/api/v1/heartbeat/CYCLE_SECRET_TOKEN",
            "HEARTBEAT_COVERAGE_SECRET": "https://uptime.example/api/v1/heartbeat/COV_SECRET_TOKEN",
            "GITHUB_RUN_ID": "999001",
            "GITHUB_SHA": "0" * 40,
        }
        self.git_setup_env = {
            **self.base_env,
            "GIT_AUTHOR_NAME": "owner",
            "GIT_AUTHOR_EMAIL": "owner@example.test",
            "GIT_COMMITTER_NAME": "owner",
            "GIT_COMMITTER_EMAIL": "owner@example.test",
        }
        self.bare, self.work = self._make_repo("main")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _make_repo(self, name: str) -> tuple[Path, Path]:
        bare = self.tmp / f"{name}.git"
        seed = self.tmp / f"{name}_seed"
        work = self.tmp / f"{name}_work"
        _git(["init", "--bare", str(bare)], cwd=self.tmp, env=self.git_setup_env)
        _git(["clone", f"file://{bare}", str(seed)], cwd=self.tmp, env=self.git_setup_env)
        (seed / "README.md").write_text("initial\n", encoding="utf-8")
        _git(["add", "README.md"], cwd=seed, env=self.git_setup_env)
        _git(["commit", "-m", "Initial commit"], cwd=seed, env=self.git_setup_env)
        _git(["push", "origin", "HEAD"], cwd=seed, env=self.git_setup_env)
        _git(
            ["clone", "--depth", "1", f"file://{bare}", str(work)],
            cwd=self.tmp,
            env=self.git_setup_env,
        )
        return bare, work

    def test_case_1_2_3_4_outcomes_signals_and_public_line(self) -> None:
        t0 = _dt("2027-01-10T12:00:00Z")

        # 1 / U1: All well -> neutral author, tournament command, both signals, returns 0
        lines: list[str] = []
        signals: list[str] = []
        seen_cmds: list[list[str]] = []

        def bot_ok(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            seen_cmds.append(list(cmd))
            out.write_text("Forecast ok\n", encoding="utf-8")
            _write_event(self.work, "run_finished", t0 + timedelta(seconds=1), {"log_failures": 0})
            return 0

        rc = run_cycle(
            self.work,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_ok,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _slug: [_ok_state(1)],
            signal=lambda url: (signals.append(url), True)[1],
            echo=lines.append,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(lines, ["bot: 0 | log: saved | coverage: ok | signals: cycle, coverage"])
        self.assertEqual(
            signals,
            [
                self.base_env["HEARTBEAT_CYCLE_SECRET"],
                self.base_env["HEARTBEAT_COVERAGE_SECRET"],
            ],
        )
        self.assertEqual(
            seen_cmds[0][2:7],
            ["--mode", "tournament", "--publish", "--limit", "2"],
        )
        author = _git(
            ["log", "-1", "--format=%an <%ae>"], cwd=self.bare, env=self.base_env
        ).stdout.strip()
        self.assertEqual(author, "forecast-bot <forecast-bot@users.noreply.github.com>")

        # 2. Bot 1 with run_finished, coverage attention (waiting, not closing soon) -> only cycle, returns 0
        t1 = t0 + timedelta(minutes=70)
        lines2: list[str] = []
        signals2: list[str] = []

        def bot_exit1(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            out.write_text("One question failed\n", encoding="utf-8")
            _write_event(self.work, "run_finished", t1 + timedelta(seconds=1), {"log_failures": 0})
            return 1

        rc2 = run_cycle(
            self.work,
            limit=2,
            environ=self.base_env,
            now=lambda: t1,
            run_bot=bot_exit1,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _slug: [_ok_state(2, waiting=True)],
            signal=lambda url: (signals2.append(url), True)[1],
            echo=lines2.append,
        )
        self.assertEqual(rc2, 0)
        self.assertEqual(lines2, ["bot: 1 | log: saved | coverage: attention | signals: cycle"])
        self.assertEqual(signals2, [self.base_env["HEARTBEAT_CYCLE_SECRET"]])

        # 3. Bot 1 without run_finished, bot 2, or timeout -> no cycle, returns 1; report still saved
        for idx, (ret_val, label) in enumerate([(1, "1"), (2, "2"), (None, "timeout")]):
            ti = t1 + timedelta(minutes=20 * (idx + 1))
            out_lines: list[str] = []
            sigs: list[str] = []

            def _bot_bad(
                cmd: Sequence[str],
                out: Path,
                env: Mapping[str, str],
                _rv: int | None = ret_val,
            ) -> int | None:
                out.write_text("partial output\n", encoding="utf-8")
                return _rv

            rci = run_cycle(
                self.work,
                limit=2,
                environ=self.base_env,
                now=lambda _t=ti: _t,
                run_bot=_bot_bad,
                load=_default_target,
                check=_empty_check,
                fetch=lambda _slug: [_ok_state(1)],
                signal=lambda url, _s=sigs: (_s.append(url), True)[1],
                echo=out_lines.append,
            )
            self.assertEqual(rci, 1)
            self.assertEqual(
                out_lines, [f"bot: {label} | log: saved | coverage: ok | signals: coverage"]
            )
            self.assertEqual(sigs, [self.base_env["HEARTBEAT_COVERAGE_SECRET"]])
            report_file = (
                self.work / "reports" / ti.strftime("%Y-%m-%d") / f"{ti.strftime('%H%M%S')}.txt"
            )
            self.assertTrue(report_file.exists())

        # 4. Reading fails -> unknown, no coverage, returns 1
        t4 = t1 + timedelta(hours=2)
        lines4: list[str] = []
        sigs4: list[str] = []

        def bot_ok4(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            _write_event(self.work, "run_finished", t4 + timedelta(seconds=1), {"log_failures": 0})
            return 0

        rc4 = run_cycle(
            self.work,
            limit=2,
            environ=self.base_env,
            now=lambda: t4,
            run_bot=bot_ok4,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _slug: (_ for _ in ()).throw(RuntimeError("api down")),
            signal=lambda url: (sigs4.append(url), True)[1],
            echo=lines4.append,
        )
        self.assertEqual(rc4, 1)
        self.assertEqual(lines4, ["bot: 0 | log: saved | coverage: unknown | signals: cycle"])
        self.assertEqual(sigs4, [self.base_env["HEARTBEAT_CYCLE_SECRET"]])

    def test_case_5_rebase_conflict_remote_gone_before_and_during(self) -> None:
        t0 = _dt("2027-01-10T12:00:00Z")

        # 5a. Another copy pushed another file -> rebased and saved
        other = self.tmp / "other_clone"
        _git(["clone", f"file://{self.bare}", str(other)], cwd=self.tmp, env=self.git_setup_env)
        (other / "extra.txt").write_text("from other\n", encoding="utf-8")
        _git(["add", "extra.txt"], cwd=other, env=self.git_setup_env)
        _git(["commit", "-m", "Other file"], cwd=other, env=self.git_setup_env)
        _git(["push", "origin", "HEAD"], cwd=other, env=self.git_setup_env)

        lines_a: list[str] = []

        def bot_a(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            _write_event(self.work, "run_finished", t0 + timedelta(seconds=1), {"log_failures": 0})
            return 0

        rc_a = run_cycle(
            self.work,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_a,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _slug: [_ok_state(1)],
            signal=lambda _u: True,
            echo=lines_a.append,
        )
        self.assertEqual(rc_a, 0)
        self.assertIn("log: saved", lines_a[0])
        self.assertTrue((self.work / "extra.txt").exists())

        # 5b. Same line changed -> failed (rebase), no rebase left open, returns 1
        _git(["pull", "--rebase"], cwd=other, env=self.git_setup_env)
        (other / "started_at.txt").write_text("2027-01-01T00:00:00+00:00\n", encoding="utf-8")
        _git(["add", "started_at.txt"], cwd=other, env=self.git_setup_env)
        _git(["commit", "-m", "Conflict line"], cwd=other, env=self.git_setup_env)
        _git(["push", "origin", "HEAD"], cwd=other, env=self.git_setup_env)

        (self.work / "started_at.txt").write_text("2027-01-02T00:00:00+00:00\n", encoding="utf-8")
        lines_b: list[str] = []
        t1 = t0 + timedelta(minutes=20)
        rc_b = run_cycle(
            self.work,
            limit=2,
            environ=self.base_env,
            now=lambda: t1,
            run_bot=lambda c, o, e: 0,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _slug: [_ok_state(1)],
            signal=lambda _u: True,
            echo=lines_b.append,
        )
        self.assertEqual(rc_b, 1)
        self.assertIn("log: failed (rebase)", lines_b[0])
        self.assertFalse((self.work / ".git" / "rebase-merge").exists())
        self.assertFalse((self.work / ".git" / "rebase-apply").exists())

        # 5c. Remote gone before start -> bot not started, failed (access), no cycle, returns 1
        bare_c, work_c = self._make_repo("gone_before")
        shutil.rmtree(bare_c)
        bot_called = {"n": 0}
        lines_c: list[str] = []
        sigs_c: list[str] = []
        rc_c = run_cycle(
            work_c,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=lambda c, o, e: (bot_called.__setitem__("n", bot_called["n"] + 1), 0)[1],
            load=_default_target,
            check=_empty_check,
            fetch=lambda _slug: [_ok_state(1)],
            signal=lambda url: (sigs_c.append(url), True)[1],
            echo=lines_c.append,
        )
        self.assertEqual(rc_c, 1)
        self.assertEqual(bot_called["n"], 0)
        self.assertEqual(
            lines_c, ["bot: not started | log: failed (access) | coverage: ok | signals: coverage"]
        )
        self.assertNotIn(self.base_env["HEARTBEAT_CYCLE_SECRET"], sigs_c)

        # 5d. Remote gone during the run -> failed (push), returns 1
        bare_d, work_d = self._make_repo("gone_during")
        lines_d: list[str] = []

        def bot_deletes_remote(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            shutil.rmtree(bare_d)
            _write_event(work_d, "run_finished", t0 + timedelta(seconds=1), {"log_failures": 0})
            return 0

        rc_d = run_cycle(
            work_d,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_deletes_remote,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _slug: [_ok_state(1)],
            signal=lambda _u: True,
            echo=lines_d.append,
        )
        self.assertEqual(rc_d, 1)
        self.assertIn("log: failed (push)", lines_d[0])

    def test_case_6_7_8_9_10_12_alarm_secrets_command_started_at_error_and_commit(self) -> None:
        t0 = _dt("2027-01-10T12:00:00Z")
        seen_cmds: list[list[str]] = []
        seen_envs: list[dict[str, str]] = []
        lines6: list[str] = []
        sigs6: list[str] = []

        # 6 + 7 + 8 + 12: Money alarm, secrets in output, command/env check, code commit != GITHUB_SHA
        def bot_alarm_and_leak(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            seen_cmds.append(list(cmd))
            seen_envs.append(dict(env))
            out.write_text(
                "Question title: Will widget ship?\n"
                f"key={self.base_env['GEMINI_API_KEY']}\n"
                f"hb={self.base_env['HEARTBEAT_CYCLE_SECRET']}\n",
                encoding="utf-8",
            )
            _write_event(
                self.work,
                "money_alarm",
                t0 + timedelta(seconds=1),
                {"model": "openrouter/google/gemma-4-31b-it:free", "usd": 0.002},
            )
            _write_event(self.work, "run_finished", t0 + timedelta(seconds=2), {"log_failures": 0})
            return 1

        rc6 = run_cycle(
            self.work,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_alarm_and_leak,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _slug: [_ok_state(1)],
            signal=lambda url: (sigs6.append(url), True)[1],
            echo=lines6.append,
        )
        self.assertEqual(rc6, 1)
        self.assertTrue((self.work / "STOPPED").exists())
        self.assertNotIn(self.base_env["HEARTBEAT_COVERAGE_SECRET"], sigs6)
        self.assertIn(self.base_env["HEARTBEAT_COVERAGE_SECRET"] + "/fail", sigs6)

        # Check 8: command & stripped env (now --mode tournament)
        self.assertIn("--mode", seen_cmds[0])
        self.assertIn("tournament", seen_cmds[0])
        self.assertIn("--log-dir", seen_cmds[0])
        self.assertIn(str(self.work / "forecast_log"), seen_cmds[0])
        self.assertFalse(any("main.py" in part for part in seen_cmds[0]))
        self.assertNotIn("HEARTBEAT_CYCLE_SECRET", seen_envs[0])
        self.assertNotIn("HEARTBEAT_COVERAGE_SECRET", seen_envs[0])

        # Check 7: title in report, secrets in NO file of repo, none of the three in public output
        report_file = (
            self.work / "reports" / t0.strftime("%Y-%m-%d") / f"{t0.strftime('%H%M%S')}.txt"
        )
        report_text = report_file.read_text(encoding="utf-8")
        self.assertIn("Question title: Will widget ship?", report_text)
        for p in self.work.rglob("*"):
            if p.is_file() and ".git" not in p.parts:
                body = p.read_text(encoding="utf-8", errors="replace")
                self.assertNotIn(self.base_env["GEMINI_API_KEY"], body)
                self.assertNotIn(self.base_env["HEARTBEAT_CYCLE_SECRET"], body)
        pub_out = "\n".join(lines6)
        self.assertNotIn("Will widget ship?", pub_out)
        self.assertNotIn(self.base_env["GEMINI_API_KEY"], pub_out)
        self.assertNotIn(self.base_env["HEARTBEAT_CYCLE_SECRET"], pub_out)

        # Check 12: report shows real code commit, not GITHUB_SHA ("0"*40)
        real_head = _git(
            ["rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], env=self.base_env
        ).stdout.strip()
        self.assertIn(f"code_commit: {real_head}", report_text)
        self.assertNotIn("0" * 40, report_text)

        # 6b: Next cycle after STOPPED -> bot not started, cycle sent, returns 0
        t1 = t0 + timedelta(minutes=20)
        bot_again = {"n": 0}
        lines6b: list[str] = []
        sigs6b: list[str] = []
        rc6b = run_cycle(
            self.work,
            limit=2,
            environ=self.base_env,
            now=lambda: t1,
            run_bot=lambda c, o, e: (bot_again.__setitem__("n", bot_again["n"] + 1), 0)[1],
            load=_default_target,
            check=_empty_check,
            fetch=lambda _slug: [_ok_state(1)],
            signal=lambda url: (sigs6b.append(url), True)[1],
            echo=lines6b.append,
        )
        self.assertEqual(rc6b, 0)
        self.assertEqual(bot_again["n"], 0)
        self.assertEqual(lines6b, ["bot: stopped | log: saved | coverage: ok | signals: cycle"])
        self.assertEqual(sigs6b, [self.base_env["HEARTBEAT_CYCLE_SECRET"]])

        # 9: Second cycle kept started_at.txt; broken started_at.txt stays as-is and gives unknown
        self.assertEqual(
            (self.work / "started_at.txt").read_text(encoding="utf-8").strip(), t0.isoformat()
        )
        (self.work / "started_at.txt").write_text("not-a-timestamp\n", encoding="utf-8")
        t2 = t1 + timedelta(minutes=20)
        lines9: list[str] = []
        rc9 = run_cycle(
            self.work,
            limit=2,
            environ=self.base_env,
            now=lambda: t2,
            run_bot=lambda c, o, e: 0,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _slug: [_ok_state(1)],
            signal=lambda _u: True,
            echo=lines9.append,
        )
        self.assertEqual(rc9, 1)
        self.assertIn("coverage: unknown", lines9[0])
        self.assertEqual(
            (self.work / "started_at.txt").read_text(encoding="utf-8"), "not-a-timestamp\n"
        )

        # 10: Unexpected error -> one line, no traceback, returns 1
        lines10: list[str] = []
        rc10 = run_cycle(
            self.work,
            limit=2,
            environ=self.base_env,
            now=lambda: (_ for _ in ()).throw(RuntimeError("secret-crash")),
            run_bot=lambda c, o, e: 0,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _slug: [_ok_state(1)],
            signal=lambda _u: True,
            echo=lines10.append,
        )
        self.assertEqual(rc10, 1)
        self.assertEqual(len(lines10), 1)
        self.assertTrue(lines10[0].startswith("cycle failed: "))
        self.assertIn("RuntimeError", lines10[0])
        self.assertNotIn("secret-crash", lines10[0])
        self.assertNotIn("Traceback", lines10[0])

    def test_u2_u3_u4_u5_u6_u7_u8_u9_u10_target_urgent_and_error_saving(self) -> None:
        t0 = _dt("2027-01-10T12:00:00Z")
        cov_url = self.base_env["HEARTBEAT_COVERAGE_SECRET"]
        cov_fail = cov_url + "/fail"
        cycle_url = self.base_env["HEARTBEAT_CYCLE_SECRET"]

        def _bot_clean(work: Path, at: datetime) -> Any:
            def _fn(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
                _write_event(work, "run_finished", at + timedelta(seconds=1), {"log_failures": 0})
                return 0

            return _fn

        # U2: closing_soon not empty -> /fail called, plain cov_url not called, exit 0
        _, work_u2 = self._make_repo("u2")
        (work_u2 / "started_at.txt").write_text("2027-01-09T00:00:00+00:00\n", encoding="utf-8")
        lines_u2: list[str] = []
        sigs_u2: list[str] = []
        rc_u2 = run_cycle(
            work_u2,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=_bot_clean(work_u2, t0),
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [
                _ok_state(
                    50,
                    waiting=True,
                    open_time="2027-01-10T11:25:00Z",
                    close_time="2027-01-10T13:10:00Z",
                )
            ],
            signal=lambda url: (sigs_u2.append(url), True)[1],
            echo=lines_u2.append,
        )
        self.assertEqual(rc_u2, 0)
        self.assertEqual(sigs_u2, [cycle_url, cov_fail])
        self.assertNotIn(cov_url, sigs_u2)
        self.assertEqual(
            lines_u2, ["bot: 0 | log: saved | coverage: ok | signals: cycle, coverage failed"]
        )

        # U3: note only (between rounds) -> same as U1 (both normal signals, exit 0)
        _, work_u3 = self._make_repo("u3")
        sigs_u3: list[str] = []
        rc_u3 = run_cycle(
            work_u3,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=_bot_clean(work_u3, t0),
            load=lambda: Target(("minibench",), True),
            check=lambda _t: TargetCheck(
                problems=(),
                notes=("tournament 'minibench': between rounds",),
                not_started=frozenset(),
            ),
            fetch=lambda _s: [_ok_state(1)],
            signal=lambda url: (sigs_u3.append(url), True)[1],
            echo=lambda _: None,
        )
        self.assertEqual(rc_u3, 0)
        self.assertEqual(sigs_u3, [cycle_url, cov_url])

        # U4: problem (ended season) -> bot still runs, /fail called, exit 0
        _, work_u4 = self._make_repo("u4")
        ran_u4 = {"n": 0}
        sigs_u4: list[str] = []

        def bot_u4(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            ran_u4["n"] += 1
            _write_event(work_u4, "run_finished", t0 + timedelta(seconds=1), {"log_failures": 0})
            return 0

        rc_u4 = run_cycle(
            work_u4,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_u4,
            load=_default_target,
            check=lambda _t: TargetCheck(
                problems=("tournament 'fall-futureeval-2026': ended",),
                notes=(),
                not_started=frozenset(),
            ),
            fetch=lambda _s: [_ok_state(1)],
            signal=lambda url: (sigs_u4.append(url), True)[1],
            echo=lambda _: None,
        )
        self.assertEqual(rc_u4, 0)
        self.assertEqual(ran_u4["n"], 1)
        self.assertEqual(sigs_u4, [cycle_url, cov_fail])

        # U5: invalid target file -> bot/check/fetch not called, /fail sent, exact line, exit 1
        _, work_u5 = self._make_repo("u5")
        lines_u5: list[str] = []
        sigs_u5: list[str] = []
        rc_u5 = run_cycle(
            work_u5,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=lambda *a: (_ for _ in ()).throw(AssertionError("bot must not run")),
            load=lambda: (_ for _ in ()).throw(TargetError("tournaments empty")),
            check=lambda _t: (_ for _ in ()).throw(AssertionError("check must not run")),
            fetch=lambda _s: (_ for _ in ()).throw(AssertionError("fetch must not run")),
            signal=lambda url: (sigs_u5.append(url), True)[1],
            echo=lines_u5.append,
        )
        self.assertEqual(rc_u5, 1)
        self.assertEqual(sigs_u5, [cov_fail])
        self.assertEqual(
            lines_u5,
            ["bot: not started | log: saved | coverage: unknown | signals: coverage failed"],
        )

        # U6: run_finished with log_failures = 1 -> no cycle signal, exit 1
        _, work_u6 = self._make_repo("u6")
        sigs_u6: list[str] = []

        def bot_u6(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            _write_event(work_u6, "run_finished", t0 + timedelta(seconds=1), {"log_failures": 1})
            return 0

        rc_u6 = run_cycle(
            work_u6,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_u6,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [_ok_state(1)],
            signal=lambda url: (sigs_u6.append(url), True)[1],
            echo=lambda _: None,
        )
        self.assertEqual(rc_u6, 1)
        self.assertNotIn(cycle_url, sigs_u6)

        # U7: comment refused in this cycle -> /fail; refused in earlier cycle -> normal signal
        _, work_u7 = self._make_repo("u7")
        pending_u7 = PendingComments(work_u7 / "forecast_log")

        def bot_u7_refuses(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            pending_u7.refuse(
                PendingComment(901, 1901, "txt", t0), "HTTP 403", now=t0 + timedelta(seconds=2)
            )
            _write_event(work_u7, "run_finished", t0 + timedelta(seconds=3), {"log_failures": 0})
            return 0

        sigs_u7a: list[str] = []
        rc_u7a = run_cycle(
            work_u7,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_u7_refuses,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [_ok_state(1)],
            signal=lambda url: (sigs_u7a.append(url), True)[1],
            echo=lambda _: None,
        )
        self.assertEqual(rc_u7a, 0)
        self.assertEqual(sigs_u7a, [cycle_url, cov_fail])

        # Next cycle 20 min later: earlier refusal does NOT re-trigger /fail
        t_u7b = t0 + timedelta(minutes=20)
        sigs_u7b: list[str] = []
        rc_u7b = run_cycle(
            work_u7,
            limit=2,
            environ=self.base_env,
            now=lambda: t_u7b,
            run_bot=_bot_clean(work_u7, t_u7b),
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [_ok_state(1)],
            signal=lambda url: (sigs_u7b.append(url), True)[1],
            echo=lambda _: None,
        )
        self.assertEqual(rc_u7b, 0)
        self.assertEqual(sigs_u7b, [cycle_url, cov_url])

        # U8: run_bot raises RuntimeError -> log repo is still saved (commit in bare), exit 1
        bare_u8, work_u8 = self._make_repo("u8")
        commits_before = _git(
            ["rev-list", "--count", "HEAD"], cwd=bare_u8, env=self.base_env
        ).stdout.strip()

        def bot_crashes(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            _write_event(work_u8, "run_started", t0, {"question_ids": [1]})
            raise RuntimeError("unexpected crash")

        rc_u8 = run_cycle(
            work_u8,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_crashes,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [_ok_state(1)],
            signal=lambda _u: True,
            echo=lambda _: None,
        )
        self.assertEqual(rc_u8, 1)
        commits_after = _git(
            ["rev-list", "--count", "HEAD"], cwd=bare_u8, env=self.base_env
        ).stdout.strip()
        self.assertGreater(int(commits_after), int(commits_before))

        # U9: second tournament raises NoPosts: in not_started -> ok; not in not_started -> unknown, exit 1
        two_t = Target(("t-one", "t-two"), False)

        def fetch_u9(slug: str) -> list[QuestionState]:
            if slug == "t-two":
                raise NoPosts("empty")
            return [_ok_state(1)]

        _, work_u9a = self._make_repo("u9a")
        sigs_u9a: list[str] = []
        rc_u9a = run_cycle(
            work_u9a,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=_bot_clean(work_u9a, t0),
            load=lambda: two_t,
            check=lambda _t: TargetCheck(problems=(), notes=(), not_started=frozenset({"t-two"})),
            fetch=fetch_u9,
            signal=lambda url: (sigs_u9a.append(url), True)[1],
            echo=lambda _: None,
        )
        self.assertEqual(rc_u9a, 0)
        self.assertEqual(sigs_u9a, [cycle_url, cov_url])

        _, work_u9b = self._make_repo("u9b")
        lines_u9b: list[str] = []
        rc_u9b = run_cycle(
            work_u9b,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=_bot_clean(work_u9b, t0),
            load=lambda: two_t,
            check=_empty_check,
            fetch=fetch_u9,
            signal=lambda _u: True,
            echo=lines_u9b.append,
        )
        self.assertEqual(rc_u9b, 1)
        self.assertIn("coverage: unknown", lines_u9b[0])

        # U10: second tournament raises RuntimeError, first has closing_soon -> /fail sent
        _, work_u10 = self._make_repo("u10")
        (work_u10 / "started_at.txt").write_text("2027-01-09T00:00:00+00:00\n", encoding="utf-8")
        sigs_u10: list[str] = []

        def fetch_u10(slug: str) -> list[QuestionState]:
            if slug == "t-two":
                raise RuntimeError("boom")
            return [
                _ok_state(
                    77,
                    waiting=True,
                    open_time="2027-01-10T11:25:00Z",
                    close_time="2027-01-10T13:10:00Z",
                )
            ]

        rc_u10 = run_cycle(
            work_u10,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=_bot_clean(work_u10, t0),
            load=lambda: two_t,
            check=_empty_check,
            fetch=fetch_u10,
            signal=lambda url: (sigs_u10.append(url), True)[1],
            echo=lambda _: None,
        )
        self.assertIn(cov_fail, sigs_u10)
        self.assertNotIn(cov_url, sigs_u10)
        self.assertEqual(rc_u10, 1)

        # Missed 1 hour ago, nothing closing_soon -> /fail called, plain not called, report names missed
        _, work_missed = self._make_repo("missed_only")
        (work_missed / "started_at.txt").write_text("2027-01-09T00:00:00+00:00\n", encoding="utf-8")
        sigs_missed: list[str] = []
        rc_missed = run_cycle(
            work_missed,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=_bot_clean(work_missed, t0),
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [
                _ok_state(
                    88,
                    waiting=True,
                    open_time="2027-01-10T08:00:00Z",
                    close_time="2027-01-10T11:00:00Z",
                )
            ],
            signal=lambda url: (sigs_missed.append(url), True)[1],
            echo=lambda _: None,
        )
        self.assertEqual(rc_missed, 0)
        self.assertEqual(sigs_missed, [cycle_url, cov_fail])
        self.assertNotIn(cov_url, sigs_missed)
        rep_missed = (
            work_missed / "reports" / t0.strftime("%Y-%m-%d") / f"{t0.strftime('%H%M%S')}.txt"
        ).read_text(encoding="utf-8")
        self.assertIn("missed: 88", rep_missed)

    def test_r2_and_r4_withholding_coverage_and_24h_urgent_alarm(self) -> None:
        from ops.unattended import _default_profile_withholds

        t0 = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
        cycle_url = self.base_env["HEARTBEAT_CYCLE_SECRET"]
        cov_url = self.base_env["HEARTBEAT_COVERAGE_SECRET"]
        cov_fail = cov_url + "/fail"

        def _write_release(
            work: Path,
            qid: int,
            at: datetime,
            *,
            action: str = "withhold",
            reason: str = "price_far",
        ) -> None:
            _write_event(
                work,
                "release_decision",
                at,
                {"publish": True, "action": action, "reason": reason},
                question_id=qid,
            )

        def _bot_clean(work: Path, at: datetime) -> Any:
            def _run(_cmd: Sequence[str], _out: Path, _env: Mapping[str, str]) -> int:
                _write_event(work, "run_finished", at + timedelta(seconds=1), {"log_failures": 0})
                return 0

            return _run

        # R2: withheld question open 2h, closes in 20m -> ok when withholding_on=True,
        # waiting + closing_soon (/fail) when withholding_on=False
        _, work_r2 = self._make_repo("r2_withhold")
        (work_r2 / "started_at.txt").write_text("2027-01-09T00:00:00+00:00\n", encoding="utf-8")
        _write_release(work_r2, 501, t0 - timedelta(hours=1))
        state_501 = _ok_state(
            501,
            waiting=True,
            open_time="2027-01-10T10:00:00Z",
            close_time="2027-01-10T12:20:00Z",
        )
        sigs_on: list[str] = []
        rc_on = run_cycle(
            work_r2,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=_bot_clean(work_r2, t0),
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [state_501],
            signal=lambda url: (sigs_on.append(url), True)[1],
            withholding_on=lambda: True,
            echo=lambda _: None,
        )
        self.assertEqual(rc_on, 0)
        self.assertEqual(sigs_on, [cycle_url, cov_url])

        sigs_off: list[str] = []
        t_r2b = t0 + timedelta(minutes=1)
        rc_off = run_cycle(
            work_r2,
            limit=2,
            environ=self.base_env,
            now=lambda: t_r2b,
            run_bot=_bot_clean(work_r2, t_r2b),
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [state_501],
            signal=lambda url: (sigs_off.append(url), True)[1],
            withholding_on=lambda: False,
            echo=lambda _: None,
        )
        self.assertEqual(rc_off, 0)
        self.assertEqual(sigs_off, [cycle_url, cov_fail])

        # R4 part 1: withheld 23h, 5h, and 0h ago (last in this cycle) -> /fail
        _, work_r4a = self._make_repo("r4a")
        (work_r4a / "started_at.txt").write_text("2027-01-09T00:00:00+00:00\n", encoding="utf-8")
        _write_release(work_r4a, 601, t0 - timedelta(hours=23))
        _write_release(work_r4a, 602, t0 - timedelta(hours=5))

        def bot_withholds_603(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            _write_release(work_r4a, 603, t0)
            _write_event(work_r4a, "run_finished", t0 + timedelta(seconds=1), {"log_failures": 0})
            return 0

        sigs_r4a: list[str] = []
        rc_r4a = run_cycle(
            work_r4a,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_withholds_603,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [_ok_state(1)],
            signal=lambda url: (sigs_r4a.append(url), True)[1],
            withholding_on=lambda: True,
            echo=lambda _: None,
        )
        self.assertEqual(rc_r4a, 0)
        self.assertEqual(sigs_r4a, [cycle_url, cov_fail])
        rep_r4a = (
            work_r4a / "reports" / t0.strftime("%Y-%m-%d") / f"{t0.strftime('%H%M%S')}.txt"
        ).read_text(encoding="utf-8")
        self.assertIn("withheld too often: 3 in 24 hours (601, 602, 603)", rep_r4a)

        # R4 part 2: next cycle with nothing new -> normal signal
        t_next = t0 + timedelta(minutes=20)
        sigs_r4b: list[str] = []
        rc_r4b = run_cycle(
            work_r4a,
            limit=2,
            environ=self.base_env,
            now=lambda: t_next,
            run_bot=_bot_clean(work_r4a, t_next),
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [_ok_state(1)],
            signal=lambda url: (sigs_r4b.append(url), True)[1],
            withholding_on=lambda: True,
            echo=lambda _: None,
        )
        self.assertEqual(rc_r4b, 0)
        self.assertEqual(sigs_r4b, [cycle_url, cov_url])

        # R4 part 3: one exactly 24h ago instead of 23h -> only 2 in window -> normal signal
        _, work_r4c = self._make_repo("r4c")
        (work_r4c / "started_at.txt").write_text("2027-01-09T00:00:00+00:00\n", encoding="utf-8")
        _write_release(work_r4c, 701, t0 - timedelta(hours=24))
        _write_release(work_r4c, 702, t0 - timedelta(hours=5))

        def bot_withholds_703(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            _write_release(work_r4c, 703, t0)
            _write_event(work_r4c, "run_finished", t0 + timedelta(seconds=1), {"log_failures": 0})
            return 0

        sigs_r4c: list[str] = []
        rc_r4c = run_cycle(
            work_r4c,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_withholds_703,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [_ok_state(1)],
            signal=lambda url: (sigs_r4c.append(url), True)[1],
            withholding_on=lambda: True,
            echo=lambda _: None,
        )
        self.assertEqual(rc_r4c, 0)
        self.assertEqual(sigs_r4c, [cycle_url, cov_url])

        # limit_reached in this cycle -> /fail and report names cause
        _, work_lim = self._make_repo("r4_limit")
        (work_lim / "started_at.txt").write_text("2027-01-09T00:00:00+00:00\n", encoding="utf-8")

        def bot_hits_limit(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            _write_release(work_lim, 801, t0, action="send", reason="limit_reached")
            _write_event(work_lim, "run_finished", t0 + timedelta(seconds=1), {"log_failures": 0})
            return 0

        sigs_lim: list[str] = []
        rc_lim = run_cycle(
            work_lim,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_hits_limit,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [_ok_state(1)],
            signal=lambda url: (sigs_lim.append(url), True)[1],
            withholding_on=lambda: True,
            echo=lambda _: None,
        )
        self.assertEqual(rc_lim, 0)
        self.assertEqual(sigs_lim, [cycle_url, cov_fail])
        rep_lim = (
            work_lim / "reports" / t0.strftime("%Y-%m-%d") / f"{t0.strftime('%H%M%S')}.txt"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "far from a price but sent, limit of withheld questions reached: 801", rep_lim
        )

        # Unreadable profile file counts as withholding off
        self.assertFalse(_default_profile_withholds(self.tmp / "missing_profiles.toml"))

    def test_finding_3a_3b_default_profile_withholds_and_main_wiring(self) -> None:
        from unittest.mock import patch

        import ops.unattended as unattended_mod
        from ops.unattended import _default_profile_withholds

        repo_root = Path(__file__).resolve().parents[2]
        real_profiles = repo_root / "bot_profiles.toml"

        from tests.bot_runtime.test_profiles import write_profiles_with_default

        # S3 / 3a: real file (agent-free-careful default) -> True; baseline-noresearch copy -> False
        self.assertTrue(_default_profile_withholds(real_profiles))
        base_path = write_profiles_with_default(
            self.tmp / "baseline_default.toml", "baseline-noresearch"
        )
        self.assertFalse(_default_profile_withholds(base_path))
        careful_path = write_profiles_with_default(
            self.tmp / "careful_default.toml", "agent-free-careful"
        )
        self.assertTrue(_default_profile_withholds(careful_path))
        self.assertFalse(_default_profile_withholds(self.tmp / "nonexistent.toml"))

        # 3b: ops.unattended.main passes withholding_on=_default_profile_withholds to run_cycle
        captured: dict[str, Any] = {}

        def _fake_run_cycle(*args: Any, **kwargs: Any) -> int:
            captured["args"] = args
            captured["kwargs"] = kwargs
            return 0

        with (
            patch.object(unattended_mod.dotenv, "load_dotenv"),
            patch.object(unattended_mod, "run_cycle", side_effect=_fake_run_cycle),
        ):
            rc = unattended_mod.main(["--log-repo", str(self.work)])
        self.assertEqual(rc, 0)
        self.assertIn("withholding_on", captured["kwargs"])
        self.assertIs(captured["kwargs"]["withholding_on"], _default_profile_withholds)

    def test_u1_rehearsal_given_up_triggers_urgent_only_in_same_cycle(self) -> None:
        t0 = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
        cycle_url = self.base_env["HEARTBEAT_CYCLE_SECRET"]
        cov_url = self.base_env["HEARTBEAT_COVERAGE_SECRET"]
        cov_fail = cov_url + "/fail"

        _, work_u1 = self._make_repo("u1_rehearsal")
        (work_u1 / "started_at.txt").write_text("2027-01-09T00:00:00+00:00\n", encoding="utf-8")

        def bot_gives_up(_cmd: Sequence[str], _out: Path, _env: Mapping[str, str]) -> int:
            _write_event(work_u1, "rehearsal_given_up", t0, {"question_ids": [43326]})
            _write_event(work_u1, "run_finished", t0 + timedelta(seconds=1), {"log_failures": 0})
            return 0

        sigs_now: list[str] = []
        rc_now = run_cycle(
            work_u1,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_gives_up,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [_ok_state(1)],
            signal=lambda url: (sigs_now.append(url), True)[1],
            echo=lambda _: None,
        )
        self.assertEqual(rc_now, 0)
        self.assertEqual(sigs_now, [cycle_url, cov_fail])
        rep_now = (
            work_u1 / "reports" / t0.strftime("%Y-%m-%d") / f"{t0.strftime('%H%M%S')}.txt"
        ).read_text(encoding="utf-8")
        self.assertIn("rehearsal: given up after 3 tries: 43326", rep_now)

        # Next cycle 20 min later: previous cycle's rehearsal_given_up does not trigger /fail
        t_next = t0 + timedelta(minutes=20)

        def bot_clean(_cmd: Sequence[str], _out: Path, _env: Mapping[str, str]) -> int:
            _write_event(
                work_u1, "run_finished", t_next + timedelta(seconds=1), {"log_failures": 0}
            )
            return 0

        sigs_next: list[str] = []
        rc_next = run_cycle(
            work_u1,
            limit=2,
            environ=self.base_env,
            now=lambda: t_next,
            run_bot=bot_clean,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [_ok_state(1)],
            signal=lambda url: (sigs_next.append(url), True)[1],
            echo=lambda _: None,
        )
        self.assertEqual(rc_next, 0)
        self.assertEqual(sigs_next, [cycle_url, cov_url])

    def test_spending_events_are_urgent_but_do_not_stop_the_bot(self) -> None:
        t0 = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
        _, work = self._make_repo("spending")
        (work / "started_at.txt").write_text("2027-01-09T00:00:00+00:00\n", encoding="utf-8")
        text = "the money cap of this day is used up"

        def bot_stops(_cmd: Sequence[str], _out: Path, _env: Mapping[str, str]) -> int:
            old = t0 - timedelta(minutes=20)
            _write_event(work, "spending_stopped", old, {"cap": "run", "text": "old"})
            for qid in (43327, 43326):
                data = {"stage": "call", "cap": "day", "text": text}
                _write_event(work, "spending_stopped", t0, data, question_id=qid)
            refused = {"model": "openrouter/z-ai/glm-5.3", "http_status": 404}
            _write_event(work, "paid_model_refused", t0, refused, question_id=43326)
            _write_event(work, "run_finished", t0 + timedelta(seconds=1), {"log_failures": 0})
            return 1

        signals: list[str] = []
        run_cycle(
            work,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_stops,
            load=_default_target,
            check=_empty_check,
            fetch=lambda _s: [_ok_state(1)],
            signal=lambda url: (signals.append(url), True)[1],
            echo=lambda _: None,
        )
        self.assertIn(self.base_env["HEARTBEAT_COVERAGE_SECRET"] + "/fail", signals)
        self.assertFalse((work / "STOPPED").exists())
        report = (
            work / "reports" / t0.strftime("%Y-%m-%d") / f"{t0.strftime('%H%M%S')}.txt"
        ).read_text(encoding="utf-8")
        self.assertEqual(report.count("spending stopped:"), 1)
        self.assertIn(f"spending stopped: day, {text}, questions 43326, 43327", report)
        self.assertIn("paid model refused: openrouter/z-ai/glm-5.3, HTTP 404", report)

    def test_case_11_run_bot_process_interrupts_at_limit_and_keeps_last_line(self) -> None:
        child = (
            "import signal, sys, time\n"
            "def on_int(sig, frame):\n"
            "    print('CLEAN_FINAL_RECORD', flush=True)\n"
            "    sys.exit(0)\n"
            "signal.signal(signal.SIGINT, on_int)\n"
            "print('STARTED', flush=True)\n"
            "while True:\n"
            "    time.sleep(0.1)\n"
        )
        out_path = self.tmp / "child_out.txt"
        rc = run_bot_process(
            [sys.executable, "-c", child],
            out_path,
            self.base_env,
            limit_s=1.0,
            grace_s=5.0,
        )
        self.assertIsNone(rc)
        content = out_path.read_text(encoding="utf-8")
        self.assertIn("STARTED", content)
        self.assertIn("CLEAN_FINAL_RECORD", content)


if __name__ == "__main__":
    unittest.main()
