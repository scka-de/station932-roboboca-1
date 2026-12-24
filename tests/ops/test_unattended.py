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

from evaluation.coverage import QuestionState
from forecast_log.records import SCHEMA_VERSION, LogEvent
from forecast_log.store import ForecastLogStore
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


def _ok_state(qid: int = 1, *, waiting: bool = False) -> QuestionState:
    return QuestionState(
        question_id=qid,
        post_id=qid + 1000,
        open_time=_dt("2027-01-10T10:00:00Z"),
        close_time=_dt("2027-01-11T12:00:00Z"),
        forecasts=0 if waiting else 1,
        conditional=False,
    )


def _write_event(log_repo: Path, event: str, at: datetime, data: dict[str, Any]) -> None:
    store = ForecastLogStore(log_repo / "forecast_log")
    store.append_event(
        LogEvent(
            schema_version=SCHEMA_VERSION,
            event=event,
            run_id="run-1",
            at=at.isoformat(),
            question_id=None,
            data=data,
        )
    )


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

        # 1. All well -> neutral author, both signals, returns 0, exact public line
        lines: list[str] = []
        signals: list[str] = []

        def bot_ok(cmd: Sequence[str], out: Path, env: Mapping[str, str]) -> int:
            out.write_text("Forecast ok\n", encoding="utf-8")
            _write_event(self.work, "run_finished", t0 + timedelta(seconds=1), {"log_failures": 0})
            return 0

        rc = run_cycle(
            self.work,
            limit=2,
            environ=self.base_env,
            now=lambda: t0,
            run_bot=bot_ok,
            fetch=lambda: [_ok_state(1)],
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
        author = _git(
            ["log", "-1", "--format=%an <%ae>"], cwd=self.bare, env=self.base_env
        ).stdout.strip()
        self.assertEqual(author, "forecast-bot <forecast-bot@users.noreply.github.com>")

        # 2. Bot 1 with run_finished, coverage attention -> only cycle, returns 0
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
            fetch=lambda: [_ok_state(2, waiting=True)],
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
                fetch=lambda: [_ok_state(1)],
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
            fetch=lambda: (_ for _ in ()).throw(RuntimeError("api down")),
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
            fetch=lambda: [_ok_state(1)],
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
            fetch=lambda: [_ok_state(1)],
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
            fetch=lambda: [_ok_state(1)],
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
            fetch=lambda: [_ok_state(1)],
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
            fetch=lambda: [_ok_state(1)],
            signal=lambda url: (sigs6.append(url), True)[1],
            echo=lines6.append,
        )
        self.assertEqual(rc6, 1)
        self.assertTrue((self.work / "STOPPED").exists())
        self.assertNotIn(self.base_env["HEARTBEAT_COVERAGE_SECRET"], sigs6)

        # Check 8: command & stripped env
        self.assertIn("--mode", seen_cmds[0])
        self.assertIn("test_questions", seen_cmds[0])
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
            fetch=lambda: [_ok_state(1)],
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
            fetch=lambda: [_ok_state(1)],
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
            fetch=lambda: [_ok_state(1)],
            signal=lambda _u: True,
            echo=lines10.append,
        )
        self.assertEqual(rc10, 1)
        self.assertEqual(len(lines10), 1)
        self.assertTrue(lines10[0].startswith("cycle failed: "))
        self.assertIn("RuntimeError", lines10[0])
        self.assertNotIn("secret-crash", lines10[0])
        self.assertNotIn("Traceback", lines10[0])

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
