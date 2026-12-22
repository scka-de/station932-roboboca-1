from __future__ import annotations

import fcntl
import io
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from forecasting_tools.data_models.questions import BinaryQuestion

import run_bot


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


class TestRunBotCli(unittest.TestCase):
    def setUp(self) -> None:
        self._c1 = patch.object(socket.socket, "connect", _block_network)
        self._c2 = patch.object(socket.socket, "connect_ex", _block_network)
        self._c1.start()
        self._c2.start()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.log_dir = self.tmp_path / "log"
        self.lock_path = self.tmp_path / "run_bot.lock"
        self.valid_env = {
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "METACULUS_TOKEN": "fake-metaculus-token-987654321",
            "GEMINI_API_KEY": "fake-gemini-secret-123456789",
            "OPENROUTER_API_KEY": "fake-openrouter-secret-111222333",
        }

    def tearDown(self) -> None:
        self._tmpdir.cleanup()
        self._c2.stop()
        self._c1.stop()

    def test_bad_arguments_exit_2_without_network(self) -> None:
        for argv in (
            [],
            ["--mode", "tournament"],
            ["--mode", "question", "--url", "https://www.metaculus.com/questions/1/", "--publish"],
            ["--mode", "question"],
        ):
            with self.subTest(argv=argv):
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = run_bot.main(
                        argv,
                        log_dir=self.log_dir,
                        lock_path=self.lock_path,
                        load_dotenv_file=False,
                    )
                self.assertEqual(code, 2)

    def test_bad_model_policy_exits_2_before_any_call(self) -> None:
        bad_models = {
            "default": ("openrouter/openai/gpt-4o",),
            "parser": ("gemini/gemma-4-26b-a4b-it",),
            "summarizer": ("gemini/gemma-4-26b-a4b-it",),
            "researcher": ("asknews/news-summaries",),
        }
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.valid_env, clear=True),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = run_bot.main(
                ["--mode", "test_questions"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                model_map=bad_models,
                load_dotenv_file=False,
            )
        self.assertEqual(code, 2)
        self.assertIn("openrouter/openai/gpt-4o", err.getvalue())
        self.assertIn("asknews/news-summaries", err.getvalue())

    def test_second_run_while_locked_exits_3(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as holder:
            fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                out, err = io.StringIO(), io.StringIO()
                with (
                    patch.dict(os.environ, self.valid_env, clear=True),
                    redirect_stdout(out),
                    redirect_stderr(err),
                ):
                    code = run_bot.main(
                        ["--mode", "test_questions"],
                        log_dir=self.log_dir,
                        lock_path=self.lock_path,
                        load_dotenv_file=False,
                    )
                self.assertEqual(code, 3)
            finally:
                fcntl.flock(holder.fileno(), fcntl.LOCK_UN)

    def test_secret_in_exception_is_redacted_from_stdout_and_stderr(self) -> None:
        secret = self.valid_env["GEMINI_API_KEY"]
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.valid_env, clear=True),
            patch(
                "bot_runtime.bot.build_bot",
                side_effect=RuntimeError(f"leaked url https://api.example?key={secret}"),
            ),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = run_bot.main(
                ["--mode", "test_questions"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code, 1)
        combined = out.getvalue() + err.getvalue()
        self.assertNotIn(secret, combined)
        self.assertIn("[REDACTED:GEMINI_API_KEY]", combined)

    def test_mode_question_refuses_non_testing_area_question(self) -> None:
        q_tourney = BinaryQuestion(
            question_text="Tournament Q?",
            id_of_question=801,
            id_of_post=901,
            tournament_slugs=["spring-futureeval-2027"],
            already_forecasted=False,
        )

        class _FakeBot:
            log_failures = 0
            last_run_id = None

            class _Client:
                @staticmethod
                def get_question_by_url(url: str) -> BinaryQuestion:
                    return q_tourney

            metaculus_client = _Client()

            async def forecast_questions(self, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("Should not forecast non-testing-area question")

        out, err = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.valid_env, clear=True),
            patch("bot_runtime.bot.build_bot", return_value=_FakeBot()),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = run_bot.main(
                ["--mode", "question", "--url", "https://www.metaculus.com/questions/901/"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code, 2)
        self.assertIn("bot-testing-area", err.getvalue())

    def test_subprocess_no_mode_and_tournament_exit_2_fast(self) -> None:
        for extra in ([], ["--mode", "tournament"]):
            proc = subprocess.run(
                [sys.executable, "run_bot.py", *extra],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)

    def test_summary_counts_failed_records_plus_missing_records(self) -> None:
        from forecast_log import ForecastLogStore, ForecastRecord, LogEvent
        from forecast_log.records import SCHEMA_VERSION
        from forecast_log.store import redact

        store = ForecastLogStore(self.log_dir)
        run_id = "run-summary-test"
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="run_started",
                run_id=run_id,
                at="2027-01-01T00:00:00+00:00",
                question_id=None,
                data={
                    "question_ids": [101, 102],
                    "skipped_question_ids": [],
                    "deferred_question_ids": [],
                },
            )
        )
        # Only 101 has a (failed) record; 102 failed without writing a record
        store.append_forecast(
            ForecastRecord(
                schema_version=SCHEMA_VERSION,
                record_id="rec-101",
                run_id=run_id,
                variant="baseline-noresearch",
                account="main",
                config_hash="0123456789ab",
                source_hash="fedcba987654",
                question_id=101,
                post_id=201,
                question_type="binary",
                question={"title": "Q101"},
                already_forecasted=False,
                started_at="2027-01-01T00:00:00+00:00",
                predicted_at=None,
                finished_at="2027-01-01T00:01:00+00:00",
                status="failed",
                error="RuntimeError: boom",
                research=[],
                members=[],
                members_configured=5,
                members_used=0,
                aggregation=None,
                payload=None,
                payload_problems=None,
                publish=False,
                submit_status="not_attempted",
                submitted_at=None,
                submit_error=None,
                comment_status="not_attempted",
                cost_usd=None,
                llm_calls=None,
            )
        )

        out = io.StringIO()
        with redirect_stdout(out):
            run_bot._print_summary(
                store=store,
                run_id=run_id,
                reports=[RuntimeError("boom"), RuntimeError("no record")],
                redact_fn=redact,
            )

        summary_text = out.getvalue()
        self.assertIn("attempted=2 failed=2", summary_text)
        self.assertIn("attempt_failure_rate=2/2 (100.0%)", summary_text)


if __name__ == "__main__":
    unittest.main()
