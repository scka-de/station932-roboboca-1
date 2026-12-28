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
from tests.bot_runtime.test_profiles import write_profiles_with_default


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


class TestRunBotCli(unittest.TestCase):
    def setUp(self) -> None:
        self._c1 = patch.object(socket.socket, "connect", _block_network)
        self._c2 = patch.object(socket.socket, "connect_ex", _block_network)
        self._c3 = patch.object(socket, "getaddrinfo", _block_network)
        self._c1.start()
        self._c2.start()
        self._c3.start()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.log_dir = self.tmp_path / "log"
        self.lock_path = self.tmp_path / "run_bot.lock"
        self.valid_env = {
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "METACULUS_TOKEN": "fake-metaculus-token-987654321",
            "GEMINI_API_KEY": "fake-gemini-secret-123456789",
            "OPENROUTER_API_KEY": "fake-openrouter-secret-111222333",
            "FRED_API_KEY": "fake-fred-secret-111222333",
            "TAVILY_API_KEY": "fake-tavily-secret-111222333",
        }
        # Calls without `profiles_path` get a copy with the free default, so they
        # stay valid whatever default profile the shipped file names.
        free_file = write_profiles_with_default(
            self.tmp_path / "free_default.toml", "agent-free-careful"
        )
        self._profiles = patch.dict(run_bot.main.__kwdefaults__, {"profiles_path": free_file})
        self._profiles.start()

    def tearDown(self) -> None:
        self._profiles.stop()
        self._tmpdir.cleanup()
        self._c3.stop()
        self._c2.stop()
        self._c1.stop()

    def test_bad_arguments_exit_2_without_network(self) -> None:
        for argv in (
            [],
            ["--mode", "tournament"],
            ["--mode", "question", "--url", "https://www.metaculus.com/questions/1/", "--publish"],
            ["--mode", "question"],
            ["--mode", "profiles", "--publish"],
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

    def test_mode_profiles_lists_all_profiles_with_engine_tools_and_key_status(
        self,
    ) -> None:
        env = {
            "GEMINI_API_KEY": "fake-gemini-secret-123456789",
            "OPENROUTER_API_KEY": "fake-openrouter-secret-111222333",
        }
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, env, clear=True),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = run_bot.main(
                ["--mode", "profiles"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("agent-free-careful [default]", text)
        self.assertIn("baseline-noresearch:", text)
        self.assertIn("engine: template", text)
        self.assertIn("agent-free:", text)
        self.assertIn("engine: agent", text)
        self.assertIn("tools: fred, open_page, web_search, calc", text)
        self.assertIn("missing tool key FRED_API_KEY", text)
        self.assertIn("missing tool key TAVILY_API_KEY", text)
        self.assertIn("no outage rounds", text)
        self.assertIn("agent-nemotron-methods:", text)
        self.assertIn("agent-nemotron-second:", text)
        self.assertIn("agent-free-early:", text)
        self.assertIn("agent-nemotron-early:", text)
        self.assertIn(" | early_answer: on", text)
        self.assertIn(" | low_confidence: withhold", text)
        self.assertEqual(text.count("status: ready"), 6)
        self.assertEqual(text.count("status: not runnable:"), 14)

        env_with_tools = {
            **env,
            "FRED_API_KEY": "fake-fred-12345",
            "TAVILY_API_KEY": "fake-tavily-12345",
        }
        out2, err2 = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, env_with_tools, clear=True),
            redirect_stdout(out2),
            redirect_stderr(err2),
        ):
            code2 = run_bot.main(
                ["--mode", "profiles"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code2, 0)
        self.assertEqual(out2.getvalue().count("status: ready"), 17)
        self.assertEqual(out2.getvalue().count("status: not runnable:"), 3)

    def test_unrunnable_and_invalid_profiles_exit_2_before_any_call(self) -> None:
        # Paid profile that is not approved and has no caps
        from tests.bot_runtime.test_profiles import write_locked_profiles

        locked_file = write_locked_profiles(self.tmp_path / "locked.toml")
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.valid_env, clear=True),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = run_bot.main(
                ["--mode", "test_questions", "--profile", "glm-53-flash-only"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                profiles_path=locked_file,
                load_dotenv_file=False,
            )
        self.assertEqual(code, 2)
        self.assertIn("not approved", err.getvalue())
        self.assertIn("paid models are locked", err.getvalue())

        # Bad TOML file exits 2
        bad_file = self.tmp_path / "bad.toml"
        bad_file.write_text("schema_version = 99\n", encoding="utf-8")
        out2, err2 = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.valid_env, clear=True),
            redirect_stdout(out2),
            redirect_stderr(err2),
        ):
            code2 = run_bot.main(
                ["--mode", "test_questions"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                profiles_path=bad_file,
                load_dotenv_file=False,
            )
        self.assertEqual(code2, 2)

    def test_publish_non_default_profile_exits_2_without_network(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.valid_env, clear=True),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = run_bot.main(
                ["--mode", "test_questions", "--publish", "--profile", "free-wide"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code, 2)
        self.assertIn("only the default profile may publish", err.getvalue())

        out2, err2 = io.StringIO(), io.StringIO()
        with (
            patch.dict(
                os.environ,
                {
                    **self.valid_env,
                    "FRED_API_KEY": "fake-fred-12345",
                    "TAVILY_API_KEY": "fake-tavily-12345",
                },
                clear=True,
            ),
            redirect_stdout(out2),
            redirect_stderr(err2),
        ):
            code2 = run_bot.main(
                ["--mode", "test_questions", "--profile", "agent-free", "--publish"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code2, 2)
        self.assertIn("only the default profile may publish", err2.getvalue())

        # S5: baseline-noresearch is no longer default, so --publish refuses with exit 2
        out3, err3 = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.valid_env, clear=True),
            redirect_stdout(out3),
            redirect_stderr(err3),
        ):
            code3 = run_bot.main(
                ["--mode", "test_questions", "--publish", "--profile", "baseline-noresearch"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code3, 2)
        self.assertIn("only the default profile may publish", err3.getvalue())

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
                ["--mode", "test_questions", "--profile", "baseline-noresearch"],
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
            money_alarms: tuple[Any, ...] = ()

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

    def test_money_alarm_exits_1_and_reports_in_summary(self) -> None:
        from forecast_log import ForecastLogStore, LogEvent
        from forecast_log.records import SCHEMA_VERSION

        store = ForecastLogStore(self.log_dir)

        class _AlarmBot:
            log_failures = 0
            last_run_id = "run-alarm"
            money_alarms = ({"model": "openrouter/google/gemma-4-31b-it:free", "usd": 0.002},)

            async def forecast_on_tournament(self, *args: Any, **kwargs: Any) -> list[Any]:
                store.append_event(
                    LogEvent(
                        schema_version=SCHEMA_VERSION,
                        event="run_started",
                        run_id="run-alarm",
                        at="2027-01-01T00:00:00+00:00",
                        question_id=None,
                        data={"question_ids": [101], "skipped_question_ids": []},
                    )
                )
                store.append_event(
                    LogEvent(
                        schema_version=SCHEMA_VERSION,
                        event="money_alarm",
                        run_id="run-alarm",
                        at="2027-01-01T00:00:05+00:00",
                        question_id=101,
                        data={
                            "model": "openrouter/google/gemma-4-31b-it:free",
                            "usd": 0.002,
                            "reason": "reported cost",
                        },
                    )
                )
                return ["ok-report"]

        out, err = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.valid_env, clear=True),
            patch("bot_runtime.bot.build_bot", return_value=_AlarmBot()),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = run_bot.main(
                ["--mode", "test_questions", "--profile", "baseline-noresearch"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code, 1)
        self.assertIn("profile=baseline-noresearch", out.getvalue())
        self.assertIn("money_alarms=1", out.getvalue())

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
                profile_name="baseline-noresearch",
                verbose=True,
            )

        summary_text = out.getvalue()
        self.assertIn("profile=baseline-noresearch", summary_text)
        self.assertIn("attempted=2 failed=2", summary_text)
        self.assertIn("attempt_failure_rate=2/2 (100.0%)", summary_text)
        self.assertIn("cost_usd=n/a money_alarms=0", summary_text)

    def test_fred_notice_printed_when_profile_uses_fred(self) -> None:
        class _FakeAgentBot:
            log_failures = 0
            last_run_id = None
            money_alarms: tuple[Any, ...] = ()

            async def forecast_on_tournament(self, *args: Any, **kwargs: Any) -> list[Any]:
                return []

        env = {
            **self.valid_env,
            "FRED_API_KEY": "fake-fred-12345",
            "TAVILY_API_KEY": "fake-tavily-12345",
        }
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, env, clear=True),
            patch("bot_runtime.bot.build_bot", return_value=_FakeAgentBot()),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = run_bot.main(
                ["--mode", "test_questions", "--profile", "agent-free"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code, 0)
        self.assertIn(
            "This product uses the FRED® API but is not endorsed or certified "
            "by the Federal Reserve Bank of St. Louis.",
            out.getvalue(),
        )

    def test_summary_prints_agent_lines_and_counts_no_evidence_and_forced(self) -> None:
        from forecast_log import ForecastLogStore, ForecastRecord, LogEvent
        from forecast_log.records import SCHEMA_VERSION
        from forecast_log.store import redact

        store = ForecastLogStore(self.log_dir)
        run_id = "run-agent-summary"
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
        for qid in (101, 102):
            store.append_forecast(
                ForecastRecord(
                    schema_version=SCHEMA_VERSION,
                    record_id=f"rec-{qid}",
                    run_id=run_id,
                    variant="agent-free",
                    account="main",
                    config_hash="0123456789ab",
                    source_hash="fedcba987654",
                    question_id=qid,
                    post_id=qid + 100,
                    question_type="binary",
                    question={"title": f"Q{qid}"},
                    already_forecasted=False,
                    started_at="2027-01-01T00:00:00+00:00",
                    predicted_at="2027-01-01T00:00:30+00:00",
                    finished_at="2027-01-01T00:00:35+00:00",
                    status="ok",
                    error=None,
                    research=[],
                    members=[],
                    members_configured=1,
                    members_used=1,
                    aggregation="single",
                    payload={"probability_yes": 0.5},
                    payload_problems=[],
                    publish=False,
                    submit_status="dry_run",
                    submitted_at=None,
                    submit_error=None,
                    comment_status="dry_run",
                    cost_usd=0.0,
                    llm_calls=None,
                )
            )
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="agent_finished",
                run_id=run_id,
                at="2027-01-01T00:00:30+00:00",
                question_id=101,
                data={
                    "agent_run": "aaaa1111",
                    "ok": True,
                    "error": None,
                    "steps": 7,
                    "bad_replies": 0,
                    "forced_by": None,
                    "searches": 2,
                    "pages": 3,
                    "outcomes": {"open_page": {"ok": 2, "refused": 1}, "web_search": {"ok": 2}},
                    "evidence": True,
                },
            )
        )
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="agent_finished",
                run_id=run_id,
                at="2027-01-01T00:00:35+00:00",
                question_id=102,
                data={
                    "agent_run": "bbbb2222",
                    "ok": True,
                    "error": None,
                    "steps": 12,
                    "bad_replies": 1,
                    "forced_by": "steps",
                    "searches": 1,
                    "pages": 1,
                    "outcomes": {"open_page": {"error": 1}, "web_search": {"error": 1}},
                    "evidence": False,
                },
            )
        )

        out = io.StringIO()
        with redirect_stdout(out):
            run_bot._print_summary(
                store=store,
                run_id=run_id,
                reports=["ok1", "ok2"],
                redact_fn=redact,
                profile_name="agent-free",
                verbose=True,
            )

        text = out.getvalue()
        self.assertIn(
            "agent: steps=7 searches=2 pages=3 failed_tools=1 bad_replies=0 forced_by=none evidence=yes",
            text,
        )
        self.assertIn(
            "agent: steps=12 searches=1 pages=1 failed_tools=2 bad_replies=1 forced_by=steps evidence=NO",
            text,
        )
        self.assertIn("Agent summary: runs=2 no_evidence=1 forced=1", text)

    def test_summary_shows_forecast_reasoning_totals_bad_answers_and_survives_display_errors(
        self,
    ) -> None:
        from forecast_log import (
            ForecastLogStore,
            ForecastRecord,
            LlmCall,
            LogEvent,
            MemberEntry,
        )
        from forecast_log.records import SCHEMA_VERSION
        from forecast_log.store import redact

        store = ForecastLogStore(self.log_dir)
        run_id = "run-display-test"
        secret = "fake-gemini-secret-123456789"
        split_secret = secret[:10] + "\u200b" + secret[10:]
        reasoning_sha = store.save_text(
            f"The builder confirmed the date.\nFORECAST (submitted): 99%\nLeak: {split_secret}"
        )

        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="run_started",
                run_id=run_id,
                at="2027-01-01T00:00:00+00:00",
                question_id=None,
                data={
                    "question_ids": [501],
                    "skipped_question_ids": [],
                    "deferred_question_ids": [],
                },
            )
        )
        calls = [
            LlmCall(
                role="default",
                member=0,
                member_try=1,
                model="gemini/gemini-3.6-flash",
                response_model="gemini/gemini-3.6-flash",
                provider="gemini",
                link=0,
                attempt=1,
                started_at="2027-01-01T00:00:01+00:00",
                seconds=1.0,
                outcome="ok",
                finish_reason="stop",
                http_status=200,
                prompt_tokens=100,
                completion_tokens=50,
                reply_sha256=None,
                error=None,
                cost_usd=None,
                cost_source="assumed_free",
            )
            for _ in range(6)
        ] + [
            LlmCall(
                role="default",
                member=0,
                member_try=1,
                model="gemini/gemini-3.6-flash",
                response_model="gemini/gemini-3.6-flash",
                provider="gemini",
                link=0,
                attempt=1,
                started_at="2027-01-01T00:00:02+00:00",
                seconds=1.0,
                outcome="empty",
                finish_reason="stop",
                http_status=200,
                prompt_tokens=100,
                completion_tokens=0,
                reply_sha256=None,
                error="empty",
                cost_usd=None,
                cost_source="assumed_free",
            ),
            LlmCall(
                role="default",
                member=0,
                member_try=1,
                model="gemini/gemini-3.6-flash",
                response_model=None,
                provider="gemini",
                link=0,
                attempt=1,
                started_at="2027-01-01T00:00:03+00:00",
                seconds=1.0,
                outcome="server",
                finish_reason=None,
                http_status=503,
                prompt_tokens=None,
                completion_tokens=None,
                reply_sha256=None,
                error="503",
                cost_usd=None,
                cost_source=None,
            ),
        ]
        store.append_forecast(
            ForecastRecord(
                schema_version=SCHEMA_VERSION,
                record_id="rec-501",
                run_id=run_id,
                variant="agent-free",
                account="main",
                config_hash="0123456789ab",
                source_hash="fedcba987654",
                question_id=501,
                post_id=601,
                question_type="binary",
                question={
                    "title": "Will the bridge open?",
                    "page_url": "https://www.metaculus.com/questions/601",
                },
                already_forecasted=False,
                started_at="2027-01-01T00:00:00+00:00",
                predicted_at="2027-01-01T00:00:30+00:00",
                finished_at="2027-01-01T00:00:35+00:00",
                status="ok",
                error=None,
                research=[],
                members=[
                    MemberEntry(
                        status="ok",
                        value={"probability_yes": 0.12},
                        research_sha256=None,
                        reasoning_sha256=reasoning_sha,
                        seconds=10.0,
                        error_stage=None,
                        error=None,
                        member=0,
                        model="gemini/gemini-3.6-flash",
                    )
                ],
                members_configured=1,
                members_used=1,
                aggregation="single",
                payload={"probability_yes": 0.12},
                payload_problems=[],
                publish=False,
                submit_status="dry_run",
                submitted_at=None,
                submit_error=None,
                comment_status="dry_run",
                cost_usd=0.087582,
                llm_calls=calls,
            )
        )
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="agent_finished",
                run_id=run_id,
                at="2027-01-01T00:00:30+00:00",
                question_id=501,
                data={
                    "agent_run": "cccc3333",
                    "ok": True,
                    "error": None,
                    "steps": 5,
                    "bad_replies": 1,
                    "bad_answers": 2,
                    "forced_by": None,
                    "searches": 2,
                    "pages": 1,
                    "outcomes": {"web_search": {"ok": 2}},
                    "evidence": True,
                },
            )
        )

        # Normal render: forecast, reasoning with bar prefix, split secret redacted, totals + note
        out = io.StringIO()
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": secret}, clear=True),
            redirect_stdout(out),
        ):
            run_bot._print_summary(
                store=store,
                run_id=run_id,
                reports=["ok"],
                redact_fn=redact,
                profile_name="agent-free",
                verbose=True,
            )
        text = out.getvalue()
        self.assertIn("bad_replies=1 forced_by=none evidence=yes bad_answers=2", text)
        self.assertIn("Will the bridge open?", text)
        self.assertIn("https://www.metaculus.com/questions/601", text)
        self.assertIn("FORECAST (dry run, not sent)", text)
        self.assertIn("12.0%", text)
        self.assertIn("  | The builder confirmed the date.", text)
        self.assertIn("  | FORECAST (submitted): 99%", text)
        self.assertNotIn(secret, text)
        self.assertIn("[REDACTED:GEMINI_API_KEY]", text)
        self.assertIn(
            "cost_usd=n/a money_alarms=0 calls=8 calls_not_ok=2 "
            "assumed_free_calls=7 list_price_usd=0.087582",
            text,
        )
        self.assertIn("list_price_usd is an estimate at public prices.", text)

        # Display failures: load_text, describe_forecast, run_totals patched to raise -> never breaks
        out_load = io.StringIO()
        with (
            patch.object(store, "load_text", side_effect=OSError("disk error")),
            redirect_stdout(out_load),
        ):
            run_bot._print_summary(
                store=store,
                run_id=run_id,
                reports=["ok"],
                redact_fn=redact,
                profile_name="agent-free",
                verbose=True,
            )
        self.assertIn("REASONING: not available", out_load.getvalue())
        self.assertIn("Summary: profile=agent-free", out_load.getvalue())
        self.assertIn(f"Run ID: {run_id}", out_load.getvalue())

        out_fc = io.StringIO()
        with (
            patch("forecast_log.describe_forecast", side_effect=RuntimeError("boom-fc")),
            redirect_stdout(out_fc),
        ):
            run_bot._print_summary(
                store=store,
                run_id=run_id,
                reports=["ok"],
                redact_fn=redact,
                profile_name="agent-free",
                verbose=True,
            )
        self.assertIn("FORECAST: could not be shown", out_fc.getvalue())
        self.assertIn("Summary: profile=agent-free", out_fc.getvalue())
        self.assertIn(f"Run ID: {run_id}", out_fc.getvalue())

        out_tot = io.StringIO()
        with (
            patch("forecast_log.run_totals", side_effect=RuntimeError("boom-tot")),
            redirect_stdout(out_tot),
        ):
            run_bot._print_summary(
                store=store,
                run_id=run_id,
                reports=["ok"],
                redact_fn=redact,
                profile_name="agent-free",
                verbose=True,
            )
        self.assertIn("totals=unavailable", out_tot.getvalue())
        self.assertIn("Summary: profile=agent-free", out_tot.getvalue())
        self.assertIn(f"Run ID: {run_id}", out_tot.getvalue())

    def test_terminal_agent_line_formats_auto_reason_kept_and_legacy_events(self) -> None:
        from forecast_log import ForecastLogStore, LogEvent
        from forecast_log.records import SCHEMA_VERSION
        from forecast_log.store import redact

        store = ForecastLogStore(self.log_dir)
        run_id = "run-terminal-ev"
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="run_started",
                run_id=run_id,
                at="2027-01-01T00:00:00+00:00",
                question_id=None,
                data={"question_ids": [1, 2, 3, 4], "skipped_question_ids": []},
            )
        )
        # 1. evidence_by="auto", unchecked=2
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="agent_finished",
                run_id=run_id,
                at="2027-01-01T00:01:00+00:00",
                question_id=1,
                data={
                    "steps": 3,
                    "searches": 1,
                    "pages": 0,
                    "outcomes": {"web_search": {"ok": 1}},
                    "bad_replies": 0,
                    "bad_answers": 0,
                    "unchecked": 2,
                    "evidence_by": "auto",
                    "no_evidence_reason": None,
                    "kept_answer": False,
                    "forced_by": None,
                    "evidence": True,
                },
            )
        )
        # 2. evidence_by="none" with reason="search_failed"
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="agent_finished",
                run_id=run_id,
                at="2027-01-01T00:02:00+00:00",
                question_id=2,
                data={
                    "steps": 2,
                    "searches": 1,
                    "pages": 0,
                    "outcomes": {"web_search": {"error": 1}},
                    "bad_replies": 0,
                    "bad_answers": 0,
                    "unchecked": 1,
                    "evidence_by": "none",
                    "no_evidence_reason": "search_failed",
                    "kept_answer": False,
                    "forced_by": None,
                    "evidence": False,
                },
            )
        )
        # 3. kept_answer=True with reason="ignored"
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="agent_finished",
                run_id=run_id,
                at="2027-01-01T00:03:00+00:00",
                question_id=3,
                data={
                    "steps": 1,
                    "searches": 0,
                    "pages": 0,
                    "outcomes": {},
                    "bad_replies": 0,
                    "bad_answers": 0,
                    "unchecked": 1,
                    "evidence_by": "none",
                    "no_evidence_reason": "ignored",
                    "kept_answer": True,
                    "forced_by": None,
                    "evidence": False,
                },
            )
        )
        # 4. Legacy event without new keys
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="agent_finished",
                run_id=run_id,
                at="2027-01-01T00:04:00+00:00",
                question_id=4,
                data={
                    "steps": 4,
                    "searches": 1,
                    "pages": 1,
                    "outcomes": {"open_page": {"ok": 1}},
                    "bad_replies": 0,
                    "forced_by": None,
                    "evidence": True,
                },
            )
        )

        out = io.StringIO()
        with redirect_stdout(out):
            run_bot._print_summary(
                store=store,
                run_id=run_id,
                reports=["ok"] * 4,
                redact_fn=redact,
                profile_name="agent-free",
                verbose=True,
            )
        text = out.getvalue()
        self.assertIn(
            "agent: steps=3 searches=1 pages=0 failed_tools=0 bad_replies=0 forced_by=none "
            "evidence=auto bad_answers=0 unchecked=2",
            text,
        )
        self.assertIn(
            "agent: steps=2 searches=1 pages=0 failed_tools=1 bad_replies=0 forced_by=none "
            "evidence=NO bad_answers=0 unchecked=1 reason=search_failed",
            text,
        )
        self.assertIn(
            "agent: steps=1 searches=0 pages=0 failed_tools=0 bad_replies=0 forced_by=none "
            "evidence=NO bad_answers=0 unchecked=1 reason=ignored kept_answer=yes",
            text,
        )
        self.assertIn(
            "agent: steps=4 searches=1 pages=1 failed_tools=0 bad_replies=0 forced_by=none "
            "evidence=yes bad_answers=0 unchecked=0",
            text,
        )
        self.assertIn(
            "Agent summary: runs=4 no_evidence=2 forced=0 auto_evidence=1 kept_answers=1 early_answers=0",
            text,
        )

    def test_key_at_wrap_edge_width_clamping_and_several_questions(self) -> None:
        from forecast_log import ForecastLogStore, ForecastRecord, LogEvent, MemberEntry
        from forecast_log.records import SCHEMA_VERSION
        from forecast_log.store import redact

        # Width clamping: 40 -> 60, 80 -> 80, 200 -> 100
        self.assertEqual(run_bot._terminal_width(40), 60)
        self.assertEqual(run_bot._terminal_width(80), 80)
        self.assertEqual(run_bot._terminal_width(200), 100)

        # Key at wrap edge in title, reasoning, and agent event error (+ split by U+200B)
        store = ForecastLogStore(self.log_dir)
        run_id = "run-edge-key"
        secret = "SUPERSECRETTOKEN987654321"
        split_secret = secret[:12] + "\u200b" + secret[12:]
        sha = store.save_text(f"Intro words to push near column sixty: {secret} and {split_secret}")

        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="run_started",
                run_id=run_id,
                at="2027-01-01T00:00:00+00:00",
                question_id=None,
                data={"question_ids": [11, 12, 13], "skipped_question_ids": []},
            )
        )
        for qid, title in (
            (11, f"Long question title pushing near column sixty {secret} end"),
            (12, "Second question title"),
        ):
            store.append_forecast(
                ForecastRecord(
                    schema_version=SCHEMA_VERSION,
                    record_id=f"rec-{qid}",
                    run_id=run_id,
                    variant="agent-free",
                    account="main",
                    config_hash="0123456789ab",
                    source_hash="fedcba987654",
                    question_id=qid,
                    post_id=qid + 100,
                    question_type="binary",
                    question={"title": title},
                    already_forecasted=False,
                    started_at="2027-01-01T00:00:00+00:00",
                    predicted_at="2027-01-01T00:00:30+00:00",
                    finished_at="2027-01-01T00:00:35+00:00",
                    status="ok",
                    error=None,
                    research=[],
                    members=[
                        MemberEntry(
                            status="ok",
                            value={"probability_yes": 0.4},
                            research_sha256=None,
                            reasoning_sha256=sha,
                            seconds=30.0,
                            error_stage=None,
                            error=None,
                            member=0,
                            model="gemini/gemma-4-31b-it",
                        )
                    ],
                    members_configured=1,
                    members_used=1,
                    aggregation="single",
                    payload={"probability_yes": 0.4},
                    payload_problems=[],
                    publish=False,
                    submit_status="dry_run",
                    submitted_at=None,
                    submit_error=None,
                    comment_status="dry_run",
                    cost_usd=0.05,
                    llm_calls=None,
                )
            )
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="agent_finished",
                run_id=run_id,
                at="2027-01-01T00:00:30+00:00",
                question_id=11,
                data={
                    "evidence_by": "none",
                    "no_evidence_reason": "ignored",
                    "kept_answer": True,
                    "error": f"Failure with key near edge: {split_secret}",
                    "outcomes": {},
                    "bad_replies": 0,
                    "bad_answers": 0,
                    "evidence": False,
                },
            )
        )

        out = io.StringIO()
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": secret}, clear=True),
            redirect_stdout(out),
        ):
            run_bot._print_summary(
                store=store,
                run_id=run_id,
                reports=["ok", "ok", RuntimeError("missing")],
                redact_fn=redact,
                profile_name="agent-free",
                width=40,
            )
        text = out.getvalue()
        self.assertNotIn(secret, text)
        self.assertNotIn(secret[:12], text)
        self.assertNotIn(secret[12:], text)
        self.assertIn("[REDACTED:GEMINI_API_KEY]", text)
        # Rule width clamped to 60; two records + footer = 3 rules
        self.assertEqual(text.count("─" * 60), 3)
        self.assertIn("Total cost:", text)
        self.assertIn("WARNING: 1 question left no record: 13.", text)

    def test_quiet_verbose_heartbeat_every_exit_1_and_display_guards(self) -> None:
        import asyncio
        import logging
        import threading

        from forecast_log import ForecastLogStore, LogEvent
        from forecast_log.records import SCHEMA_VERSION

        # 1. Quiet vs Verbose logging and technical details
        for flag_verbose in (False, True):
            with self.subTest(verbose=flag_verbose):
                sub_log_dir = self.tmp_path / f"log_v_{flag_verbose}"
                sub_store = ForecastLogStore(sub_log_dir)

                class _LoggingBot:
                    log_failures = 0
                    last_run_id = "run-qv"
                    money_alarms: tuple[Any, ...] = ()
                    _store = sub_store

                    async def forecast_on_tournament(self, *args: Any, **kwargs: Any) -> list[Any]:
                        logging.getLogger("test.quiet_verbose").info("INFO_LINE_MARKER")
                        logging.getLogger("test.quiet_verbose").warning("WARN_LINE_MARKER")
                        self._store.append_event(
                            LogEvent(
                                schema_version=SCHEMA_VERSION,
                                event="run_started",
                                run_id="run-qv",
                                at="2027-01-01T00:00:00+00:00",
                                question_id=None,
                                data={"question_ids": [], "skipped_question_ids": []},
                            )
                        )
                        return []

                argv = ["--mode", "test_questions"]
                if flag_verbose:
                    argv.append("--verbose")
                out, err = io.StringIO(), io.StringIO()
                with (
                    patch.dict(os.environ, self.valid_env, clear=True),
                    patch("bot_runtime.bot.build_bot", return_value=_LoggingBot()),
                    redirect_stdout(out),
                    redirect_stderr(err),
                ):
                    code = run_bot.main(
                        argv,
                        log_dir=sub_log_dir,
                        lock_path=self.lock_path,
                        load_dotenv_file=False,
                    )
                self.assertEqual(code, 0)
                self.assertIn("WARN_LINE_MARKER", err.getvalue())
                if flag_verbose:
                    self.assertIn("INFO_LINE_MARKER", err.getvalue())
                    self.assertIn("TECHNICAL DETAILS", out.getvalue())
                    self.assertIn("Summary:", out.getvalue())
                else:
                    self.assertNotIn("INFO_LINE_MARKER", err.getvalue())
                    self.assertNotIn("Summary:", out.getvalue())
                    self.assertIn(
                        "Add --verbose for the technical lines.",
                        " ".join(out.getvalue().split()),
                    )

        # 2. Sign of life heartbeat (normal slow run + raising run -> no lingering thread)
        for should_raise in (False, True):
            with self.subTest(hb_raise=should_raise):
                hb_dir = self.tmp_path / f"log_hb_{should_raise}"

                class _SlowBot:
                    log_failures = 0
                    last_run_id = "run-hb"
                    money_alarms: tuple[Any, ...] = ()
                    _should_raise = should_raise

                    async def forecast_on_tournament(self, *args: Any, **kwargs: Any) -> list[Any]:
                        await asyncio.sleep(0.05)
                        if self._should_raise:
                            raise RuntimeError("bot crashed")
                        return []

                out_hb, err_hb = io.StringIO(), io.StringIO()
                with (
                    patch.dict(os.environ, self.valid_env, clear=True),
                    patch("bot_runtime.bot.build_bot", return_value=_SlowBot()),
                    redirect_stdout(out_hb),
                    redirect_stderr(err_hb),
                ):
                    code_hb = run_bot.main(
                        ["--mode", "test_questions"],
                        log_dir=hb_dir,
                        lock_path=self.lock_path,
                        load_dotenv_file=False,
                        heartbeat_interval_s=0.01,
                    )
                self.assertEqual(code_hb, 1 if should_raise else 0)
                self.assertIn("Still running:", err_hb.getvalue())
                if should_raise:
                    self.assertIn("Run ID: run-hb", err_hb.getvalue())
                alive_hb = [t for t in threading.enumerate() if t.name == "run-bot-heartbeat"]
                self.assertEqual(alive_hb, [])

        # 3. Every cause of exit 1 has a line in the report AND prints technical details
        for cause in ("failed_q", "log_fail", "bot_alarm", "event_alarm"):
            with self.subTest(exit1_cause=cause):
                c_dir = self.tmp_path / f"log_c_{cause}"
                c_store = ForecastLogStore(c_dir)

                class _CauseBot:
                    log_failures = 2 if cause == "log_fail" else 0
                    last_run_id = f"run-{cause}"
                    money_alarms = (
                        ({"model": "free-m", "usd": 0.002},) if cause == "bot_alarm" else ()
                    )
                    _store = c_store
                    _cause = cause

                    async def forecast_on_tournament(self, *args: Any, **kwargs: Any) -> list[Any]:
                        self._store.append_event(
                            LogEvent(
                                schema_version=SCHEMA_VERSION,
                                event="run_started",
                                run_id=f"run-{self._cause}",
                                at="2027-01-01T00:00:00+00:00",
                                question_id=None,
                                data={"question_ids": [99], "skipped_question_ids": []},
                            )
                        )
                        if self._cause == "event_alarm":
                            self._store.append_event(
                                LogEvent(
                                    schema_version=SCHEMA_VERSION,
                                    event="money_alarm",
                                    run_id=f"run-{self._cause}",
                                    at="2027-01-01T00:00:01+00:00",
                                    question_id=99,
                                    data={"model": "ev-m", "usd": 0.005},
                                )
                            )
                        return [RuntimeError("q fail")] if self._cause == "failed_q" else ["ok"]

                out_c, err_c = io.StringIO(), io.StringIO()
                with (
                    patch.dict(os.environ, self.valid_env, clear=True),
                    patch("bot_runtime.bot.build_bot", return_value=_CauseBot()),
                    redirect_stdout(out_c),
                    redirect_stderr(err_c),
                ):
                    code_c = run_bot.main(
                        ["--mode", "test_questions"],
                        log_dir=c_dir,
                        lock_path=self.lock_path,
                        load_dotenv_file=False,
                    )
                self.assertEqual(code_c, 1)
                text_c = out_c.getvalue()
                self.assertIn("TECHNICAL DETAILS", text_c)
                if cause == "failed_q":
                    self.assertIn("1 failed", text_c)
                elif cause == "log_fail":
                    self.assertIn("WARNING: 2 log writes failed", text_c)
                elif cause == "bot_alarm":
                    self.assertIn("MONEY ALARM: free-m: $0.002000.", text_c)
                elif cause == "event_alarm":
                    self.assertIn("MONEY ALARM: ev-m: $0.005000.", text_c)

        # 4. Display failure in store.read_forecasts keeps exit code, prints Run ID and money alarm
        df_dir = self.tmp_path / "log_disp_fail"

        class _AlarmOnlyBot:
            log_failures = 0
            last_run_id = "run-df"
            money_alarms = ({"model": "paid-leak", "usd": 0.003},)

            async def forecast_on_tournament(self, *args: Any, **kwargs: Any) -> list[Any]:
                return []

        out_df, err_df = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.valid_env, clear=True),
            patch("bot_runtime.bot.build_bot", return_value=_AlarmOnlyBot()),
            patch(
                "forecast_log.ForecastLogStore.read_forecasts",
                side_effect=RuntimeError("corrupt store"),
            ),
            redirect_stdout(out_df),
            redirect_stderr(err_df),
        ):
            code_df = run_bot.main(
                ["--mode", "test_questions"],
                log_dir=df_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code_df, 1)
        self.assertIn("Run ID: run-df", out_df.getvalue())
        self.assertIn("MONEY ALARM: paid-leak: $0.003000.", out_df.getvalue())

        # 5. Each inner display block patched to raise degrades cleanly without exception
        from forecast_log import ForecastRecord

        b_store = ForecastLogStore(self.tmp_path / "log_blocks")
        b_store.append_forecast(
            ForecastRecord(
                schema_version=SCHEMA_VERSION,
                record_id="rec-b",
                run_id="run-b",
                variant="agent-free",
                account="main",
                config_hash="0123456789ab",
                source_hash="fedcba987654",
                question_id=1,
                post_id=2,
                question_type="binary",
                question={"title": "Q1"},
                already_forecasted=False,
                started_at="2027-01-01T00:00:00+00:00",
                predicted_at="2027-01-01T00:00:10+00:00",
                finished_at="2027-01-01T00:00:12+00:00",
                status="ok",
                error=None,
                research=[],
                members=[],
                members_configured=1,
                members_used=1,
                aggregation="single",
                payload={"probability_yes": 0.5},
                payload_problems=[],
                publish=False,
                submit_status="dry_run",
                submitted_at=None,
                submit_error=None,
                comment_status="dry_run",
                cost_usd=0.0,
                llm_calls=None,
            )
        )
        from forecast_log.store import redact

        for target_fn, fallback_text in (
            ("forecast_log.describe_forecast", "FORECAST: could not be shown"),
            ("forecast_log.describe_reasoning", "REASONING: not available"),
            ("forecast_log.describe_checks", "CHECKS: not available"),
            ("forecast_log.describe_run", "Run run-b"),
        ):
            with self.subTest(broken=target_fn):
                buf = io.StringIO()
                with (
                    patch(target_fn, side_effect=RuntimeError("display boom")),
                    redirect_stdout(buf),
                ):
                    run_bot._print_summary(
                        store=b_store,
                        run_id="run-b",
                        reports=["ok"],
                        redact_fn=redact,
                        profile_name="agent-free",
                    )
                self.assertIn(fallback_text, buf.getvalue())

    def test_profiles_shows_new_options_and_summary_shows_confidence_row(self) -> None:
        from forecast_log import ForecastLogStore, ForecastRecord, LogEvent
        from forecast_log.records import SCHEMA_VERSION
        from forecast_log.store import redact

        out = io.StringIO()
        with (
            patch.dict(os.environ, self.valid_env, clear=True),
            redirect_stdout(out),
        ):
            code = run_bot.main(
                ["--mode", "profiles"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("agent-free-methods:", text)
        self.assertIn("method: by_class", text)
        self.assertIn("agent-free-second:", text)
        self.assertIn("second_opinion: gemini-36-flash", text)

        # Summary passes the last forecast_confidence event for a question to describe_checks
        c_store = ForecastLogStore(self.tmp_path / "log_conf")
        c_store.append_forecast(
            ForecastRecord(
                schema_version=SCHEMA_VERSION,
                record_id="rec-c",
                run_id="run-c",
                variant="agent-free-second",
                account="main",
                config_hash="0123456789ab",
                source_hash="fedcba987654",
                question_id=77,
                post_id=177,
                question_type="binary",
                question={"title": "Conf Q"},
                already_forecasted=False,
                started_at="2027-01-01T00:00:00+00:00",
                predicted_at="2027-01-01T00:00:10+00:00",
                finished_at="2027-01-01T00:00:12+00:00",
                status="ok",
                error=None,
                research=[],
                members=[],
                members_configured=1,
                members_used=1,
                aggregation="single",
                payload={"probability_yes": 0.415},
                payload_problems=[],
                publish=False,
                submit_status="dry_run",
                submitted_at=None,
                submit_error=None,
                comment_status="dry_run",
                cost_usd=0.0,
                llm_calls=None,
            )
        )
        c_store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="forecast_confidence",
                run_id="run-c",
                at="2027-01-01T00:00:11+00:00",
                question_id=77,
                data={
                    "level": "low",
                    "reason": "price",
                    "distance": 0.22,
                    "price": 0.40,
                    "agent_value": 0.45,
                    "second": {"value": 0.38},
                },
            )
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            run_bot._print_summary(
                store=c_store,
                run_id="run-c",
                reports=["ok"],
                redact_fn=redact,
                profile_name="agent-free-second",
                width=100,
            )
        self.assertIn(
            "low: 22 points from a price of 40%; second model 38%, agent 45%",
            buf.getvalue(),
        )

    def test_summary_shows_last_confidence_event_per_part_in_order(self) -> None:
        from forecast_log import ForecastLogStore, ForecastRecord, LogEvent
        from forecast_log.records import SCHEMA_VERSION
        from forecast_log.store import redact

        c_store = ForecastLogStore(self.tmp_path / "log_cond_conf")
        # Conditional question with yes child (881) and no child (882), two events per part
        c_store.append_forecast(
            ForecastRecord(
                schema_version=SCHEMA_VERSION,
                record_id="rec-cond",
                run_id="run-parts",
                variant="agent-free-methods",
                account="main",
                config_hash="0123456789ab",
                source_hash="fedcba987654",
                question_id=88,
                post_id=188,
                question_type="conditional",
                question={"title": "Conditional Q"},
                already_forecasted=False,
                started_at="2027-01-01T00:00:00+00:00",
                predicted_at="2027-01-01T00:00:10+00:00",
                finished_at="2027-01-01T00:00:12+00:00",
                status="ok",
                error=None,
                research=[],
                members=[],
                members_configured=1,
                members_used=1,
                aggregation="single",
                payload={"yes": {"probability_yes": 0.35}, "no": {"probability_yes": 0.40}},
                payload_problems=[],
                publish=False,
                submit_status="dry_run",
                submitted_at=None,
                submit_error=None,
                comment_status="dry_run",
                cost_usd=0.0,
                llm_calls=None,
            )
        )
        for idx, data in enumerate(
            [
                {
                    "forecast_question_id": 881,
                    "level": "unknown",
                    "reason": "no_price",
                    "class": "OTHER",
                },
                {
                    "forecast_question_id": 881,
                    "level": "high",
                    "reason": "price",
                    "distance": 0.05,
                    "price": 0.30,
                },
                {
                    "forecast_question_id": 882,
                    "level": "low",
                    "reason": "price",
                    "distance": 0.25,
                    "price": 0.60,
                },
                {
                    "forecast_question_id": 882,
                    "level": "medium",
                    "reason": "price",
                    "distance": 0.15,
                    "price": 0.55,
                },
            ]
        ):
            c_store.append_event(
                LogEvent(
                    schema_version=SCHEMA_VERSION,
                    event="forecast_confidence",
                    run_id="run-parts",
                    at=f"2027-01-01T00:00:0{idx + 1}+00:00",
                    question_id=88,
                    data=data,
                )
            )

        # Second question with two events lacking forecast_question_id -> treated as one part, last wins
        c_store.append_forecast(
            ForecastRecord(
                schema_version=SCHEMA_VERSION,
                record_id="rec-legacy",
                run_id="run-parts",
                variant="agent-free-second",
                account="main",
                config_hash="0123456789ab",
                source_hash="fedcba987654",
                question_id=89,
                post_id=189,
                question_type="binary",
                question={"title": "Legacy Event Q"},
                already_forecasted=False,
                started_at="2027-01-01T00:00:00+00:00",
                predicted_at="2027-01-01T00:00:10+00:00",
                finished_at="2027-01-01T00:00:12+00:00",
                status="ok",
                error=None,
                research=[],
                members=[],
                members_configured=1,
                members_used=1,
                aggregation="single",
                payload={"probability_yes": 0.42},
                payload_problems=[],
                publish=False,
                submit_status="dry_run",
                submitted_at=None,
                submit_error=None,
                comment_status="dry_run",
                cost_usd=0.0,
                llm_calls=None,
            )
        )
        for idx, data in enumerate(
            [
                {"level": "unknown", "reason": "error"},
                {
                    "level": "unknown",
                    "reason": "not_asked",
                    "agent_value": 0.45,
                    "second": {"value": 0.39},
                },
            ]
        ):
            c_store.append_event(
                LogEvent(
                    schema_version=SCHEMA_VERSION,
                    event="forecast_confidence",
                    run_id="run-parts",
                    at=f"2027-01-01T00:00:1{idx}+00:00",
                    question_id=89,
                    data=data,
                )
            )

        buf = io.StringIO()
        with redirect_stdout(buf):
            run_bot._print_summary(
                store=c_store,
                run_id="run-parts",
                reports=["ok", "ok"],
                redact_fn=redact,
                profile_name="agent-free-methods",
                width=100,
            )
        text = buf.getvalue()
        conf_lines = [ln for ln in text.splitlines() if ln.startswith("  Confidence")]
        self.assertEqual(len(conf_lines), 3)
        self.assertIn("high: 5 points from a price of 30%", conf_lines[0])
        self.assertIn("medium: 15 points from a price of 55%", conf_lines[1])
        self.assertIn(
            "unknown: this profile does not ask for a price; second model 39%, agent 45%",
            conf_lines[2],
        )
        self.assertNotIn("no price for this question (OTHER)", text)
        self.assertNotIn("low: 25 points from a price of 60%", text)
        self.assertNotIn("could not be computed", text)

    def test_log_dir_flag_and_queue_rank_only_when_publishing(self) -> None:
        custom_log_dir = self.tmp_path / "custom_log"
        created_bots: list[Any] = []
        seen_store_roots: list[Path] = []

        class _CaptureBot:
            log_failures = 0
            last_run_id = None
            money_alarms: tuple[Any, ...] = ()
            queue_rank: Any = None

            async def forecast_on_tournament(self, *args: Any, **kwargs: Any) -> list[Any]:
                return []

        def _fake_build_bot(*, store: Any, **kwargs: Any) -> Any:
            seen_store_roots.append(store.root)
            b = _CaptureBot()
            created_bots.append(b)
            return b

        # Without --publish: --log-dir is respected, queue_rank stays None
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.valid_env, clear=True),
            patch("bot_runtime.bot.build_bot", side_effect=_fake_build_bot),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = run_bot.main(
                ["--mode", "test_questions", "--log-dir", str(custom_log_dir)],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code, 0)
        self.assertEqual(seen_store_roots[-1], custom_log_dir)
        self.assertIsNone(created_bots[-1].queue_rank)

        # With --publish: queue_rank is attached
        out2, err2 = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.valid_env, clear=True),
            patch("bot_runtime.bot.build_bot", side_effect=_fake_build_bot),
            redirect_stdout(out2),
            redirect_stderr(err2),
        ):
            code2 = run_bot.main(
                ["--mode", "test_questions", "--publish", "--log-dir", str(custom_log_dir)],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code2, 0)
        self.assertIsNotNone(created_bots[-1].queue_rank)

        # Unreadable events with --publish: logs warning and keeps default order (queue_rank=None)
        out3, err3 = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.valid_env, clear=True),
            patch("bot_runtime.bot.build_bot", side_effect=_fake_build_bot),
            patch(
                "forecast_log.ForecastLogStore.read_events",
                side_effect=OSError("cannot read events"),
            ),
            redirect_stdout(out3),
            redirect_stderr(err3),
        ):
            code3 = run_bot.main(
                ["--mode", "test_questions", "--publish"],
                log_dir=self.log_dir,
                lock_path=self.lock_path,
                load_dotenv_file=False,
            )
        self.assertEqual(code3, 0)
        self.assertEqual(seen_store_roots[-1], self.log_dir)
        self.assertIsNone(created_bots[-1].queue_rank)
        self.assertIn("Could not read attempt history", err3.getvalue())

    def test_technical_details_shows_early_answer_flag_and_splits_kept_vs_early_counts(
        self,
    ) -> None:
        from forecast_log import ForecastLogStore, LogEvent
        from forecast_log.records import SCHEMA_VERSION
        from forecast_log.store import redact

        store = ForecastLogStore(self.tmp_path / "log_early_tech")
        run_id = "run-early-tech"
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="run_started",
                run_id=run_id,
                at="2027-01-01T00:00:00+00:00",
                question_id=None,
                data={"question_ids": [1, 2], "skipped_question_ids": []},
            )
        )
        # 1. kept non-early answer
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="agent_finished",
                run_id=run_id,
                at="2027-01-01T00:01:00+00:00",
                question_id=1,
                data={
                    "steps": 2,
                    "searches": 0,
                    "pages": 0,
                    "outcomes": {},
                    "bad_replies": 0,
                    "bad_answers": 0,
                    "unchecked": 1,
                    "evidence_by": "none",
                    "no_evidence_reason": "ignored",
                    "kept_answer": True,
                    "early_answer": False,
                    "forced_by": None,
                    "evidence": False,
                },
            )
        )
        # 2. early answer (kept_answer=True and early_answer=True)
        store.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="agent_finished",
                run_id=run_id,
                at="2027-01-01T00:02:00+00:00",
                question_id=2,
                data={
                    "steps": 3,
                    "searches": 1,
                    "pages": 1,
                    "outcomes": {"web_search": {"ok": 1}, "open_page": {"ok": 1}},
                    "bad_replies": 0,
                    "bad_answers": 0,
                    "unchecked": 0,
                    "evidence_by": "model",
                    "no_evidence_reason": None,
                    "kept_answer": True,
                    "early_answer": True,
                    "early_step": 2,
                    "early_from": "this_try",
                    "forced_by": None,
                    "evidence": True,
                },
            )
        )

        out = io.StringIO()
        with redirect_stdout(out):
            run_bot._print_summary(
                store=store,
                run_id=run_id,
                reports=["ok", "ok"],
                redact_fn=redact,
                profile_name="agent-free-early",
                verbose=True,
            )
        text = out.getvalue()
        self.assertIn("kept_answer=yes early_answer=yes", text)
        self.assertIn(
            "Agent summary: runs=2 no_evidence=1 forced=0 auto_evidence=0 kept_answers=1 early_answers=1",
            text,
        )

        # 3. earlier_try early answer: evidence=first_try without reason=, excluded from no_evidence
        store2 = ForecastLogStore(self.tmp_path / "log_early_first_try")
        run_id2 = "run-early-ft"
        store2.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="run_started",
                run_id=run_id2,
                at="2027-01-01T00:00:00+00:00",
                question_id=None,
                data={"question_ids": [1, 2], "skipped_question_ids": []},
            )
        )
        # Question 1: earlier_try rescued answer (evidence=False, no_evidence_reason="ignored")
        store2.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="agent_finished",
                run_id=run_id2,
                at="2027-01-01T00:01:00+00:00",
                question_id=1,
                data={
                    "steps": 1,
                    "searches": 0,
                    "pages": 0,
                    "outcomes": {},
                    "bad_replies": 0,
                    "bad_answers": 0,
                    "unchecked": 0,
                    "evidence_by": "none",
                    "no_evidence_reason": "ignored",
                    "kept_answer": True,
                    "early_answer": True,
                    "early_from": "earlier_try",
                    "forced_by": None,
                    "evidence": False,
                },
            )
        )
        # Question 2: event without early_from -> prints evidence=NO with reason= and counts in no_evidence
        store2.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="agent_finished",
                run_id=run_id2,
                at="2027-01-01T00:02:00+00:00",
                question_id=2,
                data={
                    "steps": 2,
                    "searches": 0,
                    "pages": 0,
                    "outcomes": {},
                    "bad_replies": 0,
                    "bad_answers": 0,
                    "unchecked": 1,
                    "evidence_by": "none",
                    "no_evidence_reason": "ignored",
                    "kept_answer": False,
                    "forced_by": None,
                    "evidence": False,
                },
            )
        )
        out2 = io.StringIO()
        with redirect_stdout(out2):
            run_bot._print_summary(
                store=store2,
                run_id=run_id2,
                reports=["ok", "ok"],
                redact_fn=redact,
                profile_name="agent-free-early",
                verbose=True,
            )
        text2 = out2.getvalue()
        ft_line = next(ln for ln in text2.splitlines() if "evidence=first_try" in ln)
        self.assertNotIn("reason=", ft_line)
        self.assertIn("kept_answer=yes early_answer=yes", ft_line)
        self.assertIn("evidence=NO bad_answers=0 unchecked=1 reason=ignored", text2)
        self.assertIn(
            "Agent summary: runs=2 no_evidence=1 forced=0 auto_evidence=0 kept_answers=0 early_answers=1",
            text2,
        )

    def test_r1_to_r6_tournament_mode_validation_fetch_dedup_and_logging(self) -> None:
        from types import SimpleNamespace

        from forecast_log import ForecastLogStore
        from forecast_log.records import SCHEMA_VERSION, LogEvent

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid_target = root / "bot_target.toml"
            valid_target.write_text(
                'tournaments = ["bot-testing-area"]\nminibench_allowed = false\n',
                encoding="utf-8",
            )
            season_target = root / "season_target.toml"
            season_target.write_text(
                'tournaments = ["spring-futureeval-2027"]\nminibench_allowed = false\n',
                encoding="utf-8",
            )
            bad_target = root / "bad_target.toml"
            bad_target.write_text("tournaments = []\nminibench_allowed = false\n", encoding="utf-8")

            # R1: bad flag combinations and invalid target file -> exit 2, no bot built
            bad_invocations = [
                (["--mode", "tournament"], valid_target),
                (["--mode", "tournament", "--publish", "--reforecast"], valid_target),
                (
                    [
                        "--mode",
                        "tournament",
                        "--publish",
                        "--url",
                        "https://www.metaculus.com/questions/1/",
                    ],
                    valid_target,
                ),
                (
                    ["--mode", "tournament", "--publish", "--profile", "gemma-31b-only"],
                    valid_target,
                ),
                (["--mode", "tournament", "--publish"], bad_target),
            ]
            for argv, tpath in bad_invocations:
                with self.subTest(argv=argv, target=tpath.name):
                    err = io.StringIO()
                    with (
                        patch.dict(os.environ, self.valid_env, clear=True),
                        patch("bot_runtime.bot.build_bot") as mock_build,
                        redirect_stderr(err),
                    ):
                        rc = run_bot.main(
                            argv,
                            log_dir=self.log_dir,
                            lock_path=self.lock_path,
                            target_path=tpath,
                            load_dotenv_file=False,
                        )
                    self.assertEqual(rc, 2)
                    mock_build.assert_not_called()

            # R5: season in file and GITHUB_ACTIONS absent -> exit 2 (laptop guard)
            err_laptop = io.StringIO()
            with (
                patch.dict(os.environ, self.valid_env, clear=True),
                patch("bot_runtime.bot.build_bot") as mock_build,
                redirect_stderr(err_laptop),
            ):
                rc_laptop = run_bot.main(
                    ["--mode", "tournament", "--publish"],
                    log_dir=self.log_dir,
                    lock_path=self.lock_path,
                    target_path=season_target,
                    load_dotenv_file=False,
                )
            self.assertEqual(rc_laptop, 2)
            mock_build.assert_not_called()

            # Helper fake bot for R2, R3, R4, R5, R6
            def _make_fake_bot(fetch_map: dict[str, Any], log_dir_path: Path) -> Any:
                store = ForecastLogStore(log_dir_path)

                class _FakeClient:
                    def get_all_open_questions_from_tournament(self, slug: str) -> list[Any]:
                        val = fetch_map[slug]
                        if isinstance(val, Exception):
                            raise val
                        return val

                class _FakeTourneyBot:
                    log_failures = 0
                    last_run_id: str | None = None
                    money_alarms: tuple[Any, ...] = ()

                    def __init__(self) -> None:
                        self.metaculus_client = _FakeClient()
                        self.run_metadata: dict[str, Any] = {}
                        self.received_qids: list[int] = []
                        self.configured: dict[str, Any] | None = None

                    def configure_publishing(self, **kw: Any) -> None:
                        self.configured = kw

                    async def forecast_questions(
                        self, questions: list[Any], return_exceptions: bool = False
                    ) -> list[Any]:
                        self.last_run_id = "run-tourney-1"
                        self.received_qids = [q.id_of_question for q in questions]
                        store.append_event(
                            LogEvent(
                                schema_version=SCHEMA_VERSION,
                                event="run_started",
                                run_id=self.last_run_id,
                                at="2027-02-01T10:00:00+00:00",
                                question_id=None,
                                data={
                                    "tournament_id": None,
                                    "question_ids": list(self.received_qids),
                                    "skipped_question_ids": [],
                                    "deferred_question_ids": [],
                                },
                            )
                        )
                        store.append_event(
                            LogEvent(
                                schema_version=SCHEMA_VERSION,
                                event="run_finished",
                                run_id=self.last_run_id,
                                at="2027-02-01T10:01:00+00:00",
                                question_id=None,
                                data={"log_failures": 0},
                            )
                        )
                        return ["ok" for _ in questions]

                return _FakeTourneyBot()

            # R5 (testing area only on laptop) + R6 (no open questions -> run_started & run_finished, exit 0)
            ld_r6 = root / "log_r6"
            bot_r6 = _make_fake_bot({"bot-testing-area": []}, ld_r6)
            out_r6 = io.StringIO()
            with (
                patch.dict(os.environ, self.valid_env, clear=True),
                patch("bot_runtime.bot.build_bot", return_value=bot_r6),
                redirect_stdout(out_r6),
            ):
                rc_r6 = run_bot.main(
                    ["--mode", "tournament", "--publish"],
                    log_dir=ld_r6,
                    lock_path=self.lock_path,
                    target_path=valid_target,
                    load_dotenv_file=False,
                )
            self.assertEqual(rc_r6, 0)
            ev_names = [e.event for e in ForecastLogStore(ld_r6).read_events().records]
            self.assertIn("run_started", ev_names)
            self.assertIn("run_finished", ev_names)
            self.assertIsNotNone(bot_r6.configured)

            # R2 + R5 (GITHUB_ACTIONS=true): two tournaments with {1, 2} and {2, 3} -> [1, 2, 3]
            two_target = root / "two_target.toml"
            two_target.write_text(
                'tournaments = ["spring-futureeval-2027", "minibench"]\nminibench_allowed = true\n',
                encoding="utf-8",
            )
            ld_r2 = root / "log_r2"
            q1, q2, q3 = (
                SimpleNamespace(id_of_question=1),
                SimpleNamespace(id_of_question=2),
                SimpleNamespace(id_of_question=3),
            )
            bot_r2 = _make_fake_bot(
                {"spring-futureeval-2027": [q1, q2], "minibench": [q2, q3]}, ld_r2
            )
            gh_env = {**self.valid_env, "GITHUB_ACTIONS": "true"}
            with (
                patch.dict(os.environ, gh_env, clear=True),
                patch("bot_runtime.bot.build_bot", return_value=bot_r2),
                redirect_stdout(io.StringIO()),
            ):
                rc_r2 = run_bot.main(
                    ["--mode", "tournament", "--publish"],
                    log_dir=ld_r2,
                    lock_path=self.lock_path,
                    target_path=two_target,
                    load_dotenv_file=False,
                )
            self.assertEqual(rc_r2, 0)
            self.assertEqual(bot_r2.received_qids, [1, 2, 3])

            # R3: first tournament raises, second has q3 -> q3 forecast, exit 1, one fetch_failed
            ld_r3 = root / "log_r3"
            bot_r3 = _make_fake_bot(
                {"spring-futureeval-2027": RuntimeError("api down"), "minibench": [q3]}, ld_r3
            )
            with (
                patch.dict(os.environ, gh_env, clear=True),
                patch("bot_runtime.bot.build_bot", return_value=bot_r3),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc_r3 = run_bot.main(
                    ["--mode", "tournament", "--publish"],
                    log_dir=ld_r3,
                    lock_path=self.lock_path,
                    target_path=two_target,
                    load_dotenv_file=False,
                )
            self.assertEqual(rc_r3, 1)
            self.assertEqual(bot_r3.received_qids, [3])
            ff_r3 = [
                e
                for e in ForecastLogStore(ld_r3).read_events().records
                if e.event == "fetch_failed"
            ]
            self.assertEqual(len(ff_r3), 1)
            self.assertEqual(ff_r3[0].data["tournament_id"], "spring-futureeval-2027")

            # R4: both raise -> exit 1, no run_started
            ld_r4 = root / "log_r4"
            bot_r4 = _make_fake_bot(
                {
                    "spring-futureeval-2027": RuntimeError("down 1"),
                    "minibench": RuntimeError("down 2"),
                },
                ld_r4,
            )
            with (
                patch.dict(os.environ, gh_env, clear=True),
                patch("bot_runtime.bot.build_bot", return_value=bot_r4),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc_r4 = run_bot.main(
                    ["--mode", "tournament", "--publish"],
                    log_dir=ld_r4,
                    lock_path=self.lock_path,
                    target_path=two_target,
                    load_dotenv_file=False,
                )
            self.assertEqual(rc_r4, 1)
            evs_r4 = ForecastLogStore(ld_r4).read_events().records
            self.assertFalse(any(e.event == "run_started" for e in evs_r4))
            self.assertEqual(sum(1 for e in evs_r4 if e.event == "fetch_failed"), 2)

    def test_configure_publishing_settle_comments_and_cooldown_wiring(self) -> None:
        from datetime import UTC, datetime, timedelta

        from bot_runtime.bot import GuardedMetaculusClient
        from bot_runtime.posting import PendingComment, PendingComments
        from forecast_log import ForecastLogStore
        from forecast_log.records import SCHEMA_VERSION, LogEvent

        class _HttpResp:
            def __init__(self, status_code: int, payload: Any = None) -> None:
                self.status_code = status_code
                self._payload = payload
                self.text = ""
                self.reason = "OK"
                self.url = "https://www.metaculus.com/api/comments/create/"

            def json(self) -> Any:
                return self._payload

            def raise_for_status(self) -> None:
                pass

        class _WireBot:
            log_failures = 0
            last_run_id: str | None = None
            money_alarms: tuple[Any, ...] = ()

            def __init__(self, fetch_map: dict[str, Any]) -> None:
                self._fetch_map = fetch_map
                self.run_metadata: dict[str, Any] = {}
                self.configured: dict[str, Any] | None = None
                self.queue_rank: Any = None
                client = GuardedMetaculusClient(
                    token="test-token",
                    sleep_seconds_between_requests=0.0,
                    sleep_jitter_seconds=0.0,
                )
                client.get_all_open_questions_from_tournament = self._fetch  # type: ignore[method-assign]
                self.metaculus_client = client

            def _fetch(self, slug: str) -> list[Any]:
                val = self._fetch_map[slug]
                if isinstance(val, Exception):
                    raise val
                return val

            def configure_publishing(self, **kw: Any) -> None:
                self.configured = kw

            async def forecast_on_tournament(
                self, slug: str, return_exceptions: bool = False
            ) -> list[Any]:
                self.last_run_id = "run-tq"
                return []

            async def forecast_questions(
                self, questions: list[Any], return_exceptions: bool = False
            ) -> list[Any]:
                self.last_run_id = "run-tm"
                return []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            season_only = root / "season.toml"
            season_only.write_text(
                'tournaments = ["spring-futureeval-2027"]\nminibench_allowed = false\n',
                encoding="utf-8",
            )
            season_and_mb = root / "season_mb.toml"
            season_and_mb.write_text(
                'tournaments = ["spring-futureeval-2027", "minibench"]\nminibench_allowed = true\n',
                encoding="utf-8",
            )
            testing_only = root / "testing.toml"
            testing_only.write_text(
                'tournaments = ["bot-testing-area"]\nminibench_allowed = false\n',
                encoding="utf-8",
            )
            gh_env = {**self.valid_env, "GITHUB_ACTIONS": "true"}

            # 1a: season with minibench_allowed=false
            ld_1a = root / "log_1a"
            bot_1a = _WireBot({"spring-futureeval-2027": []})
            with (
                patch.dict(os.environ, gh_env, clear=True),
                patch("bot_runtime.bot.build_bot", return_value=bot_1a),
                redirect_stdout(io.StringIO()),
            ):
                rc_1a = run_bot.main(
                    ["--mode", "tournament", "--publish"],
                    log_dir=ld_1a,
                    lock_path=self.lock_path,
                    target_path=season_only,
                    load_dotenv_file=False,
                )
            self.assertEqual(rc_1a, 0)
            assert bot_1a.configured is not None
            self.assertEqual(tuple(bot_1a.configured["tournaments"]), ("spring-futureeval-2027",))
            self.assertFalse(bot_1a.configured["minibench_allowed"])
            self.assertEqual(bot_1a.configured["pending"].root, ld_1a)

            # 1b: season + minibench with minibench_allowed=true
            ld_1b = root / "log_1b"
            bot_1b = _WireBot({"spring-futureeval-2027": [], "minibench": []})
            with (
                patch.dict(os.environ, gh_env, clear=True),
                patch("bot_runtime.bot.build_bot", return_value=bot_1b),
                redirect_stdout(io.StringIO()),
            ):
                rc_1b = run_bot.main(
                    ["--mode", "tournament", "--publish"],
                    log_dir=ld_1b,
                    lock_path=self.lock_path,
                    target_path=season_and_mb,
                    load_dotenv_file=False,
                )
            self.assertEqual(rc_1b, 0)
            assert bot_1b.configured is not None
            self.assertEqual(
                tuple(bot_1b.configured["tournaments"]),
                ("spring-futureeval-2027", "minibench"),
            )
            self.assertTrue(bot_1b.configured["minibench_allowed"])
            self.assertEqual(bot_1b.configured["pending"].root, ld_1b)

            # 1c: --mode test_questions --publish ignores season/minibench target file
            ld_1c = root / "log_1c"
            bot_1c = _WireBot({})
            with (
                patch.dict(os.environ, gh_env, clear=True),
                patch("bot_runtime.bot.build_bot", return_value=bot_1c),
                redirect_stdout(io.StringIO()),
            ):
                rc_1c = run_bot.main(
                    ["--mode", "test_questions", "--publish"],
                    log_dir=ld_1c,
                    lock_path=self.lock_path,
                    target_path=season_and_mb,
                    load_dotenv_file=False,
                )
            self.assertEqual(rc_1c, 0)
            assert bot_1c.configured is not None
            self.assertEqual(tuple(bot_1c.configured["tournaments"]), ("bot-testing-area",))
            self.assertFalse(bot_1c.configured["minibench_allowed"])
            self.assertEqual(bot_1c.configured["pending"].root, ld_1c)

            # 2: real settle_comments with fake HTTP: empty tournament, all unreadable, and dry run
            now_dt = datetime.now(UTC)

            def _fake_get(url: str, **kw: Any) -> _HttpResp:
                if url.endswith("/users/me/"):
                    return _HttpResp(200, {"id": 99})
                if url.endswith("/posts/1901/"):
                    return _HttpResp(
                        200,
                        {
                            "question": {
                                "id": 901,
                                "my_forecasts": {"history": [{"start_time": now_dt.timestamp()}]},
                            }
                        },
                    )
                return _HttpResp(200, {"results": []})

            def _fake_request(method: str, url: str, **kw: Any) -> _HttpResp:
                if method.lower() == "get":
                    return _fake_get(url, **kw)
                if method.lower() == "post":
                    return _HttpResp(200, {"id": 1})
                raise AssertionError(f"unexpected HTTP {method} {url}")

            for case_name, fetch_map, argv, expect_rc, expect_settled in (
                (
                    "no_open_questions",
                    {"spring-futureeval-2027": []},
                    ["--mode", "tournament", "--publish"],
                    0,
                    True,
                ),
                (
                    "all_unreadable",
                    {"spring-futureeval-2027": RuntimeError("api down")},
                    ["--mode", "tournament", "--publish"],
                    1,
                    True,
                ),
                (
                    "dry_run",
                    {},
                    ["--mode", "test_questions"],
                    0,
                    False,
                ),
            ):
                with self.subTest(case=case_name):
                    ld_s = root / f"log_settle_{case_name}"
                    pend = PendingComments(ld_s)
                    pend.save(
                        PendingComment(901, 1901, "saved reasoning", now_dt - timedelta(minutes=5))
                    )
                    bot_s = _WireBot(fetch_map)
                    with (
                        patch.dict(os.environ, gh_env, clear=True),
                        patch("bot_runtime.bot.build_bot", return_value=bot_s),
                        patch("requests.api.request", side_effect=_fake_request),
                        redirect_stdout(io.StringIO()),
                        redirect_stderr(io.StringIO()),
                    ):
                        rc_s = run_bot.main(
                            argv,
                            log_dir=ld_s,
                            lock_path=self.lock_path,
                            target_path=season_only,
                            load_dotenv_file=False,
                        )
                    self.assertEqual(rc_s, expect_rc)
                    settled_evs = [
                        e
                        for e in ForecastLogStore(ld_s).read_events().records
                        if e.event == "comment_settled"
                    ]
                    if expect_settled:
                        self.assertEqual(pend.read(), ([], []))
                        self.assertEqual(len(settled_evs), 1)
                        self.assertEqual(settled_evs[0].question_id, 901)
                        self.assertEqual(settled_evs[0].data["result"], "sent")
                    else:
                        self.assertEqual([c.question_id for c in pend.read()[0]], [901])
                        self.assertEqual(settled_evs, [])

            # 3: 6 attempts (last 10 min ago) -> queue_rank is 6 in season, None in testing area
            def _seed_attempts(log_path: Path) -> None:
                st = ForecastLogStore(log_path)
                base = datetime.now(UTC)
                for idx in range(6):
                    at = base - timedelta(minutes=10 + (5 - idx) * 20)
                    st.append_event(
                        LogEvent(
                            schema_version=SCHEMA_VERSION,
                            event="run_started",
                            run_id=f"r-{idx}",
                            at=at.isoformat(),
                            question_id=None,
                            data={"publish": True, "question_ids": [555]},
                        )
                    )

            ld_season_cd = root / "log_cd_season"
            _seed_attempts(ld_season_cd)
            bot_cd_season = _WireBot({"spring-futureeval-2027": []})
            with (
                patch.dict(os.environ, gh_env, clear=True),
                patch("bot_runtime.bot.build_bot", return_value=bot_cd_season),
                redirect_stdout(io.StringIO()),
            ):
                run_bot.main(
                    ["--mode", "tournament", "--publish"],
                    log_dir=ld_season_cd,
                    lock_path=self.lock_path,
                    target_path=season_only,
                    load_dotenv_file=False,
                )
            self.assertEqual(bot_cd_season.queue_rank(555), 6)

            ld_test_cd = root / "log_cd_test"
            _seed_attempts(ld_test_cd)
            bot_cd_test = _WireBot({"bot-testing-area": []})
            with (
                patch.dict(os.environ, gh_env, clear=True),
                patch("bot_runtime.bot.build_bot", return_value=bot_cd_test),
                redirect_stdout(io.StringIO()),
            ):
                run_bot.main(
                    ["--mode", "tournament", "--publish"],
                    log_dir=ld_test_cd,
                    lock_path=self.lock_path,
                    target_path=testing_only,
                    load_dotenv_file=False,
                )
            self.assertIsNone(bot_cd_test.queue_rank(555))


if __name__ == "__main__":
    unittest.main()
