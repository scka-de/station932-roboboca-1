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
        }

    def tearDown(self) -> None:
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
        self.assertIn("baseline-noresearch [default]", text)
        self.assertIn("engine: template", text)
        self.assertIn("agent-free:", text)
        self.assertIn("engine: agent", text)
        self.assertIn("tools: fred, open_page, web_search, calc", text)
        self.assertIn("missing tool key FRED_API_KEY", text)
        self.assertIn("missing tool key TAVILY_API_KEY", text)
        self.assertIn("no outage rounds", text)
        self.assertEqual(text.count("status: ready"), 6)
        self.assertEqual(text.count("status: not runnable:"), 6)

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
        self.assertEqual(out2.getvalue().count("status: ready"), 10)
        self.assertEqual(out2.getvalue().count("status: not runnable:"), 2)

    def test_unrunnable_and_invalid_profiles_exit_2_before_any_call(self) -> None:
        # Paid profile in stage 1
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
                load_dotenv_file=False,
            )
        self.assertEqual(code, 2)
        self.assertIn("not approved", err.getvalue())
        self.assertIn("paid models are not supported yet", err.getvalue())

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
                ["--mode", "test_questions"],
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
            )
        text = out.getvalue()
        self.assertIn("bad_replies=1 forced_by=none evidence=yes bad_answers=2", text)
        self.assertIn("Will the bridge open?", text)
        self.assertIn("https://www.metaculus.com/questions/601", text)
        self.assertIn("FORECAST (dry_run): 12.0%", text)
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
            "Agent summary: runs=4 no_evidence=2 forced=0 auto_evidence=1 kept_answers=1",
            text,
        )


if __name__ == "__main__":
    unittest.main()
