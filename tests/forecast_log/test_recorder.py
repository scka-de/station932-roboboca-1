from __future__ import annotations

import asyncio
import logging
import os
import socket
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import requests
from forecasting_tools.ai_models.ai_utils.response_types import TextTokenCostResponse
from forecasting_tools.ai_models.general_llm import GeneralLlm
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (
    MonetaryCostManager,
)
from forecasting_tools.data_models.forecast_report import ReasonedPrediction
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    ConditionalQuestion,
)
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from forecast_log import (
    ForecastLogMixin,
    ForecastLogStore,
    LlmCall,
    RecordingLlm,
    RecordingMetaculusClient,
    current_question,
    note_member_retry,
    record_llm_call,
)
from main import FallTemplateBot2026


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


def _fake_http_response(status_code: int, text: str = "ok") -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp.url = "https://www.metaculus.com/api/test/"
    resp._content = text.encode("utf-8")
    resp.reason = "OK" if status_code < 400 else "Bad Request"
    return resp


def _make_binary_question(
    question_id: int | None = 1001,
    post_id: int | None = 2001,
    *,
    already_forecasted: bool = False,
    api_json: dict[str, Any] | None = None,
) -> BinaryQuestion:
    if api_json is None:
        history = [{"start_time": 1700000000}] if already_forecasted else []
        api_json = {
            "id": post_id,
            "question": {
                "id": question_id,
                "my_forecasts": {"history": history},
            },
        }
    return BinaryQuestion(
        question_text=f"Question {question_id}?",
        id_of_question=question_id,
        id_of_post=post_id,
        page_url=f"https://www.metaculus.com/questions/{post_id}",
        already_forecasted=already_forecasted,
        api_json=api_json,
    )


def _make_conditional_question(
    question_id: int = 5000,
    post_id: int = 6000,
) -> ConditionalQuestion:
    parent = _make_binary_question(question_id=5001, post_id=6001)
    child = _make_binary_question(question_id=5002, post_id=6002)
    q_yes = _make_binary_question(question_id=5003, post_id=6000)
    q_no = _make_binary_question(question_id=5004, post_id=6000)
    q_yes.conditional_type = "yes"
    q_no.conditional_type = "no"
    return ConditionalQuestion(
        question_text="Conditional?",
        id_of_question=question_id,
        id_of_post=post_id,
        page_url=f"https://www.metaculus.com/questions/{post_id}",
        already_forecasted=False,
        parent=parent,
        child=child,
        question_yes=q_yes,
        question_no=q_no,
        api_json={
            "id": post_id,
            "question": {
                "id": question_id,
                "my_forecasts": {"history": []},
            },
        },
    )


class _IsolatedTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = patch.dict(os.environ, {}, clear=True)
        self._env_patch.start()
        self._connect_patch = patch.object(socket.socket, "connect", _block_network)
        self._connect_patch.start()
        self._connect_ex_patch = patch.object(socket.socket, "connect_ex", _block_network)
        self._connect_ex_patch.start()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.store = ForecastLogStore(self.tmp_path / "log")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()
        self._connect_ex_patch.stop()
        self._connect_patch.stop()
        self._env_patch.stop()

    def _make_client(self) -> RecordingMetaculusClient:
        return RecordingMetaculusClient(
            token="fake-token-12345678",
            sleep_seconds_between_requests=0,
            sleep_jitter_seconds=0,
        )

    def _make_llms(self, *, recording_default: bool = True) -> dict[str, Any]:
        default_cls = RecordingLlm if recording_default else GeneralLlm
        return {
            "default": default_cls(model="test/fake-model", temperature=0.2, allowed_tries=1),
            "parser": GeneralLlm(model="test/fake-parser", temperature=0.0, allowed_tries=1),
            "summarizer": GeneralLlm(
                model="test/fake-summarizer", temperature=0.0, allowed_tries=1
            ),
            "researcher": "no_research",
        }


class LoggedTemplateBot(ForecastLogMixin, FallTemplateBot2026):
    pass


class TestRecordingPrimitives(_IsolatedTestCase):
    def test_recording_client_outside_capture_behaves_like_base(self) -> None:
        client = self._make_client()
        with patch("requests.post", return_value=_fake_http_response(200)) as post_mock:
            client.post_binary_question_prediction(10, 0.4)
            client.post_question_comment(20, "hello")
        self.assertEqual(post_mock.call_count, 2)

        with patch("requests.post", return_value=_fake_http_response(400, "bad")):
            with self.assertRaises(requests.HTTPError):
                client.post_binary_question_prediction(10, 0.4)

    def test_recording_llm_outside_capture_returns_text(self) -> None:
        llm = RecordingLlm(model="test/fake-model", allowed_tries=1)
        fake_resp = TextTokenCostResponse(
            data="Probability: 42%",
            prompt_tokens_used=10,
            completion_tokens_used=5,
            total_tokens_used=15,
            model="test/fake-model",
            cost=0.0,
        )
        with patch.object(GeneralLlm, "_mockable_direct_call_to_model", return_value=fake_resp):
            out = asyncio.run(llm.invoke("prompt"))
        self.assertEqual(out, "Probability: 42%")


class TestEnableValidation(_IsolatedTestCase):
    def test_default_llm_not_recording_raises_type_error(self) -> None:
        bot = LoggedTemplateBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(recording_default=False),
            metaculus_client=self._make_client(),
        )
        with self.assertRaises(TypeError):
            bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")

    def test_publish_with_plain_client_raises_type_error(self) -> None:
        plain_client = MetaculusClient(
            token="fake-token-12345678",
            sleep_seconds_between_requests=0,
            sleep_jitter_seconds=0,
        )
        bot = LoggedTemplateBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=True,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=plain_client,
        )
        with self.assertRaises(TypeError):
            bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")

    def test_bad_slug_raises_value_error(self) -> None:
        bot = LoggedTemplateBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        with self.assertRaises(ValueError):
            bot.enable_forecast_log(self.store, variant="Bad_Slug", run_label="test")
        with self.assertRaises(ValueError):
            bot.enable_forecast_log(
                self.store, variant="variant-a", run_label="test", account="Bad User"
            )
        with self.assertRaises(ValueError):
            bot.enable_forecast_log(self.store, variant="variant-a\n", run_label="test")
        with self.assertRaises(ValueError):
            bot.enable_forecast_log(
                self.store, variant="variant-a", run_label="test", account="main\n"
            )

    def test_forecast_questions_without_enabling_raises_runtime_error(self) -> None:
        bot = LoggedTemplateBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        with self.assertRaises(RuntimeError):
            asyncio.run(bot.forecast_questions([_make_binary_question()]))


class TestForecastLogMixin(_IsolatedTestCase):
    def test_one_member_fails_degraded_forecast(self) -> None:
        calls = {"n": 0}

        class PartialFailBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                calls["n"] += 1
                idx = calls["n"]
                if idx == 2:
                    raise RuntimeError("member boom")
                val = 0.2 if idx == 1 else 0.4
                return ReasonedPrediction(prediction_value=val, reasoning=f"reason-{idx}")

        bot = PartialFailBot(
            research_reports_per_question=1,
            predictions_per_research_report=3,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")
        reports = asyncio.run(bot.forecast_questions([_make_binary_question(101, 201)]))
        self.assertEqual(len(reports), 1)

        records = self.store.read_forecasts().records
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec.status, "ok")
        self.assertEqual(rec.members_configured, 3)
        self.assertEqual(rec.members_used, 2)
        self.assertEqual(rec.aggregation, "median(2 of 3)")
        self.assertEqual(len(rec.members), 3)
        self.assertEqual([m.status for m in rec.members].count("error"), 1)
        self.assertEqual([m.status for m in rec.members].count("ok"), 2)
        self.assertEqual(rec.submit_status, "dry_run")
        self.assertAlmostEqual(rec.payload["probability_yes"], 0.3, places=6)  # type: ignore[index]

    def test_all_members_fail_logs_and_reraises(self) -> None:
        class AllFailBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                raise RuntimeError("all failed")

        bot = AllFailBot(
            research_reports_per_question=1,
            predictions_per_research_report=3,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")
        with self.assertRaises(ExceptionGroup):
            asyncio.run(
                bot.forecast_questions([_make_binary_question(102, 202)], return_exceptions=False)
            )

        records = self.store.read_forecasts().records
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec.status, "failed")
        self.assertIsNone(rec.payload)
        self.assertIsNone(rec.payload_problems)
        self.assertEqual(rec.submit_status, "not_attempted")
        self.assertEqual(rec.members_used, 0)
        self.assertEqual(len(rec.members), 3)

    def test_forecast_post_fails_http_400(self) -> None:
        class SimpleBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                return ReasonedPrediction(prediction_value=0.35, reasoning="ok")

        bot = SimpleBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=True,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")

        with patch("requests.post", return_value=_fake_http_response(400, "invalid")):
            results = asyncio.run(
                bot.forecast_questions([_make_binary_question(103, 203)], return_exceptions=True)
            )
        self.assertIsInstance(results[0], BaseException)
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.status, "failed")
        self.assertEqual(rec.submit_status, "failed")
        self.assertEqual(rec.payload, {"probability_yes": 0.35})
        self.assertEqual(rec.comment_status, "not_attempted")
        self.assertIsNotNone(rec.submit_error)

    def test_comment_fails_after_good_forecast_post(self) -> None:
        class SimpleBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                return ReasonedPrediction(prediction_value=0.45, reasoning="ok")

        bot = SimpleBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=True,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")

        responses = iter(
            [
                _fake_http_response(200, "{}"),
                _fake_http_response(400, "comment rejected"),
            ]
        )
        with patch("requests.post", side_effect=lambda *a, **kw: next(responses)):
            results = asyncio.run(
                bot.forecast_questions([_make_binary_question(104, 204)], return_exceptions=True)
            )
        self.assertIsInstance(results[0], BaseException)
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.status, "failed")
        self.assertEqual(rec.submit_status, "submitted")
        self.assertIsNotNone(rec.submitted_at)
        self.assertEqual(rec.comment_status, "failed")

    def test_concurrent_group_questions_stay_isolated(self) -> None:
        probs = {301: 0.15, 302: 0.55, 303: 0.85}

        class ConcurrentBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                await asyncio.sleep(0.01)
                p = probs[question.id_of_question]  # type: ignore[index]
                return ReasonedPrediction(
                    prediction_value=p, reasoning=f"for-{question.id_of_question}"
                )

        bot = ConcurrentBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")
        questions = [
            _make_binary_question(301, 900),
            _make_binary_question(302, 900),
            _make_binary_question(303, 900),
        ]
        reports = asyncio.run(bot.forecast_questions(questions))
        self.assertEqual(len(reports), 3)

        records = self.store.read_forecasts().records
        self.assertEqual(len(records), 3)
        by_qid = {r.question_id: r for r in records}
        for qid, expected_p in probs.items():
            self.assertEqual(by_qid[qid].post_id, 900)
            self.assertEqual(by_qid[qid].payload, {"probability_yes": expected_p})

    def test_skipped_previously_forecasted_question(self) -> None:
        class SimpleBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                return ReasonedPrediction(prediction_value=0.5, reasoning="r")

        bot = SimpleBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            skip_previously_forecasted_questions=True,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")
        q_skipped = _make_binary_question(401, 501, already_forecasted=True)
        q_open = _make_binary_question(402, 502, already_forecasted=False)
        asyncio.run(bot.forecast_questions([q_skipped, q_open]))

        events = self.store.read_events().records
        started = next(e for e in events if e.event == "run_started")
        self.assertEqual(started.data["skipped_question_ids"], [401])
        self.assertEqual(started.data["question_ids"], [402])

        records = self.store.read_forecasts().records
        self.assertEqual([r.question_id for r in records], [402])

    def test_disk_error_never_costs_forecast(self) -> None:
        class SimpleBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                return ReasonedPrediction(prediction_value=0.6, reasoning="r")

        bot = SimpleBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")

        with (
            patch.object(self.store, "append_forecast", side_effect=OSError("disk full")),
            self.assertLogs("forecast_log.recorder", level=logging.ERROR) as logs,
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary_question(410, 510)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(bot.log_failures, 1)
        self.assertTrue(any("FORECAST_LOG_FAILURE" in line for line in logs.output))

    def test_parser_fails_keeps_reply_and_cost(self) -> None:
        async def fake_direct_call(self_llm: GeneralLlm, prompt: Any) -> TextTokenCostResponse:
            MonetaryCostManager.increase_current_usage_in_parent_managers(0.01)
            return TextTokenCostResponse(
                data="Detailed reasoning ending in Probability: 70%",
                prompt_tokens_used=20,
                completion_tokens_used=10,
                total_tokens_used=30,
                model=self_llm.model,
                cost=0.01,
            )

        bot = LoggedTemplateBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")

        with (
            patch.object(GeneralLlm, "_mockable_direct_call_to_model", new=fake_direct_call),
            patch("main.structure_output", side_effect=ValueError("unparseable")),
        ):
            results = asyncio.run(
                bot.forecast_questions([_make_binary_question(420, 520)], return_exceptions=True)
            )
        self.assertIsInstance(results[0], BaseException)
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.status, "failed")
        self.assertEqual(len(rec.members), 1)
        member = rec.members[0]
        self.assertEqual(member.status, "error")
        self.assertEqual(member.error_stage, "after_llm")
        self.assertIsNotNone(member.reasoning_sha256)
        assert member.reasoning_sha256 is not None
        self.assertEqual(
            self.store.load_text(member.reasoning_sha256),
            "Detailed reasoning ending in Probability: 70%",
        )
        self.assertIsNotNone(rec.cost_usd)
        assert rec.cost_usd is not None
        self.assertAlmostEqual(rec.cost_usd, 0.01, places=6)

    def test_model_fails_sets_error_stage_llm(self) -> None:
        async def failing_direct_call(self_llm: GeneralLlm, prompt: Any) -> TextTokenCostResponse:
            raise RuntimeError("provider 503")

        bot = LoggedTemplateBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")

        with patch.object(GeneralLlm, "_mockable_direct_call_to_model", new=failing_direct_call):
            results = asyncio.run(
                bot.forecast_questions([_make_binary_question(421, 521)], return_exceptions=True)
            )
        self.assertIsInstance(results[0], BaseException)
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.status, "failed")
        self.assertEqual(len(rec.members), 1)
        self.assertEqual(rec.members[0].error_stage, "llm")
        self.assertIsNone(rec.members[0].reasoning_sha256)

    def test_killed_after_posting_preserves_submit_events(self) -> None:
        class SimpleBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                return ReasonedPrediction(prediction_value=0.72, reasoning="r")

        bot = SimpleBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=True,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")

        with (
            patch("requests.post", return_value=_fake_http_response(200, "{}")),
            patch.object(self.store, "append_forecast", side_effect=OSError("simulated kill")),
            self.assertLogs("forecast_log.recorder", level=logging.ERROR),
        ):
            asyncio.run(bot.forecast_questions([_make_binary_question(430, 530)]))

        self.assertEqual(self.store.read_forecasts().records, [])
        events = self.store.read_events().records
        started = [e for e in events if e.event == "submit_started"]
        succeeded = [e for e in events if e.event == "submit_succeeded"]
        self.assertEqual(len(started), 1)
        self.assertEqual(started[0].question_id, 430)
        self.assertEqual(started[0].data, {"payload": {"probability_yes": 0.72}})
        self.assertEqual(len(succeeded), 1)
        self.assertEqual(succeeded[0].question_id, 430)

    def test_fetch_fails_logs_event_and_reraises(self) -> None:
        client = self._make_client()
        bot = LoggedTemplateBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=client,
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")

        with patch.object(
            client,
            "get_all_open_questions_from_tournament",
            side_effect=RuntimeError("api outage"),
        ):
            with self.assertRaises(RuntimeError):
                asyncio.run(bot.forecast_on_tournament("bot-testing-area"))

        events = self.store.read_events().records
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event, "fetch_failed")
        self.assertEqual(events[0].data["tournament_id"], "bot-testing-area")
        self.assertIn("api outage", events[0].data["error"])

    def test_error_with_siblings_finishes_slow_sibling_before_raising(self) -> None:
        class SiblingBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                if question.id_of_question == 440:
                    raise RuntimeError("fast fail")
                await asyncio.sleep(0.05)
                return ReasonedPrediction(prediction_value=0.4, reasoning="slow ok")

        bot = SiblingBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")

        q_fail = _make_binary_question(440, 540)
        q_slow = _make_binary_question(441, 541)
        with self.assertRaises(ExceptionGroup):
            asyncio.run(bot.forecast_questions([q_fail, q_slow], return_exceptions=False))

        records = self.store.read_forecasts().records
        self.assertEqual({r.question_id for r in records}, {440, 441})
        by_qid = {r.question_id: r for r in records}
        self.assertEqual(by_qid[440].status, "failed")
        self.assertEqual(by_qid[441].status, "ok")

        finished = next(e for e in self.store.read_events().records if e.event == "run_finished")
        self.assertEqual(finished.data["ok"], 1)
        self.assertEqual(finished.data["failed"], 1)
        self.assertEqual(finished.data["cancelled"], 0)
        self.assertEqual(finished.data["no_record"], 0)

    def test_conditional_dry_run_and_published(self) -> None:
        class CondBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                return ReasonedPrediction(prediction_value=0.55, reasoning="sub")

        # Dry run
        bot_dry = CondBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot_dry.enable_forecast_log(self.store, variant="variant-b", run_label="dry")
        asyncio.run(bot_dry.forecast_questions([_make_conditional_question()]))

        dry_rec = self.store.read_forecasts().records[0]
        self.assertEqual(dry_rec.question_type, "conditional")
        self.assertEqual(len(dry_rec.members), 1)
        self.assertEqual(dry_rec.members_used, 1)
        self.assertIsNone(dry_rec.payload)
        self.assertIsNone(dry_rec.payload_problems)
        self.assertIsNone(dry_rec.aggregation)
        self.assertEqual(dry_rec.submit_status, "dry_run")

        # Published
        store_pub = ForecastLogStore(self.tmp_path / "log_pub")
        bot_pub = CondBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=True,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot_pub.enable_forecast_log(store_pub, variant="variant-b", run_label="pub")
        with patch("requests.post", return_value=_fake_http_response(200, "{}")):
            asyncio.run(bot_pub.forecast_questions([_make_conditional_question()]))

        pub_rec = store_pub.read_forecasts().records[0]
        self.assertEqual(len(pub_rec.members), 1)
        self.assertEqual(pub_rec.members_used, 1)
        self.assertIsNone(pub_rec.payload)
        self.assertEqual(pub_rec.submit_status, "submitted")
        self.assertEqual(pub_rec.comment_status, "posted")

        # Verify config_hash matches between dry run and publish run
        self.assertEqual(dry_rec.config_hash, pub_rec.config_hash)

    def test_unreadable_my_forecasts_sets_null_and_warns(self) -> None:
        class SimpleBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                return ReasonedPrediction(prediction_value=0.5, reasoning="r")

        bot = SimpleBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")
        q = _make_binary_question(
            450,
            550,
            api_json={"id": 550, "question": {"id": 450}},
        )
        with self.assertLogs("forecast_log.recorder", level=logging.WARNING) as logs:
            asyncio.run(bot.forecast_questions([q]))

        rec = self.store.read_forecasts().records[0]
        self.assertIsNone(rec.already_forecasted)
        self.assertTrue(any("my_forecasts" in line for line in logs.output))

    def test_missing_question_id_still_forecasts_and_counts_log_failure(self) -> None:
        class SimpleBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                return ReasonedPrediction(prediction_value=0.5, reasoning="r")

        bot = SimpleBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")
        q = _make_binary_question(None, 560)
        with self.assertLogs("forecast_log.recorder", level=logging.ERROR):
            reports = asyncio.run(bot.forecast_questions([q]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(bot.log_failures, 1)
        self.assertEqual(self.store.read_forecasts().records, [])
        finished = next(e for e in self.store.read_events().records if e.event == "run_finished")
        self.assertEqual(finished.data["no_record"], 1)

    def test_source_hash_and_archived_sources(self) -> None:
        class SimpleBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                return ReasonedPrediction(prediction_value=0.5, reasoning="r")

        bot = SimpleBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")
        asyncio.run(bot.forecast_questions([_make_binary_question(460, 560)]))

        started = next(e for e in self.store.read_events().records if e.event == "run_started")
        self.assertIsNotNone(started.data["source_hash"])
        self.assertEqual(len(started.data["source_hash"]), 12)
        sources = started.data["sources"]
        self.assertIn("main.py", sources)
        self.assertNotIn("forecast_log/recorder.py", sources)
        self.assertIn("FallTemplateBot2026", self.store.load_text(sources["main.py"]))


class _SimpleBinaryBot(LoggedTemplateBot):
    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        return ReasonedPrediction(prediction_value=0.61, reasoning="test reasoning")


class TestLoggingFaultTolerance(_IsolatedTestCase):
    def _build_publishing_bot(self, llms: dict[str, Any] | None = None) -> _SimpleBinaryBot:
        bot = _SimpleBinaryBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=True,
            enable_summarize_research=False,
            llms=llms or self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")
        return bot

    def test_non_json_llm_option_continues_and_posts(self) -> None:
        llms = self._make_llms()
        llms["default"] = RecordingLlm(
            model="test/fake-model",
            temperature=0.2,
            allowed_tries=1,
            response_format=object(),
        )
        bot = self._build_publishing_bot(llms=llms)

        with (
            patch("requests.post", return_value=_fake_http_response(200, "{}")) as post_mock,
            self.assertLogs("forecast_log.recorder", level=logging.ERROR) as logs,
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary_question(601, 701)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        self.assertGreaterEqual(bot.log_failures, 1)
        self.assertTrue(any("FORECAST_LOG_FAILURE" in line for line in logs.output))

        started = next(e for e in self.store.read_events().records if e.event == "run_started")
        self.assertEqual(started.data["config_hash"], "unknown")
        self.assertIn("error", started.data["config"])
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.config_hash, "unknown")
        self.assertEqual(rec.submit_status, "submitted")

    def test_snapshot_failure_uses_empty_dict_and_null_payload_problems(self) -> None:
        bot = self._build_publishing_bot()

        with (
            patch("requests.post", return_value=_fake_http_response(200, "{}")) as post_mock,
            patch(
                "forecast_log.recorder.question_snapshot",
                side_effect=RuntimeError("snapshot boom"),
            ),
            self.assertLogs("forecast_log.recorder", level=logging.ERROR) as logs,
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary_question(602, 702)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        self.assertGreaterEqual(bot.log_failures, 1)
        self.assertTrue(any("FORECAST_LOG_FAILURE" in line for line in logs.output))

        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.question, {})
        self.assertIsNone(rec.payload_problems)
        self.assertEqual(rec.submit_status, "submitted")

    def test_already_forecasted_failure_sets_null_and_posts(self) -> None:
        bot = self._build_publishing_bot()

        with (
            patch("requests.post", return_value=_fake_http_response(200, "{}")) as post_mock,
            patch(
                "forecast_log.recorder.read_already_forecasted",
                side_effect=RuntimeError("af boom"),
            ),
            self.assertLogs("forecast_log.recorder", level=logging.ERROR) as logs,
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary_question(603, 703)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        self.assertGreaterEqual(bot.log_failures, 1)
        self.assertTrue(any("FORECAST_LOG_FAILURE" in line for line in logs.output))

        rec = self.store.read_forecasts().records[0]
        self.assertIsNone(rec.already_forecasted)
        self.assertEqual(rec.submit_status, "submitted")

    def test_payload_problems_failure_sets_null_and_posts(self) -> None:
        bot = self._build_publishing_bot()

        with (
            patch("requests.post", return_value=_fake_http_response(200, "{}")) as post_mock,
            patch(
                "forecast_log.recorder.payload_problems",
                side_effect=RuntimeError("problems boom"),
            ),
            self.assertLogs("forecast_log.recorder", level=logging.ERROR) as logs,
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary_question(604, 704)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        self.assertGreaterEqual(bot.log_failures, 1)
        self.assertTrue(any("FORECAST_LOG_FAILURE" in line for line in logs.output))

        rec = self.store.read_forecasts().records[0]
        self.assertIsNone(rec.payload_problems)
        self.assertEqual(rec.submit_status, "submitted")

    def test_researcher_name_failure_uses_unknown_and_posts(self) -> None:
        bot = self._build_publishing_bot()
        orig_to_model_name = GeneralLlm.to_model_name
        calls = {"n": 0}

        def fail_first_only(value: Any) -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("model name boom")
            return orig_to_model_name(value)

        with (
            patch("requests.post", return_value=_fake_http_response(200, "{}")) as post_mock,
            patch.object(GeneralLlm, "to_model_name", side_effect=fail_first_only),
            self.assertLogs("forecast_log.recorder", level=logging.ERROR) as logs,
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary_question(605, 705)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        self.assertGreaterEqual(bot.log_failures, 1)
        self.assertTrue(any("FORECAST_LOG_FAILURE" in line for line in logs.output))

        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.research[0].researcher, "unknown")
        self.assertEqual(rec.submit_status, "submitted")

    def test_record_building_failure_logs_payload_and_submit_status(self) -> None:
        bot = self._build_publishing_bot()

        with (
            patch("requests.post", return_value=_fake_http_response(200, "{}")) as post_mock,
            patch(
                "forecast_log.recorder.ForecastRecord",
                side_effect=RuntimeError("record boom"),
            ),
            self.assertLogs("forecast_log.recorder", level=logging.ERROR) as logs,
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary_question(606, 706)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        self.assertGreaterEqual(bot.log_failures, 1)
        self.assertEqual(self.store.read_forecasts().records, [])
        self.assertTrue(
            any(
                "FORECAST_LOG_FAILURE" in line
                and "submit_status=submitted" in line
                and '"probability_yes": 0.61' in line
                for line in logs.output
            )
        )

    def test_payload_copy_failure_in_recording_client_still_posts(self) -> None:
        bot = self._build_publishing_bot()

        with (
            patch("requests.post", return_value=_fake_http_response(200, "{}")) as post_mock,
            patch(
                "forecast_log.recorder.copy.deepcopy",
                side_effect=RuntimeError("deepcopy boom"),
            ),
            self.assertLogs("forecast_log.recorder", level=logging.ERROR) as logs,
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary_question(607, 707)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        self.assertGreaterEqual(bot.log_failures, 1)
        self.assertTrue(any("FORECAST_LOG_FAILURE" in line for line in logs.output))
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.submit_status, "submitted")

    def test_fallback_run_context_config_failure_still_posts(self) -> None:
        llms = self._make_llms()
        llms["default"] = RecordingLlm(
            model="test/fake-model",
            temperature=0.2,
            allowed_tries=1,
            response_format=object(),
        )
        bot = self._build_publishing_bot(llms=llms)

        with (
            patch("requests.post", return_value=_fake_http_response(200, "{}")) as post_mock,
            self.assertLogs("forecast_log.recorder", level=logging.ERROR) as logs,
        ):
            report = asyncio.run(bot._run_individual_question(_make_binary_question(608, 708)))

        self.assertIsNotNone(report)
        self.assertEqual(post_mock.call_count, 2)
        self.assertGreaterEqual(bot.log_failures, 1)
        self.assertTrue(any("FORECAST_LOG_FAILURE" in line for line in logs.output))
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.config_hash, "unknown")
        self.assertEqual(rec.submit_status, "submitted")

    def test_code_identity_unexpected_error_counts_log_failure(self) -> None:
        bot = self._build_publishing_bot()

        with (
            patch("requests.post", return_value=_fake_http_response(200, "{}")) as post_mock,
            patch.object(Path, "read_bytes", side_effect=OSError("unreadable file")),
            self.assertLogs("forecast_log.recorder", level=logging.ERROR) as logs,
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary_question(609, 709)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        self.assertGreaterEqual(bot.log_failures, 1)
        self.assertTrue(any("FORECAST_LOG_FAILURE" in line for line in logs.output))
        started = next(e for e in self.store.read_events().records if e.event == "run_started")
        self.assertIsNone(started.data["source_hash"])

    def test_missing_git_keeps_source_hash_null_without_log_failure(self) -> None:
        bot = self._build_publishing_bot()

        with (
            patch("requests.post", return_value=_fake_http_response(200, "{}")) as post_mock,
            patch("forecast_log.recorder._run_git", return_value=None),
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary_question(610, 710)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        self.assertEqual(bot.log_failures, 0)
        started = next(e for e in self.store.read_events().records if e.event == "run_started")
        self.assertIsNone(started.data["source_hash"])
        self.assertIsNone(started.data["code_version"])
        self.assertIsNone(started.data["code_dirty"])

    def test_record_llm_call_retry_and_text_store_failure_guarded(self) -> None:
        seen_question_ids: list[int | None] = []

        class CallLoggingBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                q = current_question()
                seen_question_ids.append(q.id_of_question if q else None)
                record_llm_call(
                    LlmCall(
                        role="default",
                        member=None,
                        member_try=None,
                        model="gemini/gemma-4-31b-it",
                        response_model=None,
                        provider=None,
                        link=0,
                        attempt=1,
                        started_at="2026-12-22T00:00:00+00:00",
                        seconds=0.5,
                        outcome="server",
                        finish_reason=None,
                        http_status=503,
                        prompt_tokens=None,
                        completion_tokens=None,
                        reply_sha256=None,
                        error="503",
                    ),
                    reply_text=None,
                )
                note_member_retry(ValueError("first parse failed"))
                record_llm_call(
                    LlmCall(
                        role="default",
                        member=None,
                        member_try=None,
                        model="gemini/gemma-4-26b-a4b-it",
                        response_model="gemma-4-26b-a4b-it",
                        provider=None,
                        link=1,
                        attempt=1,
                        started_at="2026-12-22T00:00:01+00:00",
                        seconds=0.4,
                        outcome="ok",
                        finish_reason="stop",
                        http_status=200,
                        prompt_tokens=10,
                        completion_tokens=5,
                        reply_sha256=None,
                        error=None,
                    ),
                    reply_text="fallback reply text",
                )
                return ReasonedPrediction(prediction_value=0.42, reasoning="fallback reply text")

        bot = CallLoggingBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.deferred_question_ids = [999]
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")
        reports = asyncio.run(bot.forecast_questions([_make_binary_question(611, 711)]))
        self.assertEqual(len(reports), 1)
        self.assertEqual(seen_question_ids, [611])

        started = next(e for e in self.store.read_events().records if e.event == "run_started")
        self.assertEqual(started.data["deferred_question_ids"], [999])

        rec = self.store.read_forecasts().records[0]
        assert rec.llm_calls is not None
        self.assertEqual(len(rec.llm_calls), 2)
        self.assertEqual(rec.llm_calls[0].member, 0)
        self.assertEqual(rec.llm_calls[0].member_try, 1)
        self.assertEqual(rec.llm_calls[1].member, 0)
        self.assertEqual(rec.llm_calls[1].member_try, 2)
        self.assertIsNotNone(rec.llm_calls[1].reply_sha256)
        self.assertEqual(rec.members[0].member, 0)
        self.assertEqual(rec.members[0].model, "gemini/gemma-4-26b-a4b-it")
        self.assertEqual(rec.members[0].link, 1)
        self.assertEqual(rec.members[0].tries, 2)
        self.assertEqual(rec.members[0].earlier_errors, ["ValueError: first parse failed"])

        # Text store raising inside record_llm_call must not fail the forecast
        store2 = ForecastLogStore(self.tmp_path / "log2")
        bot2 = CallLoggingBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot2.enable_forecast_log(store2, variant="variant-a", run_label="test")
        with (
            patch.object(store2, "save_text", side_effect=OSError("texts full")),
            self.assertLogs("forecast_log.recorder", level=logging.ERROR),
        ):
            reports2 = asyncio.run(bot2.forecast_questions([_make_binary_question(612, 712)]))
        self.assertEqual(len(reports2), 1)
        self.assertGreaterEqual(bot2.log_failures, 1)

    def test_run_metadata_question_cost_and_record_event(self) -> None:
        from forecast_log import LlmCall, record_event, record_llm_call

        class CostBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                record_llm_call(
                    LlmCall(
                        role="default",
                        member=None,
                        member_try=None,
                        model="gemini/gemma-4-31b-it",
                        response_model=None,
                        provider=None,
                        link=0,
                        attempt=1,
                        started_at="2026-12-22T00:00:00+00:00",
                        seconds=1.0,
                        outcome="ok",
                        finish_reason="stop",
                        http_status=200,
                        prompt_tokens=10,
                        completion_tokens=5,
                        reply_sha256=None,
                        error=None,
                        cost_usd=None,
                        cost_source="assumed_free",
                    )
                )
                record_llm_call(
                    LlmCall(
                        role="parser",
                        member=None,
                        member_try=None,
                        model="openrouter/google/gemma-4-26b-a4b-it:free",
                        response_model=None,
                        provider=None,
                        link=2,
                        attempt=1,
                        started_at="2026-12-22T00:00:01+00:00",
                        seconds=0.5,
                        outcome="ok",
                        finish_reason="stop",
                        http_status=200,
                        prompt_tokens=10,
                        completion_tokens=5,
                        reply_sha256=None,
                        error=None,
                        cost_usd=0.0015,
                        cost_source="reported",
                        reasoning_tokens=12,
                    )
                )
                # An upper bound, not a charge: the cost of the record must leave it out
                record_llm_call(
                    LlmCall(
                        role="default",
                        member=None,
                        member_try=None,
                        model="openrouter/z-ai/glm-5.3",
                        response_model=None,
                        provider=None,
                        link=0,
                        attempt=1,
                        started_at="2026-12-22T00:00:02+00:00",
                        seconds=180.0,
                        outcome="timeout",
                        finish_reason=None,
                        http_status=None,
                        prompt_tokens=None,
                        completion_tokens=None,
                        reply_sha256=None,
                        error="timeout",
                        cost_usd=0.048205,
                        cost_source="reserved",
                    )
                )
                record_event(
                    "money_alarm",
                    {"model": "openrouter/google/gemma-4-26b-a4b-it:free", "usd": 0.0015},
                )
                return ReasonedPrediction(prediction_value=0.55, reasoning="ok")

        bot = CostBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.run_metadata = {
            "name": "baseline-noresearch",
            "file_sha256": "abc123",
            "identity": {"members": 5},
            "operation": {"max_usd_per_run": 0.0},
            "operation_hash": "0a1b2c3d4e5f",
        }
        bot.enable_forecast_log(self.store, variant="baseline-noresearch", run_label="test")
        asyncio.run(bot.forecast_questions([_make_binary_question(620, 720)]))

        events = self.store.read_events().records
        started = next(e for e in events if e.event == "run_started")
        self.assertEqual(started.data["profile"]["name"], "baseline-noresearch")
        self.assertEqual(started.data["profile"]["operation_hash"], "0a1b2c3d4e5f")
        alarms = [e for e in events if e.event == "money_alarm"]
        self.assertEqual(len(alarms), 1)
        self.assertEqual(alarms[0].question_id, 620)
        self.assertAlmostEqual(alarms[0].data["usd"], 0.0015, places=9)

        rec = self.store.read_forecasts().records[0]
        self.assertIsNotNone(rec.cost_usd)
        self.assertAlmostEqual(rec.cost_usd or 0.0, 0.0015, places=9)
        assert rec.llm_calls is not None
        self.assertEqual(rec.llm_calls[1].reasoning_tokens, 12)

    def test_record_event_return_value_and_note_held_validation(self) -> None:
        from forecast_log import note_held, record_event

        # Outside scope: record_event returns False; note_held validates value even outside scope
        self.assertFalse(record_event("release_decision", {"publish": True}))
        with self.assertRaises(ValueError):
            note_held("invalid_status")
        note_held("postponed")  # no-op outside scope

        write_results: list[bool] = []

        class EventCheckBot(LoggedTemplateBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                write_results.append(record_event("custom_ok", {"k": 1}))
                with patch.object(self.store_ref, "append_event", side_effect=OSError("disk full")):
                    write_results.append(record_event("custom_fail", {"k": 2}))
                return ReasonedPrediction(prediction_value=0.5, reasoning="ok")

        bot = EventCheckBot(
            research_reports_per_question=1,
            predictions_per_research_report=1,
            publish_reports_to_metaculus=False,
            enable_summarize_research=False,
            llms=self._make_llms(),
            metaculus_client=self._make_client(),
        )
        bot.store_ref = self.store  # type: ignore[attr-defined]
        bot.enable_forecast_log(self.store, variant="variant-a", run_label="test")
        with self.assertLogs("forecast_log.recorder", level=logging.ERROR):
            asyncio.run(bot.forecast_questions([_make_binary_question(621, 721)]))

        self.assertEqual(write_results, [True, False])
        self.assertGreaterEqual(bot.log_failures, 1)


if __name__ == "__main__":
    unittest.main()
