from __future__ import annotations

import asyncio
import json
import os
import socket
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import requests
from forecasting_tools.data_models.forecast_report import ReasonedPrediction
from forecasting_tools.data_models.multiple_choice_report import (
    PredictedOption,
    PredictedOptionList,
)
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    ConditionalQuestion,
    DateQuestion,
    DiscreteQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from litellm.files.main import ModelResponse

from bot_runtime.bot import (
    GuardedMetaculusClient,
    InvalidForecast,
    RoboBot,
    build_bot,
)
from bot_runtime.profiles import Profile, load_profiles, required_members, run_metadata
from bot_runtime.resilient_llm import ModelPool, ResilientLlm
from bot_runtime.settings import REQUIRED_SUCCESSFUL_PREDICTIONS
from forecast_log import ForecastLogStore, config_hash, degraded_reasons
from tests.bot_runtime.test_resilient_llm import FakeClock, _make_response

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_PROFILES_PATH = REPO_ROOT / "bot_profiles.toml"
_DEFAULT_BOOK = load_profiles(REAL_PROFILES_PATH)
_DEFAULT_PROFILE: Profile = _DEFAULT_BOOK.profiles[_DEFAULT_BOOK.default_profile]


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


def _fake_http(status_code: int = 200, text: str = "{}") -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp.url = "https://www.metaculus.com/api/test/"
    resp._content = text.encode("utf-8")
    resp.reason = "OK" if status_code < 400 else "Bad Request"
    return resp


class _InstantAsyncio:
    @staticmethod
    async def sleep(delay: float) -> None:
        return None


def _base_now() -> datetime:
    return datetime(2027, 1, 1, 12, 0, 0, tzinfo=UTC)


def _make_binary(
    qid: int = 1001,
    post_id: int = 2001,
    *,
    close_time: datetime | None = None,
    already_forecasted: bool = False,
    slugs: list[str] | None = None,
    api_json: dict[str, Any] | None = None,
) -> BinaryQuestion:
    if api_json is None:
        history = [{"start_time": 1700000000}] if already_forecasted else []
        api_json = {
            "id": post_id,
            "question": {"id": qid, "my_forecasts": {"history": history}},
        }
    return BinaryQuestion(
        question_text=f"Will event {qid} happen?",
        id_of_question=qid,
        id_of_post=post_id,
        page_url=f"https://www.metaculus.com/questions/{post_id}",
        tournament_slugs=slugs if slugs is not None else ["bot-testing-area"],
        close_time=close_time,
        already_forecasted=already_forecasted,
        api_json=api_json,
    )


class _IsolatedBotTest(unittest.TestCase):
    def setUp(self) -> None:
        self._env = patch.dict(
            os.environ,
            {
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "METACULUS_TOKEN": "fake-token-12345678",
                "GEMINI_API_KEY": "fake-gemini-12345678",
                "OPENROUTER_API_KEY": "fake-openrouter-12345678",
            },
            clear=True,
        )
        self._env.start()
        self._c1 = patch.object(socket.socket, "connect", _block_network)
        self._c2 = patch.object(socket.socket, "connect_ex", _block_network)
        self._c1.start()
        self._c2.start()
        self._misc_asyncio = patch("forecasting_tools.util.misc.asyncio", _InstantAsyncio)
        self._misc_asyncio.start()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.store = ForecastLogStore(self.tmp_path / "log")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()
        self._misc_asyncio.stop()
        self._c2.stop()
        self._c1.stop()
        self._env.stop()

    def _make_bot(
        self,
        *,
        publish: bool = False,
        reforecast: bool = False,
        max_questions: int | None = None,
        clock: FakeClock | None = None,
        now_fn: Any = _base_now,
        bot_cls: type[RoboBot] = RoboBot,
        predictions_per_question: int = 5,
        research_budget_s: float = 180.0,
        profile: Profile = _DEFAULT_PROFILE,
    ) -> tuple[RoboBot, FakeClock]:
        fc = clock or FakeClock()
        pool = ModelPool(clock=fc.now, sleep=fc.sleep, random=lambda: 0.0)
        client = GuardedMetaculusClient(
            token="fake-token-12345678",
            sleep_seconds_between_requests=0,
            sleep_jitter_seconds=0,
        )
        llms: dict[str, Any] = {
            "default": ResilientLlm(
                "default", profile.forecast, pool, temperature=profile.forecast_temperature
            ),
            "parser": ResilientLlm(
                "parser", profile.parser, pool, temperature=profile.parser_temperature
            ),
            "summarizer": ResilientLlm(
                "summarizer", profile.parser, pool, temperature=profile.parser_temperature
            ),
            "researcher": profile.researcher,
        }
        bot = bot_cls(
            research_reports_per_question=1,
            predictions_per_research_report=predictions_per_question,
            use_research_summary_to_forecast=False,
            publish_reports_to_metaculus=publish,
            skip_previously_forecasted_questions=not reforecast,
            enable_summarize_research=False,
            extra_metadata_in_explanation=False,
            required_successful_predictions=REQUIRED_SUCCESSFUL_PREDICTIONS,
            llms=llms,
            metaculus_client=client,
        )
        bot.configure_runtime(
            pool=pool,
            max_questions=max_questions,
            max_calls_per_question=30 * predictions_per_question,
            members_to_stop_rounds=required_members(predictions_per_question),
            research_budget_s=research_budget_s,
            utc_now=now_fn,
        )
        bot.enable_forecast_log(self.store, variant=profile.name, run_label="test")
        return bot, fc


class TestRoboBotRobustness(_IsolatedBotTest):
    def test_build_bot_configures_all_roles_and_disables_summarizing(self) -> None:
        meta = run_metadata(_DEFAULT_BOOK, _DEFAULT_PROFILE)
        bot = build_bot(
            profile=_DEFAULT_PROFILE,
            run_metadata=meta,
            publish=False,
            reforecast=False,
            max_questions=2,
            store=self.store,
            run_label="test",
        )
        self.assertFalse(bot.enable_summarize_research)
        self.assertFalse(bot.extra_metadata_in_explanation)
        self.assertIsInstance(bot.get_llm("default"), ResilientLlm)
        self.assertIsInstance(bot.get_llm("parser"), ResilientLlm)
        self.assertIsInstance(bot.get_llm("summarizer"), ResilientLlm)
        self.assertEqual(bot.get_llm("researcher"), "no_research")
        self.assertEqual(bot.run_metadata["name"], "baseline-noresearch")

    def test_google_hangs_openrouter_answers_in_60s_posts_before_1200s(self) -> None:
        bot, fc = self._make_bot(publish=True)

        async def google_hangs_or_ok(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if model.startswith("gemini/"):
                await fc.sleep(10_000.0)
                return _make_response("never")
            await fc.sleep(60.0)
            prompt = messages[0]["content"]
            if "data analyst" in prompt:
                return _make_response('{"prediction_in_decimal": 0.42}', model=model)
            return _make_response("Rationale\nProbability: 42%", model=model)

        with (
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion",
                side_effect=google_hangs_or_ok,
            ),
            patch("requests.post", return_value=_fake_http(200)) as post_mock,
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary(101, 201)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        self.assertLess(fc.now(), 1200.0)
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.submit_status, "submitted")
        self.assertEqual(rec.members_used, 5)
        self.assertIn("fallback_model", degraded_reasons(rec))

    def test_closes_soon_refuses_under_240s_and_posts_within_360s_when_2_hang(self) -> None:
        # 200s until close -> ClosesTooSoon, no model call, record failed
        bot_soon, _ = self._make_bot(publish=True)
        called = {"n": 0}

        async def should_not_run(**kwargs: Any) -> ModelResponse:
            called["n"] += 1
            return _make_response("Probability: 50%")

        q_soon = _make_binary(102, 202, close_time=_base_now() + timedelta(seconds=200))
        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=should_not_run
        ):
            res = asyncio.run(bot_soon.forecast_questions([q_soon], return_exceptions=True))
        self.assertIsInstance(res[0], BaseException)
        self.assertEqual(called["n"], 0)
        self.assertEqual(self.store.read_forecasts().records[0].status, "failed")

        # 480s until close (360s working deadline) with 2 members hanging, 3 fast -> posted within 360s
        store2 = ForecastLogStore(self.tmp_path / "log2")
        fc = FakeClock()
        pool = ModelPool(clock=fc.now, sleep=fc.sleep, random=lambda: 0.0)
        bot2 = RoboBot(
            research_reports_per_question=1,
            predictions_per_research_report=5,
            use_research_summary_to_forecast=False,
            publish_reports_to_metaculus=True,
            skip_previously_forecasted_questions=False,
            enable_summarize_research=False,
            extra_metadata_in_explanation=False,
            required_successful_predictions=0.5,
            llms={
                "default": ResilientLlm(
                    "default", _DEFAULT_PROFILE.forecast, pool, temperature=0.3
                ),
                "parser": ResilientLlm("parser", _DEFAULT_PROFILE.parser, pool, temperature=0.0),
                "summarizer": ResilientLlm(
                    "summarizer", _DEFAULT_PROFILE.parser, pool, temperature=0.0
                ),
                "researcher": "no_research",
            },
            metaculus_client=GuardedMetaculusClient(
                token="fake-token-12345678",
                sleep_seconds_between_requests=0,
                sleep_jitter_seconds=0,
            ),
        )
        bot2.configure_runtime(pool=pool, utc_now=_base_now)
        bot2.enable_forecast_log(store2, variant="variant-a", run_label="test")

        from forecast_log.recorder import _current_member_capture

        async def two_hang_three_ok(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            prompt = messages[0]["content"]
            if "data analyst" in prompt:
                return _make_response('{"prediction_in_decimal": 0.45}', model=model)
            m_cap = _current_member_capture.get()
            if m_cap is not None and m_cap.member_index < 2:
                await fc.sleep(10_000.0)
                return _make_response("never")
            return _make_response("Probability: 45%", model=model)

        q_480 = _make_binary(103, 203, close_time=_base_now() + timedelta(seconds=480))
        with (
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion", side_effect=two_hang_three_ok
            ),
            patch("requests.post", return_value=_fake_http(200)) as post_mock,
        ):
            reports = asyncio.run(bot2.forecast_questions([q_480]))
        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        self.assertLessEqual(fc.now(), 360.0 + 1.0)
        rec2 = store2.read_forecasts().records[0]
        self.assertEqual(rec2.submit_status, "submitted")
        self.assertEqual(rec2.members_used, 3)

    def test_one_question_at_a_time_never_overlaps(self) -> None:
        in_flight: list[int] = []
        max_concurrent = {"val": 0}

        class TrackingBot(RoboBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                qid = question.id_of_question or 0
                in_flight.append(qid)
                max_concurrent["val"] = max(max_concurrent["val"], len(set(in_flight)))
                await asyncio.sleep(0.01)
                in_flight.remove(qid)
                return ReasonedPrediction(prediction_value=0.5, reasoning="ok")

        bot, _ = self._make_bot(bot_cls=TrackingBot, predictions_per_question=2)
        qs = [_make_binary(201, 301), _make_binary(202, 302), _make_binary(203, 303)]
        reports = asyncio.run(bot.forecast_questions(qs))
        self.assertEqual(len(reports), 3)
        self.assertEqual(max_concurrent["val"], 1)

    def test_mc_3_of_5_posts_and_2_of_5_fails(self) -> None:
        def _mc_question(qid: int) -> MultipleChoiceQuestion:
            return MultipleChoiceQuestion(
                question_text=f"Pick {qid}",
                id_of_question=qid,
                id_of_post=qid + 100,
                page_url=f"https://www.metaculus.com/questions/{qid + 100}",
                options=["A", "B"],
                tournament_slugs=["bot-testing-area"],
                already_forecasted=False,
                api_json={
                    "id": qid + 100,
                    "question": {"id": qid, "my_forecasts": {"history": []}},
                },
            )

        bad_count = {"limit": 2}
        member_seq = {"n": 0}

        class McTestBot(RoboBot):
            async def _run_forecast_on_multiple_choice(
                self, question: MultipleChoiceQuestion, research: str
            ) -> ReasonedPrediction[PredictedOptionList]:
                member_seq["n"] += 1
                # Each failing member has 2 tries, so assign bad option by member index
                idx = member_seq["n"]
                if idx <= bad_count["limit"] * 2:
                    opts = PredictedOptionList(
                        predicted_options=[
                            PredictedOption(option_name="WRONG", probability=0.6),
                            PredictedOption(option_name="B", probability=0.4),
                        ]
                    )
                    return ReasonedPrediction(prediction_value=opts, reasoning="bad opt")
                opts = PredictedOptionList(
                    predicted_options=[
                        PredictedOption(option_name="A", probability=0.6),
                        PredictedOption(option_name="B", probability=0.4),
                    ]
                )
                return ReasonedPrediction(prediction_value=opts, reasoning="good opt")

        # 3 of 5 valid -> posted, mean(3 of 5)
        bot_ok, _ = self._make_bot(publish=True, bot_cls=McTestBot, predictions_per_question=5)
        with patch("requests.post", return_value=_fake_http(200)) as post_mock:
            reports = asyncio.run(bot_ok.forecast_questions([_mc_question(301)]))
        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.aggregation, "mean(3 of 5)")
        self.assertEqual(rec.submit_status, "submitted")

        # 2 of 5 valid -> nothing posted, record failed
        bad_count["limit"] = 3
        member_seq["n"] = 0
        store2 = ForecastLogStore(self.tmp_path / "log_mc2")
        bot_fail, _ = self._make_bot(publish=True, bot_cls=McTestBot, predictions_per_question=5)
        bot_fail.enable_forecast_log(store2, variant="variant-a", run_label="test")
        with patch("requests.post", return_value=_fake_http(200)) as post_mock2:
            res = asyncio.run(
                bot_fail.forecast_questions([_mc_question(302)], return_exceptions=True)
            )
        self.assertIsInstance(res[0], BaseException)
        self.assertEqual(post_mock2.call_count, 0)
        self.assertEqual(store2.read_forecasts().records[0].status, "failed")

    def test_all_five_question_types_post_valid_bodies(self) -> None:
        bot, _ = self._make_bot(publish=True, predictions_per_question=5)

        q_bin = _make_binary(401, 501)
        q_mc = MultipleChoiceQuestion(
            question_text="MC?",
            id_of_question=402,
            id_of_post=502,
            page_url="https://www.metaculus.com/questions/502",
            options=["Alpha", "Beta"],
            tournament_slugs=["bot-testing-area"],
            already_forecasted=False,
            api_json={"id": 502, "question": {"id": 402, "my_forecasts": {"history": []}}},
        )
        q_num = NumericQuestion(
            question_text="Num?",
            id_of_question=403,
            id_of_post=503,
            page_url="https://www.metaculus.com/questions/503",
            lower_bound=0.0,
            upper_bound=100.0,
            open_lower_bound=False,
            open_upper_bound=True,
            cdf_size=201,
            tournament_slugs=["bot-testing-area"],
            already_forecasted=False,
            api_json={"id": 503, "question": {"id": 403, "my_forecasts": {"history": []}}},
        )
        q_disc = DiscreteQuestion(
            question_text="Disc?",
            id_of_question=404,
            id_of_post=504,
            page_url="https://www.metaculus.com/questions/504",
            lower_bound=0.0,
            upper_bound=100.0,
            open_lower_bound=False,
            open_upper_bound=True,
            cdf_size=11,
            tournament_slugs=["bot-testing-area"],
            already_forecasted=False,
            api_json={"id": 504, "question": {"id": 404, "my_forecasts": {"history": []}}},
        )
        q_date = DateQuestion(
            question_text="Date?",
            id_of_question=405,
            id_of_post=505,
            page_url="https://www.metaculus.com/questions/505",
            lower_bound=datetime(2027, 1, 1, tzinfo=UTC),
            upper_bound=datetime(2028, 1, 1, tzinfo=UTC),
            open_lower_bound=False,
            open_upper_bound=True,
            cdf_size=201,
            tournament_slugs=["bot-testing-area"],
            already_forecasted=False,
            api_json={"id": 505, "question": {"id": 405, "my_forecasts": {"history": []}}},
        )

        async def fake_all_types(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            prompt = messages[0]["content"]
            if "data analyst" in prompt:
                if "BinaryPrediction" in prompt:
                    return _make_response('{"prediction_in_decimal": 0.35}', model=model)
                if "PredictedOptionList" in prompt:
                    return _make_response(
                        json.dumps(
                            {
                                "predicted_options": [
                                    {"option_name": "Alpha", "probability": 0.6},
                                    {"option_name": "Beta", "probability": 0.4},
                                ]
                            }
                        ),
                        model=model,
                    )
                if "DatePercentile" in prompt:
                    return _make_response(
                        json.dumps(
                            [
                                {"percentile": 0.1, "value": "2027-02-01T00:00:00Z"},
                                {"percentile": 0.2, "value": "2027-03-01T00:00:00Z"},
                                {"percentile": 0.4, "value": "2027-05-01T00:00:00Z"},
                                {"percentile": 0.6, "value": "2027-07-01T00:00:00Z"},
                                {"percentile": 0.8, "value": "2027-09-01T00:00:00Z"},
                                {"percentile": 0.9, "value": "2027-11-01T00:00:00Z"},
                            ]
                        ),
                        model=model,
                    )
                return _make_response(
                    json.dumps(
                        [
                            {"percentile": 0.1, "value": 10.0},
                            {"percentile": 0.2, "value": 20.0},
                            {"percentile": 0.4, "value": 40.0},
                            {"percentile": 0.6, "value": 60.0},
                            {"percentile": 0.8, "value": 80.0},
                            {"percentile": 0.9, "value": 90.0},
                        ]
                    ),
                    model=model,
                )
            return _make_response("Forecast reasoning text", model=model)

        with (
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion", side_effect=fake_all_types
            ),
            patch("requests.post", return_value=_fake_http(200)) as post_mock,
        ):
            reports = asyncio.run(bot.forecast_questions([q_bin, q_mc, q_num, q_disc, q_date]))

        self.assertEqual(len(reports), 5)
        self.assertEqual(post_mock.call_count, 10)
        records = self.store.read_forecasts().records
        self.assertEqual(len(records), 5)
        for rec in records:
            self.assertEqual(rec.status, "ok")
            self.assertEqual(rec.submit_status, "submitted")
            self.assertEqual(rec.members_used, 5)
            self.assertEqual(rec.payload_problems, [])
            if rec.question_type == "discrete":
                assert rec.payload is not None
                self.assertEqual(len(rec.payload["continuous_cdf"]), 11)

    def test_member_retry_saves_both_replies_and_earlier_error(self) -> None:
        bot, _ = self._make_bot(publish=False, predictions_per_question=1)
        forecast_n = {"n": 0}
        parser_n = {"n": 0}

        async def fail_first_parse(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            prompt = messages[0]["content"]
            if "data analyst" in prompt:
                parser_n["n"] += 1
                if parser_n["n"] <= 3:
                    return _make_response("not json at all", model=model)
                return _make_response('{"prediction_in_decimal": 0.55}', model=model)
            forecast_n["n"] += 1
            return _make_response(f"Forecast reply try {forecast_n['n']}", model=model)

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=fail_first_parse
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary(450, 550)]))

        self.assertEqual(len(reports), 1)
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.status, "ok")
        member = rec.members[0]
        self.assertEqual(member.tries, 2)
        self.assertIsNotNone(member.earlier_errors)
        assert member.earlier_errors is not None
        self.assertEqual(len(member.earlier_errors), 1)

        assert rec.llm_calls is not None
        default_calls = [c for c in rec.llm_calls if c.role == "default" and c.outcome == "ok"]
        self.assertEqual(len(default_calls), 2)
        texts = {self.store.load_text(c.reply_sha256) for c in default_calls if c.reply_sha256}
        self.assertEqual(texts, {"Forecast reply try 1", "Forecast reply try 2"})

    def test_invalid_aggregate_blocked_at_client_and_conditional_gate(self) -> None:
        class SimpleMcBot(RoboBot):
            async def _run_forecast_on_multiple_choice(
                self, question: MultipleChoiceQuestion, research: str
            ) -> ReasonedPrediction[PredictedOptionList]:
                opts = PredictedOptionList(
                    predicted_options=[
                        PredictedOption(option_name="A", probability=0.6),
                        PredictedOption(option_name="B", probability=0.4),
                    ]
                )
                return ReasonedPrediction(prediction_value=opts, reasoning="ok")

        bad_agg = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="WRONG", probability=0.6),
                PredictedOption(option_name="B", probability=0.4),
            ]
        )
        q_mc = MultipleChoiceQuestion(
            question_text="MC?",
            id_of_question=460,
            id_of_post=560,
            page_url="https://www.metaculus.com/questions/560",
            options=["A", "B"],
            tournament_slugs=["bot-testing-area"],
            already_forecasted=False,
            api_json={"id": 560, "question": {"id": 460, "my_forecasts": {"history": []}}},
        )

        bot, _ = self._make_bot(publish=True, bot_cls=SimpleMcBot, predictions_per_question=1)
        with (
            patch(
                "forecasting_tools.data_models.multiple_choice_report.MultipleChoiceReport.aggregate_predictions",
                return_value=bad_agg,
            ),
            patch("requests.post", return_value=_fake_http(200)) as post_mock,
        ):
            res = asyncio.run(bot.forecast_questions([q_mc], return_exceptions=True))
        self.assertIsInstance(res[0], BaseException)
        self.assertEqual(post_mock.call_count, 0)
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.status, "failed")
        self.assertTrue(rec.payload_problems)

        # Conditional gate: yes/no accepted, unknown id refused
        parent = _make_binary(701, 801)
        child = _make_binary(702, 802)
        q_yes = _make_binary(703, 800)
        q_no = _make_binary(704, 800)
        cq = ConditionalQuestion(
            question_text="Cond?",
            id_of_question=700,
            id_of_post=800,
            parent=parent,
            child=child,
            question_yes=q_yes,
            question_no=q_no,
            tournament_slugs=["bot-testing-area"],
            api_json={"id": 800, "question": {"id": 700, "my_forecasts": {"history": []}}},
        )
        client = GuardedMetaculusClient(
            token="fake-token-12345678",
            sleep_seconds_between_requests=0,
            sleep_jitter_seconds=0,
        )
        with (
            patch("bot_runtime.bot.current_question", return_value=cq),
            patch("requests.post", return_value=_fake_http(200)) as post_mock2,
        ):
            client._post_question_prediction(703, {"probability_yes": 0.4})
            client._post_question_prediction(704, {"probability_yes": 0.6})
            with self.assertRaises(InvalidForecast):
                client._post_question_prediction(999, {"probability_yes": 0.5})
        self.assertEqual(post_mock2.call_count, 2)

    def test_unknown_forecast_state_and_other_tournament_guards(self) -> None:
        class SimpleBot(RoboBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                return ReasonedPrediction(prediction_value=0.5, reasoning="ok")

        q_unknown = _make_binary(470, 570, api_json={"id": 570, "question": {"id": 470}})
        # Publishing with skip enabled -> UnknownForecastState, no post, failed record
        bot_pub, _ = self._make_bot(
            publish=True, reforecast=False, bot_cls=SimpleBot, predictions_per_question=1
        )
        with patch("requests.post", return_value=_fake_http(200)) as post_mock:
            res = asyncio.run(bot_pub.forecast_questions([q_unknown], return_exceptions=True))
        self.assertIsInstance(res[0], BaseException)
        self.assertEqual(post_mock.call_count, 0)
        self.assertEqual(self.store.read_forecasts().records[0].status, "failed")

        # Dry run with unknown state -> forecasts normally
        store_dry = ForecastLogStore(self.tmp_path / "log_dry")
        bot_dry, _ = self._make_bot(
            publish=False, reforecast=False, bot_cls=SimpleBot, predictions_per_question=1
        )
        bot_dry.enable_forecast_log(store_dry, variant="variant-a", run_label="test")
        reports = asyncio.run(bot_dry.forecast_questions([q_unknown]))
        self.assertEqual(len(reports), 1)
        self.assertEqual(store_dry.read_forecasts().records[0].status, "ok")

        # Other tournament (minibench) with publishing -> PublishNotAllowed, no post
        q_mini = _make_binary(471, 571, slugs=["minibench"])
        store_mini = ForecastLogStore(self.tmp_path / "log_mini")
        bot_mini, _ = self._make_bot(
            publish=True, reforecast=True, bot_cls=SimpleBot, predictions_per_question=1
        )
        bot_mini.enable_forecast_log(store_mini, variant="variant-a", run_label="test")
        with patch("requests.post", return_value=_fake_http(200)) as post_mock2:
            res2 = asyncio.run(bot_mini.forecast_questions([q_mini], return_exceptions=True))
        self.assertIsInstance(res2[0], BaseException)
        self.assertEqual(post_mock2.call_count, 0)
        self.assertEqual(store_mini.read_forecasts().records[0].status, "failed")

    def test_research_failure_and_research_hang_continue_with_degraded_reason(self) -> None:
        class FailingResearchBot(RoboBot):
            async def run_research(self, question: MetaculusQuestion) -> str:
                return await super().run_research(question)

            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                return ReasonedPrediction(prediction_value=0.4, reasoning="ok")

        # Research raises error
        bot_err, _ = self._make_bot(bot_cls=FailingResearchBot, predictions_per_question=1)
        with patch.object(
            RoboBot.__mro__[4], "run_research", side_effect=RuntimeError("search down")
        ):
            reports = asyncio.run(bot_err.forecast_questions([_make_binary(480, 580)]))
        self.assertEqual(len(reports), 1)
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.status, "ok")
        self.assertEqual(rec.research[0].status, "error")
        self.assertIn("research_error", degraded_reasons(rec))

        # Research hangs past 180s -> times out cleanly and continues
        store_hang = ForecastLogStore(self.tmp_path / "log_rhang")
        bot_hang, fc = self._make_bot(
            bot_cls=FailingResearchBot,
            predictions_per_question=1,
            research_budget_s=180.0,
        )
        bot_hang.enable_forecast_log(store_hang, variant="variant-a", run_label="test")

        async def hanging_research(self_bot: Any, q: MetaculusQuestion) -> str:
            await fc.sleep(500.0)
            return "too late"

        with patch.object(RoboBot.__mro__[4], "run_research", new=hanging_research):
            reports2 = asyncio.run(bot_hang.forecast_questions([_make_binary(481, 581)]))
        self.assertEqual(len(reports2), 1)
        rec2 = store_hang.read_forecasts().records[0]
        self.assertEqual(rec2.status, "ok")
        self.assertEqual(rec2.research[0].status, "error")
        self.assertIn("research_error", degraded_reasons(rec2))
        self.assertAlmostEqual(fc.now(), 180.0, delta=1.0)

    def test_queue_ordering_limit_skipped_and_deferred(self) -> None:
        class SimpleBot(RoboBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                return ReasonedPrediction(prediction_value=0.5, reasoning="ok")

        bot, _ = self._make_bot(
            max_questions=2,
            reforecast=False,
            bot_cls=SimpleBot,
            predictions_per_question=1,
        )
        t0 = _base_now()
        q3 = _make_binary(903, 1903, close_time=t0 + timedelta(hours=3))
        q1 = _make_binary(901, 1901, close_time=t0 + timedelta(hours=1))
        q_null = _make_binary(904, 1904, close_time=None)
        q2 = _make_binary(902, 1902, close_time=t0 + timedelta(hours=2))
        q_skip = _make_binary(
            905, 1905, close_time=t0 + timedelta(minutes=30), already_forecasted=True
        )

        asyncio.run(bot.forecast_questions([q3, q1, q_null, q2, q_skip]))

        started = next(e for e in self.store.read_events().records if e.event == "run_started")
        self.assertEqual(started.data["question_ids"], [901, 902])
        self.assertEqual(started.data["skipped_question_ids"], [905])
        self.assertEqual(started.data["deferred_question_ids"], [903, 904])

    def test_rounds_outage_ends_posts_without_extra_openrouter_calls(self) -> None:
        import litellm

        bot, fc = self._make_bot(publish=True, predictions_per_question=5)
        or_forecast_calls: list[float] = []

        async def outage_until_300s(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            prompt = messages[0]["content"]
            is_parser = "data analyst" in prompt
            if model.startswith("openrouter/"):
                if not is_parser:
                    or_forecast_calls.append(fc.now())
                err = litellm.RateLimitError(
                    message="Too many requests", model=model, llm_provider="openrouter"
                )
                err.status_code = 429
                raise err
            if fc.now() < 300.0:
                err = litellm.ServiceUnavailableError(
                    message="high demand", model=model, llm_provider="gemini"
                )
                err.status_code = 503
                raise err
            if is_parser:
                return _make_response('{"prediction_in_decimal": 0.44}', model=model)
            return _make_response("Recovered\nProbability: 44%", model=model)

        with (
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion", side_effect=outage_until_300s
            ),
            patch("requests.post", return_value=_fake_http(200)) as post_mock,
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary(950, 1950)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        self.assertLessEqual(len(or_forecast_calls), 10)
        # All OpenRouter forecast calls happened in the first walk (before round 1)
        self.assertTrue(all(t < 200.0 for t in or_forecast_calls))
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.status, "ok")
        self.assertEqual(rec.submit_status, "submitted")

    def test_rounds_continue_past_listed_waits_until_outage_ends_at_700s(self) -> None:
        import litellm

        bot, fc = self._make_bot(publish=True, predictions_per_question=5)

        async def outage_until_700s(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if model.startswith("openrouter/"):
                err = litellm.RateLimitError(
                    message="Too many requests", model=model, llm_provider="openrouter"
                )
                err.status_code = 429
                raise err
            if fc.now() < 700.0:
                err = litellm.ServiceUnavailableError(
                    message="high demand", model=model, llm_provider="gemini"
                )
                err.status_code = 503
                raise err
            if "data analyst" in messages[0]["content"]:
                return _make_response('{"prediction_in_decimal": 0.44}', model=model)
            return _make_response("Recovered\nProbability: 44%", model=model)

        with (
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion", side_effect=outage_until_700s
            ),
            patch("requests.post", return_value=_fake_http(200)) as post_mock,
        ):
            asyncio.run(bot.forecast_questions([_make_binary(953, 1953)], return_exceptions=True))

        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.status, "ok")
        self.assertEqual(rec.submit_status, "submitted")
        self.assertEqual(post_mock.call_count, 2)
        self.assertGreaterEqual(fc.now(), 700.0)
        self.assertLess(fc.now(), 1200.0)

    def test_rounds_outage_does_not_end_fails_by_1200s(self) -> None:
        import litellm

        bot, fc = self._make_bot(publish=True, predictions_per_question=5)

        async def permanent_outage(*, model: str, **kwargs: Any) -> ModelResponse:
            if model.startswith("openrouter/"):
                err = litellm.RateLimitError(
                    message="Too many requests", model=model, llm_provider="openrouter"
                )
                err.status_code = 429
                raise err
            err = litellm.ServiceUnavailableError(message="503", model=model, llm_provider="gemini")
            err.status_code = 503
            raise err

        with (
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion", side_effect=permanent_outage
            ),
            patch("requests.post", return_value=_fake_http(200)) as post_mock,
        ):
            res = asyncio.run(
                bot.forecast_questions([_make_binary(951, 1951)], return_exceptions=True)
            )

        self.assertIsInstance(res[0], BaseException)
        self.assertEqual(post_mock.call_count, 0)
        self.assertLessEqual(fc.now(), 1200.0)
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.status, "failed")
        self.assertIn("AllModelsFailed", rec.error or "")

    def test_rounds_stop_when_3_members_succeed(self) -> None:
        import litellm

        from forecast_log.recorder import _current_member_capture

        bot, fc = self._make_bot(publish=True, predictions_per_question=5)

        async def three_ok_two_dead(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            prompt = messages[0]["content"]
            m_cap = _current_member_capture.get()
            if m_cap is not None and m_cap.member_index >= 3:
                err = litellm.ServiceUnavailableError(
                    message="503", model=model, llm_provider="gemini"
                )
                err.status_code = 503
                raise err
            if "data analyst" in prompt:
                return _make_response('{"prediction_in_decimal": 0.62}', model=model)
            return _make_response("Probability: 62%", model=model)

        with (
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion", side_effect=three_ok_two_dead
            ),
            patch("requests.post", return_value=_fake_http(200)) as post_mock,
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary(952, 1952)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(post_mock.call_count, 2)
        # Ended without waiting for the 60s second round
        self.assertLess(fc.now(), 60.0)
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.members_used, 3)
        self.assertEqual(rec.submit_status, "submitted")

    def test_link_budget_excludes_pacing_waits_with_long_prompts(self) -> None:
        import litellm

        bot, fc = self._make_bot(publish=False, predictions_per_question=5)
        # ~17,100 chars -> ~5,700 estimated tokens per prompt so pacing waits trigger
        long_bg = "x" * 16_000
        q_long = _make_binary(953, 1953)
        q_long.background_info = long_bg

        async def slow_recovery_31b(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            prompt = messages[0]["content"]
            if "data analyst" in prompt:
                return _make_response('{"prediction_in_decimal": 0.51}', model=model)
            if model == "gemini/gemma-4-31b-it":
                if fc.now() < 100.0:
                    err = litellm.ServiceUnavailableError(
                        message="503", model=model, llm_provider="gemini"
                    )
                    err.status_code = 503
                    raise err
                await fc.sleep(40.0)
                return _make_response("Probability: 51%", model=model)
            err = litellm.ServiceUnavailableError(message="503", model=model, llm_provider="other")
            err.status_code = 503
            raise err

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=slow_recovery_31b
        ):
            reports = asyncio.run(bot.forecast_questions([q_long]))

        self.assertEqual(len(reports), 1)
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.status, "ok")
        assert rec.llm_calls is not None
        timeouts_31b = [
            c
            for c in rec.llm_calls
            if c.model == "gemini/gemma-4-31b-it" and c.outcome == "timeout"
        ]
        self.assertEqual(timeouts_31b, [])

    def test_free_wide_all_gemma_down_both_roles_gets_five_members(self) -> None:
        import litellm

        free_wide = _DEFAULT_BOOK.profiles["free-wide"]
        bot, _ = self._make_bot(publish=False, predictions_per_question=5, profile=free_wide)

        async def gemma_503_nemotron_ok(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if model.startswith("gemini/"):
                err = litellm.ServiceUnavailableError(
                    message="high demand", model=model, llm_provider="gemini"
                )
                err.status_code = 503
                raise err
            if "data analyst" in messages[0]["content"]:
                return _make_response('{"prediction_in_decimal": 0.37}', model=model, cost=0.0)
            return _make_response("Probability: 37%", model=model, cost=0.0)

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion",
            side_effect=gemma_503_nemotron_ok,
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary(960, 1960)]))

        self.assertEqual(len(reports), 1)
        rec = self.store.read_forecasts().records[0]
        self.assertEqual(rec.status, "ok")
        self.assertEqual(rec.members_used, 5)
        self.assertEqual(rec.cost_usd, 0.0)

    def test_config_hash_matches_strategy_identity_in_build_bot(self) -> None:
        from dataclasses import replace

        meta0 = run_metadata(_DEFAULT_BOOK, _DEFAULT_PROFILE)
        bot0 = build_bot(
            profile=_DEFAULT_PROFILE,
            run_metadata=meta0,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
        )
        h0 = config_hash(bot0._build_log_config())

        # Operational change (timeout_s) keeps config_hash equal
        op_changed = replace(
            _DEFAULT_PROFILE,
            forecast=tuple(replace(lnk, timeout_s=60.0) for lnk in _DEFAULT_PROFILE.forecast),
        )
        bot_op = build_bot(
            profile=op_changed,
            run_metadata=meta0,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
        )
        self.assertEqual(config_hash(bot_op._build_log_config()), h0)

        # Strategy change (max_output_tokens) changes config_hash
        strat_changed = replace(
            _DEFAULT_PROFILE,
            forecast=(
                replace(_DEFAULT_PROFILE.forecast[0], max_output_tokens=4000),
                *_DEFAULT_PROFILE.forecast[1:],
            ),
        )
        bot_strat = build_bot(
            profile=strat_changed,
            run_metadata=meta0,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
        )
        self.assertNotEqual(config_hash(bot_strat._build_log_config()), h0)

    def test_free_link_nonzero_cost_logs_money_alarm_event(self) -> None:
        bot, _ = self._make_bot(publish=False, predictions_per_question=1)

        async def charged_free_reply(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if "data analyst" in messages[0]["content"]:
                return _make_response('{"prediction_in_decimal": 0.55}', model=model, cost=0.0)
            return _make_response("Probability: 55%", model=model, cost=0.002)

        with (
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion",
                side_effect=charged_free_reply,
            ),
            self.assertLogs("bot_runtime.resilient_llm", level="ERROR"),
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary(970, 1970)]))

        self.assertEqual(len(reports), 1)
        alarms = [e for e in self.store.read_events().records if e.event == "money_alarm"]
        self.assertEqual(len(alarms), 1)
        self.assertEqual(alarms[0].question_id, 970)
        self.assertAlmostEqual(alarms[0].data["usd"], 0.002, places=9)
        self.assertEqual(alarms[0].data["model"], "gemini/gemma-4-31b-it")

    def test_build_bot_call_budget_scales_with_members(self) -> None:
        from dataclasses import replace

        meta = run_metadata(_DEFAULT_BOOK, _DEFAULT_PROFILE)
        bot_5 = build_bot(
            profile=_DEFAULT_PROFILE,
            run_metadata=meta,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
        )
        self.assertEqual(bot_5._max_calls_per_question, 150)
        self.assertEqual(bot_5._members_to_stop_rounds, 3)

        prof_3 = replace(_DEFAULT_PROFILE, members=3)
        bot_3 = build_bot(
            profile=prof_3,
            run_metadata=meta,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
        )
        self.assertEqual(bot_3._max_calls_per_question, 90)
        self.assertEqual(bot_3._members_to_stop_rounds, 2)

    def test_queue_rank_ordering_cooldown_and_two_failing_questions_reach_third(self) -> None:
        from ops.queue import Attempts, queue_rank, read_attempts

        now = _base_now()
        q_a = _make_binary(10, 1010, close_time=now + timedelta(days=1))
        q_b = _make_binary(20, 1020, close_time=now + timedelta(days=2))
        q_c = _make_binary(30, 1030, close_time=now + timedelta(days=3))

        async def fast_ok(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if "data analyst" in messages[0]["content"]:
                return _make_response('{"prediction_in_decimal": 0.5}', model=model)
            return _make_response("Probability: 50%", model=model)

        def _run_order(
            questions: list[BinaryQuestion],
            rank_fn: Any,
        ) -> tuple[list[int], list[int]]:
            bot, _ = self._make_bot(publish=False, max_questions=2, predictions_per_question=1)
            bot.queue_rank = rank_fn
            with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=fast_ok):
                asyncio.run(bot.forecast_questions(questions))
            started = [e for e in self.store.read_events().records if e.event == "run_started"][-1]
            return list(started.data["question_ids"]), list(started.data["deferred_question_ids"])

        # No rule -> today's order A, B
        sel, defd = _run_order([q_c, q_a, q_b], None)
        self.assertEqual(sel, [10, 20])
        self.assertEqual(defd, [30])

        # Attempts A=1, B=1, C=0 -> C, A
        att1 = {
            10: Attempts(1, now - timedelta(minutes=20)),
            20: Attempts(1, now - timedelta(minutes=20)),
        }
        sel1, defd1 = _run_order([q_a, q_b, q_c], lambda qid: queue_rank(qid, att1, now=now))
        self.assertEqual(sel1, [30, 10])
        self.assertEqual(defd1, [20])

        # A=6, last 1h 59m ago -> B, C, and A deferred
        att_cool = {10: Attempts(6, now - timedelta(hours=1, minutes=59))}
        sel_c, defd_c = _run_order([q_a, q_b, q_c], lambda qid: queue_rank(qid, att_cool, now=now))
        self.assertEqual(sel_c, [20, 30])
        self.assertEqual(defd_c, [10])

        # A=6, last 2h 00m ago exact -> B, C with all 3; A alone -> A
        att_due = {10: Attempts(6, now - timedelta(hours=2))}
        sel_d, defd_d = _run_order([q_a, q_b, q_c], lambda qid: queue_rank(qid, att_due, now=now))
        self.assertEqual(sel_d, [20, 30])
        self.assertEqual(defd_d, [10])

        sel_alone, defd_alone = _run_order([q_a], lambda qid: queue_rank(qid, att_due, now=now))
        self.assertEqual(sel_alone, [10])
        self.assertEqual(defd_alone, [])

        # Two questions that always fail (A, B) and a third (C): C is reached on the second run
        store2 = ForecastLogStore(self.tmp_path / "log_two_fail")
        seen_qids: list[int] = []

        async def fail_ab_pass_c(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            prompt = messages[0]["content"]
            if "Will event 10 happen?" in prompt or "Will event 20 happen?" in prompt:
                raise RuntimeError("question always fails")
            if "data analyst" in prompt:
                return _make_response('{"prediction_in_decimal": 0.5}', model=model)
            return _make_response("Probability: 50%", model=model)

        for run_idx in range(2):
            bot, _ = self._make_bot(publish=True, max_questions=2, predictions_per_question=1)
            bot.enable_forecast_log(store2, variant=_DEFAULT_PROFILE.name, run_label="test")
            att_now = read_attempts(store2.read_events().records, now=datetime.now(UTC))
            bot.queue_rank = lambda qid, _a=att_now: queue_rank(qid, _a, now=datetime.now(UTC))
            with (
                patch(
                    "forecasting_tools.ai_models.general_llm.acompletion",
                    side_effect=fail_ab_pass_c,
                ),
                patch("requests.post", return_value=_fake_http(200)),
            ):
                asyncio.run(bot.forecast_questions([q_a, q_b, q_c], return_exceptions=True))
            started = [e for e in store2.read_events().records if e.event == "run_started"][-1]
            seen_qids.extend(started.data["question_ids"])
            if run_idx == 0:
                self.assertEqual(started.data["question_ids"], [10, 20])
            else:
                self.assertIn(30, started.data["question_ids"])
        self.assertIn(30, seen_qids)

    def test_member_guard_sets_last_try_only_on_final_attempt(self) -> None:
        from bot_runtime.resilient_llm import another_try_follows, held_early, hold_early

        seen: list[tuple[bool, Any]] = []

        class _RetryProbeBot(RoboBot):
            async def _run_forecast_on_binary(
                self, question: BinaryQuestion, research: str
            ) -> ReasonedPrediction[float]:
                seen.append((another_try_follows(), held_early()))
                if len(seen) == 1:
                    hold_early("from-first-try")
                    raise ValueError("recoverable first-try error")
                return ReasonedPrediction(prediction_value=0.45, reasoning="second try ok")

        bot, _ = self._make_bot(publish=False, predictions_per_question=1, bot_cls=_RetryProbeBot)
        reports = asyncio.run(bot.forecast_questions([_make_binary(991, 1991)]))
        self.assertEqual(len(reports), 1)
        self.assertEqual(seen, [(True, None), (False, "from-first-try")])

    def test_g1_to_g7_tournament_labels_and_publish_guard(self) -> None:
        from bot_runtime.bot import tournament_labels
        from bot_runtime.posting import PendingComments

        def _ok_acompletion(prob: float, *, reasoning: str = "Reasoned") -> Any:
            async def _fn(*, model: str, messages: list[dict[str, str]], **kwargs: Any) -> Any:
                if "data analyst" in messages[0]["content"]:
                    return _make_response(f'{{"prediction_in_decimal": {prob}}}', model=model)
                return _make_response(f"{reasoning}\nProbability: {int(prob * 100)}%", model=model)

            return _fn

        def _q(
            qid: int,
            *,
            slugs: list[str] | None = None,
            api_json: dict[str, Any] | None = None,
            replace_api: bool = False,
        ) -> BinaryQuestion:
            q = _make_binary(qid, qid + 1000)
            q.tournament_slugs = list(slugs) if slugs is not None else []
            if replace_api:
                q.api_json = dict(api_json or {})
                q.api_json.setdefault("question", {"id": qid, "my_forecasts": {"history": []}})
            elif api_json is not None:
                q.api_json = {**q.api_json, **api_json}
            return q

        def _try_publish(
            q: BinaryQuestion,
            *,
            configure: tuple[list[str], bool] | None,
        ) -> bool:
            bot, _ = self._make_bot(publish=True, predictions_per_question=1)
            if configure is not None:
                bot.configure_publishing(
                    tournaments=configure[0],
                    minibench_allowed=configure[1],
                    pending=PendingComments(self.store.root),
                )
            with (
                patch(
                    "forecasting_tools.ai_models.general_llm.acompletion",
                    side_effect=_ok_acompletion(0.45),
                ),
                patch("requests.post", return_value=_fake_http(200)),
            ):
                res = asyncio.run(bot.forecast_questions([q], return_exceptions=True))
            return not isinstance(res[0], BaseException)

        # G1: spring-futureeval-2027 allowed when configured
        q_g1 = _q(
            801,
            slugs=["spring-futureeval-2027"],
            api_json={"projects": {"tournament": [{"slug": "spring-futureeval-2027"}]}},
        )
        self.assertTrue(_try_publish(q_g1, configure=(["spring-futureeval-2027"], False)))

        # G2: spring + hidden minibench series -> refused when switch off, allowed when on
        q_g2 = _q(
            802,
            slugs=["spring-futureeval-2027"],
            api_json={
                "projects": {
                    "tournament": [{"slug": "spring-futureeval-2027"}],
                    "question_series": [{"slug": "minibench"}],
                }
            },
        )
        self.assertFalse(_try_publish(q_g2, configure=(["spring-futureeval-2027"], False)))
        self.assertTrue(_try_publish(q_g2, configure=(["spring-futureeval-2027"], True)))

        # G3: minibench in default_project or unknown key 'leagues' -> refused both
        q_g3a = _q(
            803,
            slugs=["spring-futureeval-2027"],
            api_json={
                "projects": {
                    "tournament": [{"slug": "spring-futureeval-2027"}],
                    "default_project": {"slug": "minibench"},
                }
            },
        )
        q_g3b = _q(
            804,
            slugs=["spring-futureeval-2027"],
            api_json={
                "projects": {
                    "tournament": [{"slug": "spring-futureeval-2027"}],
                    "leagues": [{"slug": "minibench"}],
                }
            },
        )
        self.assertFalse(_try_publish(q_g3a, configure=(["spring-futureeval-2027"], False)))
        self.assertFalse(_try_publish(q_g3b, configure=(["spring-futureeval-2027"], False)))

        # G4: no configure_publishing -> default is testing area -> season question refused
        self.assertFalse(_try_publish(q_g1, configure=None))

        # G5: empty api_json, tournament_slugs=["bot-testing-area"], default list -> allowed
        q_g5 = _q(805, slugs=["bot-testing-area"], api_json={}, replace_api=True)
        labels5, readable5 = tournament_labels(q_g5)
        self.assertEqual(labels5, frozenset({"bot-testing-area"}))
        self.assertFalse(readable5)
        self.assertTrue(_try_publish(q_g5, configure=None))

        # G6: season in list, switch off, unreadable projects -> refused all three
        for idx, bad_api in enumerate(
            (
                {},
                {"projects": {"question_series": "x"}},
                {"projects": {"tournament": [{"name": "missing slug"}]}},
            )
        ):
            q_bad = _q(
                810 + idx, slugs=["spring-futureeval-2027"], api_json=bad_api, replace_api=True
            )
            self.assertFalse(
                _try_publish(q_bad, configure=(["spring-futureeval-2027"], False)),
                msg=f"G6 case {idx}",
            )

        # G7: minibench label, switch on, but minibench not in allowed list -> refused
        q_g7 = _q(
            820,
            slugs=["minibench"],
            api_json={"projects": {"question_series": [{"slug": "minibench"}]}},
        )
        self.assertFalse(_try_publish(q_g7, configure=(["spring-futureeval-2027"], True)))

    def test_p1_to_p5_pending_comments_real_build_bot_both_engines(self) -> None:
        import os

        import requests as _requests

        from agent.answer import Answer
        from agent.confidence import PriceCheck
        from agent.loop import AgentRun, AnswerContext
        from agent.tools import ToolUsage
        from bot_runtime.bot import build_bot
        from bot_runtime.posting import PendingComments
        from bot_runtime.profiles import load_profiles, run_metadata
        from run_bot import DEFAULT_PROFILES_PATH

        book = load_profiles(DEFAULT_PROFILES_PATH)
        secret = "tok-super-secret-pending-123"

        def _ok_acompletion(prob: float, *, reasoning: str = "Reasoned") -> Any:
            async def _fn(*, model: str, messages: list[dict[str, str]], **kwargs: Any) -> Any:
                if "data analyst" in messages[0]["content"]:
                    return _make_response(f'{{"prediction_in_decimal": {prob}}}', model=model)
                return _make_response(f"{reasoning}\nProbability: {int(prob * 100)}%", model=model)

            return _fn

        fake_env = {
            "METACULUS_TOKEN": secret,
            "GEMINI_API_KEY": "g-key",
            "OPENROUTER_API_KEY": "or-key",
            "FRED_API_KEY": "f-key",
            "TAVILY_API_KEY": "t-key",
        }

        async def _fake_run_agent(*args: Any, **kwargs: Any) -> AgentRun:
            return AgentRun(
                answer=Answer(
                    prediction=0.45,
                    reasoning=f"Evidence notes with secret {secret} and enough length for reasoning.",
                ),
                usage=ToolUsage(
                    searches=1,
                    pages=0,
                    searches_left=3,
                    pages_left=6,
                    outcomes={},
                    evidence=True,
                    lookups_tried=1,
                    lookups_useful=1,
                ),
                hosts=(),
                notes=(),
                context=AnswerContext(
                    class_name=None,
                    class_raw=None,
                    start=None,
                    check=PriceCheck(price=None, age_days=None, refused="no_start"),
                    value=0.45,
                ),
                first_context=None,
            )

        def _make_real_bot(profile_name: str, *, publish: bool, root: Path) -> Any:
            prof = book.profiles[profile_name]
            store = ForecastLogStore(root)
            fc = FakeClock()
            fast_pool = ModelPool(clock=fc.now, sleep=fc.sleep)
            with patch("bot_runtime.bot.ModelPool", return_value=fast_pool):
                bot = build_bot(
                    profile=prof,
                    run_metadata=run_metadata(book, prof),
                    publish=publish,
                    reforecast=True,
                    max_questions=None,
                    store=store,
                    run_label="test_questions",
                )
            bot.metaculus_client.sleep_time_between_requests_min = 0.0
            bot.metaculus_client.sleep_jitter_seconds = 0.0
            if publish:
                bot.configure_publishing(
                    tournaments=["bot-testing-area"],
                    minibench_allowed=False,
                    pending=PendingComments(root),
                )
            return bot

        for profile_name in ("baseline-noresearch", "agent-free"):
            with self.subTest(profile=profile_name):
                # P1: comment fails -> pending file kept with redacted text, error raised
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    with patch.dict(os.environ, fake_env, clear=False):
                        bot = _make_real_bot(profile_name, publish=True, root=root)
                        q = _make_binary(701, 1701)

                        def _fail_comment(url: str, *a: Any, **kw: Any) -> Any:
                            if "/comments/create/" in url:
                                return _fake_http(500)
                            return _fake_http(200)

                        with (
                            patch(
                                "forecasting_tools.ai_models.general_llm.acompletion",
                                side_effect=_ok_acompletion(0.45, reasoning=f"Leak {secret}"),
                            ),
                            patch("bot_runtime.agent_bot.run_agent", side_effect=_fake_run_agent),
                            patch(
                                "forecasting_tools.helpers.metaculus_client.requests.post",
                                side_effect=_fail_comment,
                            ),
                            patch("time.sleep", return_value=None),
                        ):
                            res = asyncio.run(bot.forecast_questions([q], return_exceptions=True))
                    self.assertIsInstance(res[0], BaseException)
                    saved_list, bad = PendingComments(root).read()
                    self.assertEqual(bad, [])
                    self.assertEqual(len(saved_list), 1)
                    self.assertEqual(saved_list[0].question_id, 701)
                    self.assertNotIn(secret, saved_list[0].text)

                # P2: forecast post raises ConnectionError -> pending file exists
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    with patch.dict(os.environ, fake_env, clear=False):
                        bot = _make_real_bot(profile_name, publish=True, root=root)
                        q = _make_binary(702, 1702)
                        with (
                            patch(
                                "forecasting_tools.ai_models.general_llm.acompletion",
                                side_effect=_ok_acompletion(0.45),
                            ),
                            patch("bot_runtime.agent_bot.run_agent", side_effect=_fake_run_agent),
                            patch(
                                "forecasting_tools.helpers.metaculus_client.requests.post",
                                side_effect=_requests.ConnectionError("lost reply"),
                            ),
                            patch("time.sleep", return_value=None),
                        ):
                            res = asyncio.run(bot.forecast_questions([q], return_exceptions=True))
                    self.assertIsInstance(res[0], BaseException)
                    saved_list, _ = PendingComments(root).read()
                    self.assertEqual([c.question_id for c in saved_list], [702])

                # P3: all works -> no pending file left
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    with patch.dict(os.environ, fake_env, clear=False):
                        bot = _make_real_bot(profile_name, publish=True, root=root)
                        q = _make_binary(703, 1703)
                        with (
                            patch(
                                "forecasting_tools.ai_models.general_llm.acompletion",
                                side_effect=_ok_acompletion(0.45),
                            ),
                            patch("bot_runtime.agent_bot.run_agent", side_effect=_fake_run_agent),
                            patch(
                                "forecasting_tools.helpers.metaculus_client.requests.post",
                                return_value=_fake_http(200),
                            ),
                        ):
                            res = asyncio.run(bot.forecast_questions([q], return_exceptions=True))
                    self.assertFalse(isinstance(res[0], BaseException), res[0])
                    self.assertEqual(PendingComments(root).read(), ([], []))

                # P4: saving raises OSError -> forecast and comment are still sent
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    with patch.dict(os.environ, fake_env, clear=False):
                        bot = _make_real_bot(profile_name, publish=True, root=root)
                        q = _make_binary(704, 1704)
                        with (
                            patch(
                                "forecasting_tools.ai_models.general_llm.acompletion",
                                side_effect=_ok_acompletion(0.45),
                            ),
                            patch("bot_runtime.agent_bot.run_agent", side_effect=_fake_run_agent),
                            patch.object(PendingComments, "save", side_effect=OSError("disk full")),
                            patch(
                                "forecasting_tools.helpers.metaculus_client.requests.post",
                                return_value=_fake_http(200),
                            ) as post_mock,
                        ):
                            res = asyncio.run(bot.forecast_questions([q], return_exceptions=True))
                    self.assertFalse(isinstance(res[0], BaseException), res[0])
                    self.assertEqual(post_mock.call_count, 2)

                # P5: dry run -> no pending file
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    with patch.dict(os.environ, fake_env, clear=False):
                        bot = _make_real_bot(profile_name, publish=False, root=root)
                        q = _make_binary(705, 1705)
                        with (
                            patch(
                                "forecasting_tools.ai_models.general_llm.acompletion",
                                side_effect=_ok_acompletion(0.45),
                            ),
                            patch("bot_runtime.agent_bot.run_agent", side_effect=_fake_run_agent),
                        ):
                            res = asyncio.run(bot.forecast_questions([q], return_exceptions=True))
                    self.assertFalse(isinstance(res[0], BaseException), res[0])
                    self.assertFalse((root / "pending_comments").exists())


if __name__ == "__main__":
    unittest.main()
