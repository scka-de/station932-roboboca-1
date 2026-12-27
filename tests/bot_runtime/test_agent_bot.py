from __future__ import annotations

import asyncio
import json
import os
import socket
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    DateQuestion,
    DiscreteQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from litellm.files.main import ModelResponse

from agent.fred import FRED_API_NOTICE, FredSeries
from agent.search import SearchHit
from agent.tools import Toolbox, build_toolbox
from agent.web import Page
from bot_runtime.agent_bot import AGENT_DIR, AgentBot, _agent_sources, build_agent_bot
from bot_runtime.bot import RoboBot, build_bot
from bot_runtime.profiles import Profile, load_profiles, required_members, run_metadata
from forecast_log import ForecastLogStore, config_hash
from tests.bot_runtime.test_resilient_llm import _make_response

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_PROFILES_PATH = REPO_ROOT / "bot_profiles.toml"
_BOOK = load_profiles(REAL_PROFILES_PATH)
_AGENT_FREE: Profile = _BOOK.profiles["agent-free"]
_AGENT_FREE_FAST: Profile = replace(
    _AGENT_FREE,
    forecast=tuple(
        replace(link, min_interval_s=0.0, tokens_per_minute=None) for link in _AGENT_FREE.forecast
    ),
)
_TEMPLATE_DEFAULT: Profile = _BOOK.profiles["baseline-noresearch"]


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


def _make_binary(qid: int = 1001, post_id: int = 2001) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=f"Will event {qid} happen?",
        id_of_question=qid,
        id_of_post=post_id,
        page_url=f"https://www.metaculus.com/questions/{post_id}",
        tournament_slugs=["bot-testing-area"],
        already_forecasted=False,
        api_json={"id": post_id, "question": {"id": qid, "my_forecasts": {"history": []}}},
    )


def _make_mc(qid: int = 1002, post_id: int = 2002) -> MultipleChoiceQuestion:
    return MultipleChoiceQuestion(
        question_text="Which option wins?",
        id_of_question=qid,
        id_of_post=post_id,
        page_url=f"https://www.metaculus.com/questions/{post_id}",
        options=["Alpha", "Beta", "Gamma"],
        tournament_slugs=["bot-testing-area"],
        already_forecasted=False,
        api_json={"id": post_id, "question": {"id": qid, "my_forecasts": {"history": []}}},
    )


def _make_numeric(qid: int = 1003, post_id: int = 2003) -> NumericQuestion:
    return NumericQuestion(
        question_text="What will the index value be?",
        id_of_question=qid,
        id_of_post=post_id,
        page_url=f"https://www.metaculus.com/questions/{post_id}",
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=False,
        open_upper_bound=True,
        cdf_size=201,
        tournament_slugs=["bot-testing-area"],
        already_forecasted=False,
        api_json={"id": post_id, "question": {"id": qid, "my_forecasts": {"history": []}}},
    )


def _make_discrete(qid: int = 1004, post_id: int = 2004) -> DiscreteQuestion:
    return DiscreteQuestion(
        question_text="How many events occur?",
        id_of_question=qid,
        id_of_post=post_id,
        page_url=f"https://www.metaculus.com/questions/{post_id}",
        lower_bound=-0.5,
        upper_bound=10.5,
        nominal_lower_bound=0.0,
        nominal_upper_bound=10.0,
        open_lower_bound=False,
        open_upper_bound=False,
        cdf_size=12,
        tournament_slugs=["bot-testing-area"],
        already_forecasted=False,
        api_json={"id": post_id, "question": {"id": qid, "my_forecasts": {"history": []}}},
    )


def _make_date(qid: int = 1005, post_id: int = 2005) -> DateQuestion:
    return DateQuestion(
        question_text="When will the launch happen?",
        id_of_question=qid,
        id_of_post=post_id,
        page_url=f"https://www.metaculus.com/questions/{post_id}",
        lower_bound=datetime(2027, 1, 1, tzinfo=UTC),
        upper_bound=datetime(2028, 1, 1, tzinfo=UTC),
        open_lower_bound=False,
        open_upper_bound=True,
        cdf_size=201,
        tournament_slugs=["bot-testing-area"],
        already_forecasted=False,
        api_json={"id": post_id, "question": {"id": qid, "my_forecasts": {"history": []}}},
    )


class _FakeFredClient:
    def search(self, text: str) -> list[dict[str, str]]:
        return [
            {
                "id": "CPIAUCSL",
                "title": "Consumer Price Index",
                "units": "Index 1982-1984=100",
                "frequency": "Monthly",
                "seasonal_adjustment": "Seasonally Adjusted",
                "last_date": "2026-11-01",
            }
        ]

    def series(self, series_id: str) -> FredSeries:
        dates = tuple(date(2024 + i // 12, (i % 12) + 1, 1) for i in range(30))
        values = tuple(300.0 + float(i) for i in range(30))
        return FredSeries(
            series_id=series_id,
            title="Consumer Price Index",
            units="Index 1982-1984=100",
            frequency="Monthly",
            seasonal_adjustment="Seasonally Adjusted",
            last_updated="2026-12-10",
            dates=dates,
            values=values,
        )


def _make_fake_toolbox_factory(profile: Profile) -> Any:
    assert profile.limits is not None
    limits = profile.limits
    fred = _FakeFredClient()

    def _read_page(url: str) -> Page:
        return Page(
            url="https://ensemble-api.open-meteo.com/v1/ensemble?latitude=40&longitude=-74",
            text='{"daily":{"temperature_2m_max":[12.3,13.1,14.0]}} ' + ("data " * 50),
            truncated=False,
            attempts=1,
        )

    def _search(query: str, *, recent_days: int | None = None) -> list[SearchHit]:
        return [
            SearchHit(
                title="Weather outlook",
                url="https://example.org/outlook",
                published="2026-12-20",
                snippet="Mild temperatures expected next week.",
            )
        ]

    def _factory() -> Toolbox:
        return build_toolbox(
            profile.tools,
            limits,
            read_page=_read_page,
            search=_search,
            fred=fred,  # type: ignore[arg-type]
        )

    return _factory


class TestAgentBot(unittest.TestCase):
    def setUp(self) -> None:
        self._env = patch.dict(
            os.environ,
            {
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "METACULUS_TOKEN": "fake-token-12345678",
                "GEMINI_API_KEY": "fake-gemini-12345678",
                "OPENROUTER_API_KEY": "fake-openrouter-12345678",
                "FRED_API_KEY": "fake-fred-secret-12345678",
                "TAVILY_API_KEY": "fake-tavily-secret-12345678",
            },
            clear=True,
        )
        self._env.start()
        self._c1 = patch.object(socket.socket, "connect", _block_network)
        self._c2 = patch.object(socket.socket, "connect_ex", _block_network)
        self._c3 = patch.object(socket, "getaddrinfo", _block_network)
        self._c1.start()
        self._c2.start()
        self._c3.start()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.store = ForecastLogStore(self.tmp_path / "log")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()
        self._c3.stop()
        self._c2.stop()
        self._c1.stop()
        self._env.stop()

    def test_all_five_question_types_dry_run_ok(self) -> None:
        meta = run_metadata(_BOOK, _AGENT_FREE)
        bot = build_agent_bot(
            profile=_AGENT_FREE_FAST,
            run_metadata=meta,
            publish=False,
            reforecast=False,
            max_questions=None,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(_AGENT_FREE_FAST),
        )
        reasoning = (
            "Based on the available evidence and base rates, the distribution is well calibrated."
        )

        async def scripted_model(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if len(messages) == 2:
                return _make_response(
                    json.dumps({"tool": "web_search", "args": {"query": "check facts"}}),
                    model=model,
                    cost=0.0,
                )
            user_prompt = messages[1]["content"]
            if "Type: binary" in user_prompt:
                reply = json.dumps(
                    {"tool": "finish", "args": {"reasoning": reasoning, "probability": 0.37}}
                )
            elif "Type: multiple_choice" in user_prompt:
                reply = json.dumps(
                    {
                        "tool": "finish",
                        "args": {
                            "reasoning": reasoning,
                            "probabilities": {"Alpha": 0.5, "Beta": 0.3, "Gamma": 0.2},
                        },
                    }
                )
            elif "Type: discrete" in user_prompt:
                reply = json.dumps(
                    {
                        "tool": "finish",
                        "args": {
                            "reasoning": reasoning,
                            "percentiles": {
                                "5": 1,
                                "10": 1,
                                "20": 2,
                                "40": 3,
                                "50": 4,
                                "60": 5,
                                "80": 6,
                                "90": 7,
                                "95": 8,
                            },
                        },
                    }
                )
            elif "Type: numeric" in user_prompt:
                reply = json.dumps(
                    {
                        "tool": "finish",
                        "args": {
                            "reasoning": reasoning,
                            "percentiles": {
                                "5": 10,
                                "10": 20,
                                "20": 30,
                                "40": 40,
                                "50": 50,
                                "60": 60,
                                "80": 70,
                                "90": 80,
                                "95": 90,
                            },
                        },
                    }
                )
            else:
                reply = json.dumps(
                    {
                        "tool": "finish",
                        "args": {
                            "reasoning": reasoning,
                            "percentiles": {
                                "5": "2027-02-01",
                                "10": "2027-03-01",
                                "20": "2027-04-01",
                                "40": "2027-05-01",
                                "50": "2027-06-01",
                                "60": "2027-07-01",
                                "80": "2027-09-01",
                                "90": "2027-10-01",
                                "95": "2027-11-01",
                            },
                        },
                    }
                )
            return _make_response(reply, model=model, cost=0.0)

        questions = [
            _make_binary(),
            _make_mc(),
            _make_numeric(),
            _make_discrete(),
            _make_date(),
        ]
        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=scripted_model
        ):
            reports = asyncio.run(bot.forecast_questions(questions))

        self.assertEqual(len(reports), 5)
        self.assertEqual(bot.log_failures, 0)
        records = self.store.read_forecasts().records
        self.assertEqual(len(records), 5)
        for rec in records:
            self.assertEqual(rec.status, "ok")
            self.assertEqual(rec.submit_status, "dry_run")
            self.assertEqual(rec.payload_problems, [])
            if rec.question_type == "discrete":
                assert rec.payload is not None
                self.assertEqual(len(rec.payload["continuous_cdf"]), 12)

    def test_roles_no_library_defaults_and_only_agent_calls(self) -> None:
        meta = run_metadata(_BOOK, _AGENT_FREE)
        bot = build_bot(
            profile=_AGENT_FREE,
            run_metadata=meta,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
        )
        self.assertIsInstance(bot, AgentBot)
        assert _AGENT_FREE.limits is not None
        self.assertEqual(
            bot._max_calls_per_question,
            8 * (_AGENT_FREE.limits.max_steps + 1) * _AGENT_FREE.members,
        )
        self.assertEqual(bot._members_to_stop_rounds, required_members(_AGENT_FREE.members))

        llm_dict = bot.make_llm_dict()
        self.assertEqual(set(llm_dict.keys()), {"default", "parser", "summarizer", "researcher"})
        self.assertEqual(llm_dict["parser"], "not_used")
        self.assertEqual(llm_dict["summarizer"], "not_used")
        self.assertEqual(llm_dict["researcher"], "not_used")

        dumped = json.dumps(llm_dict).lower()
        for forbidden in ("gpt-4", "claude", "perplexity", "sonar", "openai", "anthropic"):
            self.assertNotIn(forbidden, dumped)

        # Ensure scripted model receives ONLY the agent's calls (no parser/summarizer calls)
        seen_calls: list[list[dict[str, str]]] = []
        reasoning = "A well-reasoned binary forecast grounded in the question base rate."

        async def scripted_once(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            seen_calls.append(messages)
            return _make_response(
                json.dumps(
                    {"tool": "finish", "args": {"reasoning": reasoning, "probability": 0.42}}
                ),
                model=model,
                cost=0.0,
            )

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=scripted_once
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary(2001, 3001)]))

        self.assertEqual(len(reports), 1)
        # Turn 1 finishes without a lookup -> guard asks -> turn 2 finishes -> auto-search fails -> accepted
        self.assertEqual(len(seen_calls), 2)
        for call_msgs in seen_calls:
            self.assertEqual(call_msgs[0]["role"], "system")

    def test_config_hash_changes_with_tools_and_limits_and_robobot_unchanged(self) -> None:
        meta_a = run_metadata(_BOOK, _AGENT_FREE)
        bot_base = build_agent_bot(
            profile=_AGENT_FREE,
            run_metadata=meta_a,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(_AGENT_FREE),
        )
        h_base = config_hash(bot_base._build_log_config())

        assert _AGENT_FREE.limits is not None
        prof_steps = replace(
            _AGENT_FREE,
            limits=replace(_AGENT_FREE.limits, max_steps=_AGENT_FREE.limits.max_steps + 2),
        )
        bot_steps = build_agent_bot(
            profile=prof_steps,
            run_metadata=meta_a,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(prof_steps),
        )
        self.assertNotEqual(config_hash(bot_steps._build_log_config()), h_base)

        prof_tools = replace(_AGENT_FREE, tools=("open_page", "calc"))
        bot_tools = build_agent_bot(
            profile=prof_tools,
            run_metadata=meta_a,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(prof_tools),
        )
        self.assertNotEqual(config_hash(bot_tools._build_log_config()), h_base)

        # RoboBot config dict must not include agent fields
        meta_t = run_metadata(_BOOK, _TEMPLATE_DEFAULT)
        robo = build_bot(
            profile=_TEMPLATE_DEFAULT,
            run_metadata=meta_t,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
        )
        self.assertIsInstance(robo, RoboBot)
        robo_cfg = robo._build_log_config()
        self.assertNotIn("tools", robo_cfg)
        self.assertNotIn("limits", robo_cfg)

    def test_evidence_archiving_and_credits_in_reasoning(self) -> None:
        meta = run_metadata(_BOOK, _AGENT_FREE)
        bot = build_agent_bot(
            profile=_AGENT_FREE_FAST,
            run_metadata=meta,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(_AGENT_FREE_FAST),
        )
        replies = iter(
            [
                json.dumps({"tool": "fred_series", "args": {"series_id": "CPIAUCSL"}}),
                json.dumps(
                    {
                        "tool": "open_page",
                        "args": {
                            "url": "https://ensemble-api.open-meteo.com/v1/ensemble?latitude=40"
                        },
                    }
                ),
                json.dumps({"tool": "web_search", "args": {"query": "weather outlook"}}),
                json.dumps(
                    {
                        "tool": "finish",
                        "args": {
                            "reasoning": (
                                "After reading FRED CPI data, Open-Meteo temperatures, and the "
                                "search snippet, the probability is around 60%."
                            ),
                            "probability": 0.60,
                        },
                    }
                ),
            ]
        )

        async def scripted_evidence(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            return _make_response(next(replies), model=model, cost=0.0)

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=scripted_evidence
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary(2010, 3010)]))

        self.assertEqual(len(reports), 1)
        explanation = reports[0].explanation
        self.assertIn("Data: FRED®, Federal Reserve Bank of St. Louis.", explanation)
        self.assertIn("Weather data by Open-Meteo.com (CC BY 4.0)", explanation)

        steps = [e for e in self.store.read_events().records if e.event == "agent_step"]
        by_tool = {e.data["tool"]: e.data for e in steps}
        self.assertIsNone(by_tool["fred_series"]["text_sha256"])

        page_sha = by_tool["open_page"]["text_sha256"]
        search_sha = by_tool["web_search"]["text_sha256"]
        self.assertIsNotNone(page_sha)
        self.assertIsNotNone(search_sha)
        assert page_sha is not None and search_sha is not None
        self.assertIn("temperature_2m_max", self.store.load_text(page_sha) or "")
        self.assertIn("Weather outlook", self.store.load_text(search_sha) or "")

    def test_member_retry_uses_two_different_agent_run_ids(self) -> None:
        meta = run_metadata(_BOOK, _AGENT_FREE)
        bot = build_agent_bot(
            profile=_AGENT_FREE_FAST,
            run_metadata=meta,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(_AGENT_FREE_FAST),
        )
        # First try: 3 bad replies -> AgentFailed; second try: lookup then valid finish -> ok
        replies = iter(
            [
                "not json 1",
                "not json 2",
                "not json 3",
                json.dumps({"tool": "web_search", "args": {"query": "verify"}}),
                json.dumps(
                    {
                        "tool": "finish",
                        "args": {
                            "reasoning": (
                                "Second attempt produced a valid forecast with clear reasoning."
                            ),
                            "probability": 0.45,
                        },
                    }
                ),
            ]
        )

        async def fail_then_succeed(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            return _make_response(next(replies), model=model, cost=0.0)

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=fail_then_succeed
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary(2020, 3020)]))

        self.assertEqual(len(reports), 1)
        finished = [e for e in self.store.read_events().records if e.event == "agent_finished"]
        self.assertEqual(len(finished), 2)
        self.assertFalse(finished[0].data["ok"])
        self.assertTrue(finished[1].data["ok"])
        self.assertNotEqual(finished[0].data["agent_run"], finished[1].data["agent_run"])

    def test_source_hash_changes_when_agent_text_file_changes_one_byte(self) -> None:
        meta = run_metadata(_BOOK, _AGENT_FREE)
        bot1 = build_agent_bot(
            profile=_AGENT_FREE,
            run_metadata=meta,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(_AGENT_FREE),
        )
        _, _, hash1, sources1 = bot1._compute_code_identity("run-1")
        self.assertIsNotNone(hash1)
        self.assertIn("agent/prompt.md", sources1)
        self.assertIn("agent/playbook.md", sources1)
        self.assertIn("agent/sources.toml", sources1)

        target_prompt = (AGENT_DIR / "prompt.md").resolve()
        orig_read_bytes = Path.read_bytes

        def _mutated_read_bytes(path_self: Path) -> bytes:
            data = orig_read_bytes(path_self)
            if path_self.resolve() == target_prompt:
                return data + b" "
            return data

        with patch.object(Path, "read_bytes", new=_mutated_read_bytes):
            _, _, hash2, _ = bot1._compute_code_identity("run-2")

        self.assertIsNotNone(hash2)
        self.assertNotEqual(hash1, hash2)

    def test_ask_timeout_respects_smaller_of_loop_limit_and_time_left(self) -> None:
        meta = run_metadata(_BOOK, _AGENT_FREE)
        bot = build_agent_bot(
            profile=_AGENT_FREE_FAST,
            run_metadata=meta,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(_AGENT_FREE_FAST),
        )
        assert bot._model_pool is not None
        pool = bot._model_pool
        bot.configure_runtime(
            pool=pool,
            max_questions=1,
            max_calls_per_question=100,
            members_to_stop_rounds=1,
            question_budget_s=1000.0,
        )

        # Spy on the outer pool.run_with_timeout call made by AgentForecaster._run_agent_forecast
        orig_run_with_timeout = pool.run_with_timeout
        ask_budgets: list[float] = []

        async def spy_run_with_timeout(seconds: float, coro: Any) -> Any:
            if getattr(coro, "__qualname__", "").endswith(".invoke"):
                ask_budgets.append(seconds)
            return await orig_run_with_timeout(seconds, coro)

        reasoning = "A well-calibrated binary estimate grounded in available base rates."
        replies = iter(
            [
                json.dumps({"tool": "web_search", "args": {"query": "outlook"}}),
                json.dumps(
                    {"tool": "finish", "args": {"reasoning": reasoning, "probability": 0.44}}
                ),
            ]
        )

        async def scripted(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            return _make_response(next(replies), model=model, cost=0.0)

        with (
            patch.object(pool, "run_with_timeout", side_effect=spy_run_with_timeout),
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=scripted),
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary(2030, 3030)]))

        self.assertEqual(len(reports), 1)
        self.assertEqual(len(ask_budgets), 2)
        # Ordinary turns must reserve the last 300 s (1000 - 300 = 700), not pass full time_left
        for budget in ask_budgets:
            self.assertLessEqual(budget, 700.0)
            self.assertGreater(budget, 650.0)

    def test_kept_answer_saved_after_all_models_failed_without_retry(self) -> None:
        import litellm

        meta = run_metadata(_BOOK, _AGENT_FREE)
        bot = build_agent_bot(
            profile=_AGENT_FREE_FAST,
            run_metadata=meta,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(_AGENT_FREE_FAST),
        )
        # Avoid outage-round delays by using a single non-round link
        single_link = replace(_AGENT_FREE_FAST.forecast[0], attempts=1, retry_in_rounds=False)
        prof_once = replace(_AGENT_FREE_FAST, forecast=(single_link,))
        bot = build_agent_bot(
            profile=prof_once,
            run_metadata=meta,
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(prof_once),
        )

        reasoning = "Initial estimate from base rates before checking recent publications."
        turn = {"n": 0}

        async def finish_then_outage(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            turn["n"] += 1
            if turn["n"] == 1:
                return _make_response(
                    json.dumps(
                        {"tool": "finish", "args": {"reasoning": reasoning, "probability": 0.04}}
                    ),
                    model=model,
                    cost=0.0,
                )
            err = litellm.ServiceUnavailableError(
                message="high demand", model=model, llm_provider="gemini"
            )
            err.status_code = 503
            raise err

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=finish_then_outage
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary(2040, 3040)]))

        self.assertEqual(len(reports), 1)
        records = self.store.read_forecasts().records
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec.status, "ok")
        self.assertEqual(rec.payload, {"probability_yes": 0.04})
        finished = [e for e in self.store.read_events().records if e.event == "agent_finished"]
        self.assertEqual(len(finished), 1)
        self.assertTrue(finished[0].data["kept_answer"])

    def test_utc_now_sources_text_set_call_limit_and_log_identity(self) -> None:
        meta = run_metadata(_BOOK, _AGENT_FREE)
        clock_now = [datetime(2027, 3, 1, 8, 0, tzinfo=UTC)]
        custom_sources = "SOURCES: use web_search first."
        seen_messages: list[list[dict[str, str]]] = []

        bot = build_agent_bot(
            profile=_AGENT_FREE_FAST,
            run_metadata=meta,
            publish=False,
            reforecast=True,
            max_questions=None,
            store=self.store,
            run_label="bench",
            make_toolbox=_make_fake_toolbox_factory(_AGENT_FREE_FAST),
            utc_now=lambda: clock_now[0],
            sources_text=custom_sources,
        )

        # log_identity archives source files and matches the next record's hashes
        cfg_before, src_before = bot.log_identity()
        self.assertNotEqual(cfg_before, "unknown")
        self.assertIsNotNone(src_before)
        self.assertTrue(self.store.texts_dir.is_dir() and any(self.store.texts_dir.iterdir()))

        # set_call_limit rejects values below 1 and accepts positive integers
        for bad in (0, -3, True):
            with self.assertRaises(ValueError):
                bot.set_call_limit(bad)  # type: ignore[arg-type]
        bot.set_call_limit(4)

        # Question closes on 2027-03-28 (far ahead of 2027-03-01, even if real date is later)
        q = BinaryQuestion(
            question_text="Will the test event happen?",
            id_of_question=9001,
            id_of_post=9001,
            page_url="https://bench.example/q1",
            close_time=datetime(2027, 3, 28, 23, 0, tzinfo=UTC),
            already_forecasted=False,
            date_accessed=clock_now[0],
        )
        reasoning = "Checked the available information and computed the calibrated probability."
        turn = {"n": 0}

        async def scripted(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            seen_messages.append(messages)
            turn["n"] += 1
            if turn["n"] == 1:
                return _make_response(
                    json.dumps({"tool": "web_search", "args": {"query": "test event"}}),
                    model=model,
                    cost=0.0,
                )
            return _make_response(
                json.dumps(
                    {"tool": "finish", "args": {"reasoning": reasoning, "probability": 0.42}}
                ),
                model=model,
                cost=0.0,
            )

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=scripted):
            reports = asyncio.run(bot.forecast_questions([q], return_exceptions=True))

        self.assertEqual(len(reports), 1)
        self.assertFalse(isinstance(reports[0], BaseException))

        # Prompt carries custom clock, custom sources, empty credits (no Open-Meteo credit appended)
        all_text = "\n".join(m["content"] for batch in seen_messages for m in batch)
        self.assertIn("2027-03-01 08:00 UTC", all_text)
        self.assertIn(custom_sources, all_text)
        self.assertNotIn("SOURCES (check these before web_search):", all_text)
        self.assertEqual(bot._agent_texts.credits, {})  # type: ignore[union-attr]
        real_today = datetime.now(UTC).date().isoformat()
        if real_today != "2027-03-01":
            self.assertNotIn(real_today, all_text)

        records = self.store.read_forecasts().records
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].status, "ok")
        self.assertEqual((records[0].config_hash, records[0].source_hash), (cfg_before, src_before))

        # set_call_limit(1) stops a multi-step agent with CallBudgetExceeded
        bot.set_call_limit(1)

        async def always_search(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            return _make_response(
                json.dumps({"tool": "web_search", "args": {"query": "more"}}),
                model=model,
                cost=0.0,
            )

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=always_search
        ):
            reports2 = asyncio.run(bot.forecast_questions([q], return_exceptions=True))
        self.assertEqual(len(reports2), 1)
        self.assertIsInstance(reports2[0], BaseException)
        rec2 = self.store.read_forecasts().records[-1]
        self.assertEqual(rec2.status, "failed")
        self.assertIn("CallBudgetExceeded", rec2.error or "")

    def test_second_opinion_mean_single_attempt_numeric_range_width_and_conditional_isolation(
        self,
    ) -> None:
        import litellm
        from forecasting_tools.data_models.questions import ConditionalQuestion

        # 1. Binary question with both by_class and second_opinion -> mean(0.45, 0.38) = 0.415, high
        so_link = replace(
            _BOOK.profiles["agent-free-second"].second_opinion,  # type: ignore[arg-type]
            min_interval_s=0.0,
            tokens_per_minute=None,
        )
        prof_both = replace(
            _AGENT_FREE_FAST,
            name="agent-both",
            method="by_class",
            second_opinion=so_link,
        )
        now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
        reasoning = "Polymarket prices the event at 40 percent, and the recent filings support a similar view."

        def _market_toolbox() -> Toolbox:
            assert prof_both.limits is not None
            return build_toolbox(
                prof_both.tools,
                prof_both.limits,
                read_page=lambda u: Page(u, "Polymarket shows Yes at 40%.", False, 1),
                search=lambda q, recent_days=None: [
                    SearchHit(
                        "Market odds",
                        "https://news.example/m",
                        "2026-12-20",
                        "Polymarket shows Yes 40% for this question.",
                    )
                ],
                fred=_FakeFredClient(),  # type: ignore[arg-type]
            )

        bot = build_agent_bot(
            profile=prof_both,
            run_metadata=run_metadata(_BOOK, prof_both),
            publish=False,
            reforecast=True,
            max_questions=None,
            store=self.store,
            run_label="test",
            make_toolbox=_market_toolbox,
            utc_now=lambda: now,
        )
        so_calls = {"n": 0}
        agent_turn = {"n": 0}

        async def model_with_second(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if model == so_link.model:
                so_calls["n"] += 1
                return _make_response(
                    json.dumps(
                        {
                            "tool": "finish",
                            "args": {"reasoning": reasoning, "probability": 0.38},
                        }
                    ),
                    model=model,
                    cost=0.0,
                )
            agent_turn["n"] += 1
            if agent_turn["n"] == 1:
                return _make_response(
                    json.dumps({"tool": "web_search", "args": {"query": "polymarket"}}),
                    model=model,
                    cost=0.0,
                )
            return _make_response(
                json.dumps(
                    {
                        "tool": "finish",
                        "args": {
                            "class": "ELECT",
                            "start": {
                                "kind": "price",
                                "value": 0.40,
                                "source": "Polymarket",
                                "date": "2026-12-20",
                                "same_question": True,
                            },
                            "reasoning": reasoning,
                            "probability": 0.45,
                        },
                    }
                ),
                model=model,
                cost=0.0,
            )

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=model_with_second
        ):
            reports = asyncio.run(bot.forecast_questions([_make_binary(3101, 4101)]))

        self.assertEqual(so_calls["n"], 1)
        self.assertAlmostEqual(float(reports[0].prediction), 0.415, delta=1e-9)
        self.assertIn(
            "Final number: the average of two forecasts made by different models "
            "from the same sources (45% and 38%).",
            reports[0].explanation,
        )
        conf_evts = [
            e.data for e in self.store.read_events().records if e.event == "forecast_confidence"
        ]
        self.assertEqual(len(conf_evts), 1)
        self.assertEqual(conf_evts[0]["level"], "high")
        self.assertAlmostEqual(conf_evts[0]["distance"], 0.015, places=6)
        self.assertEqual(conf_evts[0]["combined"], "mean(2)")
        self.assertTrue(conf_evts[0]["replayable"])

        # 2. Numeric question: second opinion NOT asked, range_width = (60-20)/(100-0) = 0.4
        so_calls["n"] = 0
        agent_turn["n"] = 0

        async def numeric_model(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if model == so_link.model:
                so_calls["n"] += 1
                raise AssertionError("second opinion must not run on numeric questions")
            agent_turn["n"] += 1
            if agent_turn["n"] == 1:
                return _make_response(
                    json.dumps({"tool": "web_search", "args": {"query": "index"}}),
                    model=model,
                    cost=0.0,
                )
            return _make_response(
                json.dumps(
                    {
                        "tool": "finish",
                        "args": {
                            "class": "MARKET",
                            "reasoning": reasoning,
                            "percentiles": {
                                "5": 10,
                                "10": 20,
                                "20": 30,
                                "40": 35,
                                "50": 40,
                                "60": 45,
                                "80": 55,
                                "90": 60,
                                "95": 70,
                            },
                        },
                    }
                ),
                model=model,
                cost=0.0,
            )

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=numeric_model
        ):
            asyncio.run(bot.forecast_questions([_make_numeric(3102, 4102)]))

        self.assertEqual(so_calls["n"], 0)
        num_conf = [
            e.data
            for e in self.store.read_events().records
            if e.event == "forecast_confidence" and e.data["forecast_question_id"] == 3102
        ][-1]
        self.assertEqual(num_conf["reason"], "question_type")
        self.assertEqual(num_conf["range_width"], 0.4)

        # 3. Conditional question: second opinion fails with 503 on yes child (1 request only);
        #    no child is still forecast because second opinion ran inside its own member_scope!
        cond_q = ConditionalQuestion(
            question_text="Conditional test",
            id_of_question=3103,
            id_of_post=4103,
            page_url="https://www.metaculus.com/questions/4103",
            parent=_make_binary(3104, 4104),
            child=_make_binary(3105, 4105),
            question_yes=_make_binary(3106, 4106),
            question_no=_make_binary(3107, 4107),
            tournament_slugs=["bot-testing-area"],
            already_forecasted=False,
            api_json={"id": 4103, "question": {"id": 3103, "my_forecasts": {"history": []}}},
        )
        so_calls["n"] = 0

        async def cond_model(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if model == so_link.model:
                so_calls["n"] += 1
                if so_calls["n"] == 1:
                    err = litellm.ServiceUnavailableError(
                        message="503 on yes child", model=model, llm_provider="gemini"
                    )
                    err.status_code = 503
                    raise err
                return _make_response(
                    json.dumps(
                        {"tool": "finish", "args": {"reasoning": reasoning, "probability": 0.60}}
                    ),
                    model=model,
                    cost=0.0,
                )
            if len(messages) == 2:
                return _make_response(
                    json.dumps({"tool": "web_search", "args": {"query": "cond"}}),
                    model=model,
                    cost=0.0,
                )
            return _make_response(
                json.dumps(
                    {"tool": "finish", "args": {"reasoning": reasoning, "probability": 0.40}}
                ),
                model=model,
                cost=0.0,
            )

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=cond_model):
            cond_reports = asyncio.run(bot.forecast_questions([cond_q]))

        self.assertEqual(len(cond_reports), 1)
        # Exactly 1 attempt for yes child (failed) + 1 attempt for no child (succeeded) = 2 calls
        self.assertEqual(so_calls["n"], 2)
        self.assertAlmostEqual(float(cond_reports[0].prediction.prediction_yes), 0.40, places=6)
        self.assertAlmostEqual(float(cond_reports[0].prediction.prediction_no), 0.50, places=6)

    def test_agent_default_takes_turns_while_second_opinion_and_baseline_do_not(self) -> None:
        prof_second = _BOOK.profiles["agent-free-second"]
        agent_bot = build_bot(
            profile=prof_second,
            run_metadata=run_metadata(_BOOK, prof_second),
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
        )
        self.assertIsInstance(agent_bot, AgentBot)
        assert isinstance(agent_bot, AgentBot)
        self.assertTrue(agent_bot.get_llm("default", "llm").take_turns)
        self.assertIsNotNone(agent_bot._second_opinion_llm)
        self.assertFalse(agent_bot._second_opinion_llm.take_turns)

        robo_bot = build_bot(
            profile=_TEMPLATE_DEFAULT,
            run_metadata=run_metadata(_BOOK, _TEMPLATE_DEFAULT),
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
        )
        self.assertIsInstance(robo_bot, RoboBot)
        self.assertFalse(robo_bot.get_llm("default", "llm").take_turns)
        self.assertFalse(robo_bot.get_llm("parser", "llm").take_turns)

    def test_log_config_options_and_methods_source_file(self) -> None:
        base_bot = build_agent_bot(
            profile=_AGENT_FREE,
            run_metadata=run_metadata(_BOOK, _AGENT_FREE),
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(_AGENT_FREE),
        )
        base_cfg = base_bot._build_log_config()
        self.assertNotIn("method", base_cfg)
        self.assertNotIn("second_opinion", base_cfg)

        prof_m = _BOOK.profiles["agent-free-methods"]
        methods_bot = build_agent_bot(
            profile=prof_m,
            run_metadata=run_metadata(_BOOK, prof_m),
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(prof_m),
        )
        methods_cfg = methods_bot._build_log_config()
        self.assertEqual(methods_cfg.get("method"), "by_class")
        self.assertNotIn("second_opinion", methods_cfg)

        prof_s = _BOOK.profiles["agent-free-second"]
        second_bot = build_agent_bot(
            profile=prof_s,
            run_metadata=run_metadata(_BOOK, prof_s),
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(prof_s),
        )
        second_cfg = second_bot._build_log_config()
        self.assertNotIn("method", second_cfg)
        self.assertEqual(second_cfg["second_opinion"]["model"], "gemini/gemini-3.6-flash")

        self.assertIn(
            (AGENT_DIR / "methods.toml").resolve(), [p.resolve() for p in _agent_sources()]
        )

    def test_not_asked_reason_step_results_time_boundary_and_confidence_error(self) -> None:
        so_link = replace(
            _BOOK.profiles["agent-free-second"].second_opinion,  # type: ignore[arg-type]
            min_interval_s=0.0,
            tokens_per_minute=None,
        )
        now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
        reasoning = "Polymarket prices the event at 40 percent, and the recent filings support this estimate."

        def _market_toolbox(prof: Profile) -> Any:
            assert prof.limits is not None

            def _factory() -> Toolbox:
                assert prof.limits is not None
                return build_toolbox(
                    prof.tools,
                    prof.limits,
                    read_page=lambda u: Page(u, "Polymarket shows Yes at 40%.", False, 1),
                    search=lambda q, recent_days=None: [
                        SearchHit(
                            "Market odds",
                            "https://news.example/m",
                            "2026-12-20",
                            "Polymarket shows Yes 40% for this question.",
                        )
                    ],
                    fred=_FakeFredClient(),  # type: ignore[arg-type]
                )

            return _factory

        # 1. Binary question with second_opinion only (no by_class) -> reason="not_asked", price_refused=None
        prof_second_only = replace(
            _AGENT_FREE_FAST,
            name="agent-second-only",
            method="playbook",
            second_opinion=so_link,
        )
        bot_so = build_agent_bot(
            profile=prof_second_only,
            run_metadata=run_metadata(_BOOK, prof_second_only),
            publish=False,
            reforecast=True,
            max_questions=None,
            store=self.store,
            run_label="test",
            make_toolbox=_market_toolbox(prof_second_only),
            utc_now=lambda: now,
        )

        async def second_only_model(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if model == so_link.model:
                return _make_response(
                    json.dumps(
                        {"tool": "finish", "args": {"reasoning": reasoning, "probability": 0.36}}
                    ),
                    model=model,
                    cost=0.0,
                )
            if len(messages) == 2:
                return _make_response(
                    json.dumps({"tool": "web_search", "args": {"query": "polymarket"}}),
                    model=model,
                    cost=0.0,
                )
            return _make_response(
                json.dumps(
                    {"tool": "finish", "args": {"reasoning": reasoning, "probability": 0.44}}
                ),
                model=model,
                cost=0.0,
            )

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=second_only_model
        ):
            rep_so = asyncio.run(bot_so.forecast_questions([_make_binary(3201, 4201)]))
        self.assertAlmostEqual(float(rep_so[0].prediction), 0.40, places=6)
        ev_na = [
            e.data
            for e in self.store.read_events().records
            if e.event == "forecast_confidence" and e.data["forecast_question_id"] == 3201
        ][-1]
        self.assertEqual(ev_na["reason"], "not_asked")
        self.assertEqual(ev_na["level"], "unknown")
        self.assertIsNone(ev_na["price_refused"])
        self.assertEqual(ev_na["combined"], "mean(2)")

        # 2. step_result: moved, kept, withdrew, with first populated
        prof_methods = replace(_AGENT_FREE_FAST, name="agent-methods-only", method="by_class")

        def _finish_price(prob: float, *, same_q: bool = True) -> str:
            return json.dumps(
                {
                    "tool": "finish",
                    "args": {
                        "class": "ELECT",
                        "start": {
                            "kind": "price",
                            "value": 0.40,
                            "source": "Polymarket",
                            "date": "2026-12-20",
                            "same_question": same_q,
                        },
                        "reasoning": reasoning,
                        "probability": prob,
                    },
                }
            )

        for idx, (second_reply, expected_result) in enumerate(
            [
                (_finish_price(0.45), "moved"),
                (_finish_price(0.68), "kept"),
                (_finish_price(0.70, same_q=False), "withdrew"),
            ]
        ):
            qid = 3210 + idx
            bot_m = build_agent_bot(
                profile=prof_methods,
                run_metadata=run_metadata(_BOOK, prof_methods),
                publish=False,
                reforecast=True,
                max_questions=None,
                store=self.store,
                run_label="test",
                make_toolbox=_market_toolbox(prof_methods),
                utc_now=lambda: now,
            )
            seq = iter(
                [
                    json.dumps({"tool": "web_search", "args": {"query": "polymarket"}}),
                    _finish_price(0.70),
                    second_reply,
                ]
            )

            async def _step_model(
                *, model: str, messages: list[dict[str, str]], _seq: Any = seq, **kwargs: Any
            ) -> ModelResponse:
                return _make_response(next(_seq), model=model, cost=0.0)

            with patch(
                "forecasting_tools.ai_models.general_llm.acompletion", side_effect=_step_model
            ):
                asyncio.run(bot_m.forecast_questions([_make_binary(qid, qid + 1000)]))

            ev_step = [
                e.data
                for e in self.store.read_events().records
                if e.event == "forecast_confidence" and e.data["forecast_question_id"] == qid
            ][-1]
            self.assertEqual(ev_step["step_result"], expected_result)
            self.assertEqual(ev_step["first"], {"value": 0.7, "price": 0.4, "distance": 0.3})

        # 3. Second opinion time boundary: exactly 120s left -> not called ("no time"); 121s -> called
        for qid, remaining_s, expect_called in ((3220, 120.0, False), (3221, 121.0, True)):
            fake_now = [0.0]
            bot_tb = build_agent_bot(
                profile=prof_second_only,
                run_metadata=run_metadata(_BOOK, prof_second_only),
                publish=False,
                reforecast=True,
                max_questions=None,
                store=self.store,
                run_label="test",
                make_toolbox=_market_toolbox(prof_second_only),
                utc_now=lambda: now,
            )
            assert bot_tb._model_pool is not None
            bot_tb._model_pool.clock = lambda _t=fake_now: _t[0]
            bot_tb.configure_runtime(
                pool=bot_tb._model_pool,
                max_questions=1,
                max_calls_per_question=100,
                members_to_stop_rounds=1,
                question_budget_s=1000.0,
                utc_now=lambda: now,
            )
            so_seen = {"n": 0}

            async def _boundary_model(
                *,
                model: str,
                messages: list[dict[str, str]],
                _t: list[float] = fake_now,
                _rem: float = remaining_s,
                _seen: dict[str, int] = so_seen,
                **kwargs: Any,
            ) -> ModelResponse:
                if model == so_link.model:
                    _seen["n"] += 1
                    return _make_response(
                        json.dumps(
                            {
                                "tool": "finish",
                                "args": {"reasoning": reasoning, "probability": 0.60},
                            }
                        ),
                        model=model,
                        cost=0.0,
                    )
                if len(messages) == 2:
                    return _make_response(
                        json.dumps({"tool": "web_search", "args": {"query": "polymarket"}}),
                        model=model,
                        cost=0.0,
                    )
                _t[0] = 1000.0 - _rem
                return _make_response(
                    json.dumps(
                        {"tool": "finish", "args": {"reasoning": reasoning, "probability": 0.40}}
                    ),
                    model=model,
                    cost=0.0,
                )

            with patch(
                "forecasting_tools.ai_models.general_llm.acompletion", side_effect=_boundary_model
            ):
                reps = asyncio.run(bot_tb.forecast_questions([_make_binary(qid, qid + 1000)]))

            ev_tb = [
                e.data
                for e in self.store.read_events().records
                if e.event == "forecast_confidence" and e.data["forecast_question_id"] == qid
            ][-1]
            if expect_called:
                self.assertEqual(so_seen["n"], 1)
                self.assertAlmostEqual(float(reps[0].prediction), 0.50, places=6)
                self.assertIsNone(ev_tb["second"]["error"])
            else:
                self.assertEqual(so_seen["n"], 0)
                self.assertAlmostEqual(float(reps[0].prediction), 0.40, places=6)
                self.assertEqual(ev_tb["second"]["error"], "no time")

        # 4. _build_confidence_payload raises -> agent's number stands, reason="error", warning hides error text
        bot_err = build_agent_bot(
            profile=prof_second_only,
            run_metadata=run_metadata(_BOOK, prof_second_only),
            publish=False,
            reforecast=True,
            max_questions=None,
            store=self.store,
            run_label="test",
            make_toolbox=_market_toolbox(prof_second_only),
            utc_now=lambda: now,
        )
        with (
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion", side_effect=second_only_model
            ),
            patch(
                "bot_runtime.agent_bot._build_confidence_payload",
                side_effect=RuntimeError("SENSITIVE_INTERNAL_DETAIL_XYZ"),
            ),
            self.assertLogs("bot_runtime.agent_bot", level="WARNING") as logs,
        ):
            rep_err = asyncio.run(bot_err.forecast_questions([_make_binary(3230, 4230)]))

        self.assertAlmostEqual(float(rep_err[0].prediction), 0.44, places=6)
        self.assertTrue(any("RuntimeError" in line for line in logs.output))
        self.assertFalse(any("SENSITIVE_INTERNAL_DETAIL_XYZ" in line for line in logs.output))
        ev_err = [
            e.data
            for e in self.store.read_events().records
            if e.event == "forecast_confidence" and e.data["forecast_question_id"] == 3230
        ][-1]
        self.assertEqual(ev_err["reason"], "error")
        self.assertEqual(ev_err["level"], "unknown")
        self.assertAlmostEqual(ev_err["final"], 0.44, places=6)

    def test_early_answer_config_chain_failure_second_try_and_held_fallback(self) -> None:
        import litellm

        # Config has early_answer only when enabled
        base_bot = build_agent_bot(
            profile=_AGENT_FREE,
            run_metadata=run_metadata(_BOOK, _AGENT_FREE),
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(_AGENT_FREE),
        )
        self.assertNotIn("early_answer", base_bot._build_log_config())

        prof_early_real = _BOOK.profiles["agent-free-early"]
        early_cfg_bot = build_agent_bot(
            profile=prof_early_real,
            run_metadata=run_metadata(_BOOK, prof_early_real),
            publish=False,
            reforecast=False,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(prof_early_real),
        )
        self.assertIs(early_cfg_bot._build_log_config().get("early_answer"), True)

        single_link = replace(_AGENT_FREE_FAST.forecast[0], attempts=1, retry_in_rounds=False)
        prof_early = replace(
            _AGENT_FREE_FAST,
            name="agent-early-fast",
            forecast=(single_link,),
            early_answer=True,
        )

        def _err_503(model: str) -> Exception:
            err = litellm.ServiceUnavailableError(message="503", model=model, llm_provider="gemini")
            err.status_code = 503
            return err

        # 1. Chain fails after two replies -> status ok, dry_run, marked forecast_confidence event
        bot1 = build_agent_bot(
            profile=prof_early,
            run_metadata=run_metadata(_BOOK, prof_early),
            publish=False,
            reforecast=True,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(prof_early),
        )
        seq1 = iter(
            [
                json.dumps({"tool": "web_search", "args": {"query": "outlook"}}),
                json.dumps(
                    {
                        "estimate": {"probability": 0.18, "why": "Initial weather signal."},
                        "tool": "open_page",
                        "args": {"url": "https://example.org/p1"},
                    }
                ),
            ]
        )

        async def _model1(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            nxt = next(seq1, None)
            if nxt is None:
                raise _err_503(model)
            return _make_response(nxt, model=model, cost=0.0)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_model1):
            reps1 = asyncio.run(bot1.forecast_questions([_make_binary(3301, 4301)]))

        self.assertEqual(len(reps1), 1)
        self.assertAlmostEqual(float(reps1[0].prediction), 0.18, places=6)
        rec1 = [r for r in self.store.read_forecasts().records if r.question_id == 3301][-1]
        self.assertEqual(rec1.status, "ok")
        self.assertEqual(rec1.submit_status, "dry_run")
        conf1 = [
            e.data
            for e in self.store.read_events().records
            if e.event == "forecast_confidence" and e.data["forecast_question_id"] == 3301
        ][-1]
        self.assertIs(conf1.get("early"), True)
        self.assertEqual(conf1["reason"], "early_answer")

        # 2. Three invalid replies in first try, then a good second try -> second try's final answer, not early
        bot2 = build_agent_bot(
            profile=prof_early,
            run_metadata=run_metadata(_BOOK, prof_early),
            publish=False,
            reforecast=True,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(prof_early),
        )
        good_reason = "Second try gathered the evidence properly and produced a full forecast."
        seq2 = iter(
            [
                json.dumps({"tool": "web_search", "args": {"query": "outlook"}}),
                json.dumps(
                    {
                        "estimate": {"probability": 0.18},
                        "tool": "open_page",
                        "args": {"url": "https://example.org/p1"},
                    }
                ),
                "not json 1",
                "not json 2",
                "not json 3",
                json.dumps({"tool": "web_search", "args": {"query": "outlook 2"}}),
                json.dumps(
                    {"tool": "finish", "args": {"reasoning": good_reason, "probability": 0.62}}
                ),
            ]
        )

        async def _model2(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            return _make_response(next(seq2), model=model, cost=0.0)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_model2):
            reps2 = asyncio.run(bot2.forecast_questions([_make_binary(3302, 4302)]))

        self.assertAlmostEqual(float(reps2[0].prediction), 0.62, places=6)
        fin2 = [
            e.data
            for e in self.store.read_events().records
            if e.event == "agent_finished" and e.question_id == 3302
        ]
        self.assertEqual(len(fin2), 2)
        self.assertFalse(fin2[-1]["early_answer"])

        # 3. Three invalid replies after an estimate, then second try chain fails before reading -> first try's estimate used
        bot3 = build_agent_bot(
            profile=prof_early,
            run_metadata=run_metadata(_BOOK, prof_early),
            publish=False,
            reforecast=True,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(prof_early),
        )
        seq3 = iter(
            [
                json.dumps({"tool": "web_search", "args": {"query": "outlook"}}),
                json.dumps(
                    {
                        "estimate": {"probability": 0.27, "why": "First try estimate."},
                        "tool": "open_page",
                        "args": {"url": "https://example.org/p1"},
                    }
                ),
                "not json 1",
                "not json 2",
                "not json 3",
            ]
        )

        async def _model3(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            nxt = next(seq3, None)
            if nxt is None:
                raise _err_503(model)
            return _make_response(nxt, model=model, cost=0.0)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_model3):
            reps3 = asyncio.run(bot3.forecast_questions([_make_binary(3303, 4303)]))

        self.assertAlmostEqual(float(reps3[0].prediction), 0.27, places=6)
        fin3 = [
            e.data
            for e in self.store.read_events().records
            if e.event == "agent_finished" and e.question_id == 3303
        ]
        self.assertEqual(len(fin3), 2)
        self.assertFalse(fin3[0]["early_answer"])
        self.assertTrue(fin3[1]["early_answer"])
        self.assertEqual(fin3[1]["early_from"], "earlier_try")
        conf3 = [
            e.data
            for e in self.store.read_events().records
            if e.event == "forecast_confidence" and e.data["forecast_question_id"] == 3303
        ][-1]
        self.assertIs(conf3.get("early"), True)
        self.assertEqual(conf3["reason"], "early_answer")

        # 4. By class, early, without a price -> reason is early_answer (not no_price)
        prof_cls_early = replace(prof_early, name="agent-cls-early", method="by_class")
        bot4 = build_agent_bot(
            profile=prof_cls_early,
            run_metadata=run_metadata(_BOOK, prof_cls_early),
            publish=False,
            reforecast=True,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(prof_cls_early),
        )
        seq4 = iter(
            [
                json.dumps({"tool": "web_search", "args": {"query": "outlook"}}),
                json.dumps(
                    {
                        "estimate": {"probability": 0.31, "why": "Base rate without market price."},
                        "tool": "open_page",
                        "args": {"url": "https://example.org/p1"},
                    }
                ),
            ]
        )

        async def _model4(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            nxt = next(seq4, None)
            if nxt is None:
                raise _err_503(model)
            return _make_response(nxt, model=model, cost=0.0)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_model4):
            reps4 = asyncio.run(bot4.forecast_questions([_make_binary(3304, 4304)]))

        self.assertAlmostEqual(float(reps4[0].prediction), 0.31, places=6)
        conf4 = [
            e.data
            for e in self.store.read_events().records
            if e.event == "forecast_confidence" and e.data["forecast_question_id"] == 3304
        ][-1]
        self.assertIs(conf4.get("early"), True)
        self.assertEqual(conf4["reason"], "early_answer")
        self.assertEqual(conf4["level"], "unknown")

    def test_build_agent_bot_passes_utc_today_to_toolbox_per_run(self) -> None:
        # T22: utc_now on two days (second with negative offset crossing midnight) -> UTC date of each run
        seen_todays: list[date | None] = []
        current_now = [datetime(2026, 12, 24, 10, 0, tzinfo=UTC)]

        def _record_toolbox(*args: Any, **kwargs: Any) -> Toolbox:
            seen_todays.append(kwargs.get("today"))
            return build_toolbox(*args, **kwargs)

        with patch("bot_runtime.agent_bot.build_toolbox", side_effect=_record_toolbox):
            bot = build_agent_bot(
                profile=_AGENT_FREE_FAST,
                run_metadata=run_metadata(_BOOK, _AGENT_FREE_FAST),
                publish=False,
                reforecast=True,
                max_questions=2,
                store=self.store,
                run_label="test",
                utc_now=lambda: current_now[0],
            )
            bot._make_toolbox()
            current_now[0] = datetime(2026, 12, 25, 22, 30, tzinfo=timezone(timedelta(hours=-3)))
            bot._make_toolbox()

        self.assertEqual(seen_todays, [date(2026, 12, 24), date(2026, 12, 26)])

    def test_fred_comment_includes_short_credit_and_full_notice(self) -> None:
        # T23: comment of a run with FRED contains short credit and full notice on one line
        bot = build_agent_bot(
            profile=_AGENT_FREE_FAST,
            run_metadata=run_metadata(_BOOK, _AGENT_FREE_FAST),
            publish=False,
            reforecast=True,
            max_questions=1,
            store=self.store,
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(_AGENT_FREE_FAST),
        )
        reasoning = (
            "The latest FRED Treasury reading and empirical range support a moderate probability."
        )
        seq = iter(
            [
                json.dumps(
                    {
                        "tool": "fred_series",
                        "args": {
                            "series_id": "DGS10",
                            "target_date": "2026-12-03",
                            "threshold": 4.2,
                        },
                    }
                ),
                json.dumps(
                    {"tool": "finish", "args": {"reasoning": reasoning, "probability": 0.45}}
                ),
            ]
        )

        async def _fred_model(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            return _make_response(next(seq), model=model, cost=0.0)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_fred_model):
            reports = asyncio.run(bot.forecast_questions([_make_binary(3401, 4401)]))

        self.assertEqual(len(reports), 1)
        expected_line = f"Data: FRED®, Federal Reserve Bank of St. Louis. {FRED_API_NOTICE}"
        self.assertIn(expected_line, reports[0].explanation)


if __name__ == "__main__":
    unittest.main()
