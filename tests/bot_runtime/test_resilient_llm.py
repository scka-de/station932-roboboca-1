from __future__ import annotations

import asyncio
import heapq
import os
import socket
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import litellm
from forecasting_tools.data_models.binary_report import BinaryPrediction
from forecasting_tools.helpers.structure_output import structure_output
from litellm.files.main import ModelResponse
from litellm.types.utils import Choices, Message, Usage

from bot_runtime.failures import FailureKind
from bot_runtime.profiles import load_profiles
from bot_runtime.resilient_llm import (
    AllModelsFailed,
    CallBudgetExceeded,
    DeadlineExceeded,
    ModelPool,
    ResilientLlm,
    _record_terminal,
    another_try_follows,
    held_early,
    hold_early,
    member_scope,
    note_last_try,
    note_member_succeeded,
    question_scope,
    turn_groups,
)
from bot_runtime.settings import ROUND_WAITS_S, ModelLink


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


def _make_response(
    content: str | None = "Probability: 50%",
    *,
    model: str = "gemini/gemma-4-31b-it",
    finish_reason: str = "stop",
    native_finish_reason: str | None = None,
    reasoning_content: str | None = None,
    no_choices: bool = False,
    cost: float | None = None,
    reasoning_tokens: int | None = None,
) -> ModelResponse:
    resp = ModelResponse()
    resp.model = model
    usage_kwargs: dict[str, Any] = {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }
    if reasoning_tokens is not None:
        usage_kwargs["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    resp.usage = Usage(**usage_kwargs)
    if cost is not None:
        resp.usage.cost = cost
    if no_choices:
        resp.choices = []
        return resp
    msg = Message(role="assistant", content=content)
    if reasoning_content is not None:
        msg.reasoning_content = reasoning_content
    choice = Choices(message=msg, finish_reason=finish_reason, index=0)
    if native_finish_reason is not None:
        choice.provider_specific_fields = {"native_finish_reason": native_finish_reason}
    resp.choices = [choice]
    return resp


class FakeClock:
    """Deterministic virtual clock and asyncio sleep driver."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start
        self._seq = 0
        self._waiters: list[tuple[float, int, asyncio.Future[None]]] = []
        self._driver_task: asyncio.Task[None] | None = None

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds

    async def sleep(self, delay: float) -> None:
        if delay <= 0:
            await asyncio.sleep(0)
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._seq += 1
        heapq.heappush(self._waiters, (self._now + delay, self._seq, fut))
        if self._driver_task is None or self._driver_task.done():
            self._driver_task = loop.create_task(self._drive())
        await fut

    async def _drive(self) -> None:
        while self._waiters:
            # Wait briefly so all runnable tasks (including GeneralLlm's 10us sleep) settle
            await asyncio.sleep(0.001)
            for _ in range(5):
                await asyncio.sleep(0)
            while self._waiters and self._waiters[0][2].cancelled():
                heapq.heappop(self._waiters)
            if not self._waiters:
                break
            wake_t, _, fut = heapq.heappop(self._waiters)
            if wake_t > self._now:
                self._now = wake_t
            if not fut.done():
                fut.set_result(None)


def _links_3() -> tuple[ModelLink, ModelLink, ModelLink]:
    return (
        ModelLink(
            "gemini/gemma-4-31b-it",
            "gemini/gemma-4-31b-it",
            120.0,
            3,
            2.2,
            14_400,
            key="gemma-31b",
            retry_in_rounds=True,
        ),
        ModelLink(
            "gemini/gemma-4-26b-a4b-it",
            "gemini/gemma-4-26b-a4b-it",
            120.0,
            3,
            2.2,
            14_400,
            key="gemma-26b",
            retry_in_rounds=True,
        ),
        ModelLink(
            "openrouter/google/gemma-4-31b-it:free",
            "openrouter:free",
            120.0,
            2,
            3.5,
            None,
            key="gemma-31b-or",
            retry_in_rounds=False,
        ),
    )


class _IsolatedLlmTest(unittest.TestCase):
    def setUp(self) -> None:
        self._env = patch.dict(os.environ, {"LITELLM_LOCAL_MODEL_COST_MAP": "True"}, clear=True)
        self._env.start()
        self._c1 = patch.object(socket.socket, "connect", _block_network)
        self._c2 = patch.object(socket.socket, "connect_ex", _block_network)
        self._c1.start()
        self._c2.start()

    def tearDown(self) -> None:
        self._c2.stop()
        self._c1.stop()
        self._env.stop()


class TestResilientLlm(_IsolatedLlmTest):
    def test_main_down_falls_back_after_3_attempts_and_recovers_on_transient(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        llm = ResilientLlm("default", _links_3(), pool, temperature=0.3)

        seen: list[str] = []

        async def fake_acompletion(*, model: str, **kwargs: Any) -> ModelResponse:
            seen.append(model)
            if model == "gemini/gemma-4-31b-it":
                err = litellm.ServiceUnavailableError(
                    message="high demand", model=model, llm_provider="gemini"
                )
                err.status_code = 503
                raise err
            return _make_response("fallback answer", model=model)

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=fake_acompletion
        ):
            out = asyncio.run(llm.invoke("hi"))

        self.assertEqual(out, "fallback answer")
        self.assertEqual(
            seen,
            [
                "gemini/gemma-4-31b-it",
                "gemini/gemma-4-31b-it",
                "gemini/gemma-4-31b-it",
                "gemini/gemma-4-26b-a4b-it",
            ],
        )

        # Transient recovery: 503 once, then ok on link 0
        clock2 = FakeClock()
        pool2 = ModelPool(clock=clock2.now, sleep=clock2.sleep, random=lambda: 0.0)
        llm2 = ResilientLlm("default", _links_3(), pool2, temperature=0.3)
        calls2: list[str] = []

        async def fake_recover(*, model: str, **kwargs: Any) -> ModelResponse:
            calls2.append(model)
            if len(calls2) == 1:
                err = litellm.ServiceUnavailableError(
                    message="503", model=model, llm_provider="gemini"
                )
                err.status_code = 503
                raise err
            return _make_response("recovered", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=fake_recover):
            out2 = asyncio.run(llm2.invoke("hi"))
        self.assertEqual(out2, "recovered")
        self.assertEqual(calls2, ["gemini/gemma-4-31b-it", "gemini/gemma-4-31b-it"])

    def test_truncated_and_thinking_only_and_blocked(self) -> None:
        # temperature 0.3: 2 calls on link 0 without wait
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        llm_warm = ResilientLlm("default", _links_3(), pool, temperature=0.3)
        calls_warm: list[str] = []

        async def trunc_then_ok(*, model: str, **kwargs: Any) -> ModelResponse:
            calls_warm.append(model)
            if len(calls_warm) == 1:
                return _make_response("cut", model=model, finish_reason="length")
            return _make_response("full", model=model, finish_reason="stop")

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=trunc_then_ok
        ):
            self.assertEqual(asyncio.run(llm_warm.invoke("hi")), "full")
        self.assertEqual(calls_warm, ["gemini/gemma-4-31b-it", "gemini/gemma-4-31b-it"])

        # temperature 0: 1 call on link 0, then moves to link 1
        clock0 = FakeClock()
        pool0 = ModelPool(clock=clock0.now, sleep=clock0.sleep, random=lambda: 0.0)
        llm_cold = ResilientLlm("parser", _links_3(), pool0, temperature=0.0)
        calls_cold: list[str] = []

        async def trunc_cold(*, model: str, **kwargs: Any) -> ModelResponse:
            calls_cold.append(model)
            if model == "gemini/gemma-4-31b-it":
                return _make_response("cut", model=model, finish_reason="length")
            return _make_response("full2", model=model, finish_reason="stop")

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=trunc_cold):
            self.assertEqual(asyncio.run(llm_cold.invoke("hi")), "full2")
        self.assertEqual(calls_cold, ["gemini/gemma-4-31b-it", "gemini/gemma-4-26b-a4b-it"])

        # thinking only rejected, blocked moves to next link after 1 call
        clock3 = FakeClock()
        pool3 = ModelPool(clock=clock3.now, sleep=clock3.sleep, random=lambda: 0.0)
        llm3 = ResilientLlm("default", _links_3(), pool3, temperature=0.0)
        calls3: list[str] = []

        async def bad_then_ok(*, model: str, **kwargs: Any) -> ModelResponse:
            calls3.append(model)
            if model == "gemini/gemma-4-31b-it":
                return _make_response(None, model=model, reasoning_content="secret thought")
            if model == "gemini/gemma-4-26b-a4b-it":
                return _make_response("blocked", model=model, finish_reason="content_filter")
            return _make_response("clean", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=bad_then_ok):
            self.assertEqual(asyncio.run(llm3.invoke("hi")), "clean")
        self.assertEqual(
            calls3,
            [
                "gemini/gemma-4-31b-it",
                "gemini/gemma-4-26b-a4b-it",
                "openrouter/google/gemma-4-31b-it:free",
            ],
        )

    def test_parser_dead_chain_through_structure_output_makes_only_3_calls(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        parser = ResilientLlm("parser", _links_3(), pool, temperature=0.0)
        calls: list[str] = []

        async def all_400(*, model: str, **kwargs: Any) -> ModelResponse:
            calls.append(model)
            err = litellm.BadRequestError(message="bad request", model=model, llm_provider="gemini")
            err.status_code = 400
            raise err

        class _InstantAsyncio:
            @staticmethod
            async def sleep(delay: float) -> None:
                return None

        async def run_parse() -> None:
            with member_scope():
                await structure_output(
                    "Probability: 40%",
                    BinaryPrediction,
                    model=parser,
                    num_validation_samples=2,
                )

        with (
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=all_400),
            patch("forecasting_tools.util.misc.asyncio", _InstantAsyncio),
        ):
            with self.assertRaises(AllModelsFailed):
                asyncio.run(run_parse())

        self.assertEqual(len(calls), 3)

    def test_circuit_breaker_probe_and_last_chance(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        llm = ResilientLlm("default", _links_3(), pool, temperature=0.3)

        main_ok = {"val": False}
        seen_by_invoke: list[list[str]] = []
        current_calls: list[str] = []

        async def fake_ac(*, model: str, **kwargs: Any) -> ModelResponse:
            current_calls.append(model)
            if model == "gemini/gemma-4-31b-it" and not main_ok["val"]:
                err = litellm.ServiceUnavailableError(
                    message="503", model=model, llm_provider="gemini"
                )
                err.status_code = 503
                raise err
            return _make_response("ok", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=fake_ac):
            for _ in range(4):
                current_calls = []
                asyncio.run(llm.invoke("hi"))
                seen_by_invoke.append(list(current_calls))

            # 4th call skipped main model and started at 26b
            self.assertEqual(seen_by_invoke[3], ["gemini/gemma-4-26b-a4b-it"])

            # Advance 300s: 5 concurrent calls -> exactly 1 probe attempt on main model, then skipped 300s more
            clock.advance(300.0)
            probe_calls: list[str] = []

            async def fake_probe(*, model: str, **kwargs: Any) -> ModelResponse:
                probe_calls.append(model)
                if model == "gemini/gemma-4-31b-it":
                    err = litellm.ServiceUnavailableError(
                        message="still down", model=model, llm_provider="gemini"
                    )
                    err.status_code = 503
                    raise err
                return _make_response("ok", model=model)

            async def run_five() -> None:
                await asyncio.gather(*(llm.invoke("hi") for _ in range(5)))

            with patch(
                "forecasting_tools.ai_models.general_llm.acompletion", side_effect=fake_probe
            ):
                asyncio.run(run_five())
            self.assertEqual(probe_calls.count("gemini/gemma-4-31b-it"), 1)

            # Still skipped right after failed probe (for 300s more)
            current_calls = []
            asyncio.run(llm.invoke("hi"))
            self.assertNotIn("gemini/gemma-4-31b-it", current_calls)

    def test_breaker_last_chance_recovers_and_all_skipped_tries_each_once(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        links = _links_3()
        llm = ResilientLlm("default", links, pool, temperature=0.3)

        # Trip breakers on both Google links
        for idx in (0, 1):
            for _ in range(3):
                pool.record_link_giveup(links[idx], FailureKind.SERVER)

        calls: list[str] = []

        async def or_fails_31b_works(*, model: str, **kwargs: Any) -> ModelResponse:
            calls.append(model)
            if model == "gemini/gemma-4-31b-it":
                return _make_response("31b back!", model=model)
            err = litellm.ServiceUnavailableError(message="503", model=model, llm_provider="x")
            err.status_code = 503
            raise err

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=or_fails_31b_works
        ):
            out = asyncio.run(llm.invoke("hi"))
        self.assertEqual(out, "31b back!")
        self.assertEqual(calls[-1], "gemini/gemma-4-31b-it")

        # All 3 skipped, all fail -> each tried once then AllModelsFailed
        for lk in links:
            for _ in range(3):
                pool.record_link_giveup(lk, FailureKind.SERVER)
        tried: list[str] = []

        async def all_fail(*, model: str, **kwargs: Any) -> ModelResponse:
            tried.append(model)
            err = litellm.ServiceUnavailableError(message="503", model=model, llm_provider="x")
            err.status_code = 503
            raise err

        async def run_all_skipped() -> None:
            # Short deadline (< 60 + 120) isolates the single breaker last-chance walk
            with question_scope(100.0, 150, members_to_stop_rounds=3, clock=clock.now):
                await llm.invoke("hi")

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=all_fail):
            with self.assertRaises(AllModelsFailed):
                asyncio.run(run_all_skipped())
        self.assertEqual(
            tried,
            [
                "gemini/gemma-4-31b-it",
                "gemini/gemma-4-26b-a4b-it",
                "openrouter/google/gemma-4-31b-it:free",
            ],
        )

    def test_token_pacing_window_and_too_large_and_shared_daily_quota(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        links = _links_3()
        llm = ResilientLlm("default", links, pool, temperature=0.3)

        start_times: list[float] = []

        async def record_start(*, model: str, **kwargs: Any) -> ModelResponse:
            start_times.append(clock.now())
            return _make_response("ok", model=model)

        prompt_6k = "a" * 18_000  # 6,000 tokens each
        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=record_start):
            asyncio.run(
                asyncio.gather(
                    llm.invoke(prompt_6k),
                    llm.invoke(prompt_6k),
                    llm.invoke(prompt_6k),
                )
            )
        self.assertEqual(len(start_times), 3)
        self.assertLess(start_times[1] - start_times[0], 10.0)
        self.assertGreaterEqual(start_times[2] - start_times[0], 60.0)

        # Prompt above 14,400 tokens alone skips Google links without a call
        too_large = "b" * 43_203  # 14,401 tokens
        called_models: list[str] = []

        async def track_model(*, model: str, **kwargs: Any) -> ModelResponse:
            called_models.append(model)
            return _make_response("ok", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=track_model):
            asyncio.run(llm.invoke(too_large))
        self.assertEqual(called_models, ["openrouter/google/gemma-4-31b-it:free"])

        # Shared daily quota on OpenRouter skips other :free model, while Google 31b daily 429 does not skip 26b
        clock2 = FakeClock()
        pool2 = ModelPool(clock=clock2.now, sleep=clock2.sleep, random=lambda: 0.0)
        or_31 = ModelLink(
            "openrouter/google/gemma-4-31b-it:free", "openrouter:free", 120.0, 2, 3.5, None
        )
        or_26 = ModelLink(
            "openrouter/google/gemma-4-26b-a4b-it:free", "openrouter:free", 120.0, 2, 3.5, None
        )
        g_31, g_26, _ = _links_3()

        pool2.record_daily_quota(or_31)
        self.assertTrue(pool2.is_skipped(or_31))
        self.assertTrue(pool2.is_skipped(or_26))

        pool2.record_daily_quota(g_31)
        self.assertTrue(pool2.is_skipped(g_31))
        self.assertFalse(pool2.is_skipped(g_26))

    def test_google_hangs_openrouter_answers_and_everything_hangs_and_call_budget(self) -> None:
        # Everything hangs, close_time null -> ~600s, AllModelsFailed
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        llm = ResilientLlm("default", _links_3(), pool, temperature=0.3)

        async def hang(*, model: str, **kwargs: Any) -> ModelResponse:
            await clock.sleep(10_000.0)
            return _make_response("never")

        async def run_hang_1200() -> None:
            with question_scope(1200.0, 100, members_to_stop_rounds=3, clock=clock.now):
                await llm.invoke("hi")

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=hang):
            with self.assertRaises(AllModelsFailed):
                asyncio.run(run_hang_1200())
        self.assertLessEqual(clock.now(), 1200.0)

        # Everything hangs with 360s deadline (close in 480s - 120s margin) -> DeadlineExceeded at 360s
        clock2 = FakeClock()
        pool2 = ModelPool(clock=clock2.now, sleep=clock2.sleep, random=lambda: 0.0)
        llm2 = ResilientLlm("default", _links_3(), pool2, temperature=0.3)

        async def hang2(*, model: str, **kwargs: Any) -> ModelResponse:
            await clock2.sleep(10_000.0)
            return _make_response("never")

        async def run_hang_360() -> None:
            with question_scope(360.0, 100, members_to_stop_rounds=3, clock=clock2.now):
                await llm2.invoke("hi")

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=hang2):
            with self.assertRaises(DeadlineExceeded):
                asyncio.run(run_hang_360())
        self.assertAlmostEqual(clock2.now(), 360.0, delta=1.0)

        # Call budget limit 4 -> 5th call not made, CallBudgetExceeded
        clock3 = FakeClock()
        pool3 = ModelPool(clock=clock3.now, sleep=clock3.sleep, random=lambda: 0.0)
        llm3 = ResilientLlm("default", _links_3(), pool3, temperature=0.3)
        made = {"n": 0}

        async def count_ok(*, model: str, **kwargs: Any) -> ModelResponse:
            made["n"] += 1
            return _make_response("ok", model=model)

        async def run_budget() -> None:
            with question_scope(1200.0, 4, members_to_stop_rounds=3, clock=clock3.now):
                for _ in range(5):
                    await llm3.invoke("hi")

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=count_ok):
            with self.assertRaises(CallBudgetExceeded):
                asyncio.run(run_budget())
        self.assertEqual(made["n"], 4)

    def test_to_dict_includes_fallbacks_and_no_credentials(self) -> None:
        pool = ModelPool()
        links = _links_3()
        llm1 = ResilientLlm("default", links, pool, temperature=0.3)
        llm2 = ResilientLlm(
            "default",
            (
                links[0],
                links[1],
                ModelLink(
                    "openrouter/google/gemma-4-26b-a4b-it:free",
                    "openrouter:free",
                    120.0,
                    2,
                    3.5,
                    None,
                ),
            ),
            pool,
            temperature=0.3,
        )
        d1 = llm1.to_dict()
        d2 = llm2.to_dict()
        self.assertEqual(len(d1["fallbacks"]), 2)
        self.assertNotEqual(d1, d2)
        self.assertNotIn("api_key", d1)

    def test_rounds_permanent_400_starts_no_new_round(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        llm = ResilientLlm("default", _links_3(), pool, temperature=0.3)
        calls: list[str] = []

        async def all_400(*, model: str, **kwargs: Any) -> ModelResponse:
            calls.append(model)
            err = litellm.BadRequestError(message="bad request", model=model, llm_provider="gemini")
            err.status_code = 400
            raise err

        async def run_400() -> None:
            with question_scope(1200.0, 150, members_to_stop_rounds=3, clock=clock.now):
                await llm.invoke("hi")

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=all_400):
            with self.assertRaises(AllModelsFailed):
                asyncio.run(run_400())

        self.assertEqual(len(calls), 3)
        self.assertLess(clock.now(), 60.0)

    def test_rounds_without_question_deadline_stop_after_listed_waits(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        llm = ResilientLlm("default", _links_3(), pool, temperature=0.3)

        async def all_503(*, model: str, **kwargs: Any) -> ModelResponse:
            # A plain exception would be handled as one more failed attempt and never end a runaway loop.
            if clock.now() > 5_000.0:
                raise asyncio.CancelledError("rounds never stopped")
            err = litellm.ServiceUnavailableError(
                message="high demand", model=model, llm_provider="gemini"
            )
            err.status_code = 503
            raise err

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=all_503):
            with self.assertRaises(AllModelsFailed):
                asyncio.run(llm.invoke("hi"))

        self.assertGreaterEqual(clock.now(), sum(ROUND_WAITS_S))

    def test_link_budget_skips_attempt_when_under_30s_left(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        llm = ResilientLlm("default", _links_3(), pool, temperature=0.3)
        attempts_31b = {"n": 0}
        models_called: list[str] = []

        async def timeout_then_slow_503(*, model: str, **kwargs: Any) -> ModelResponse:
            models_called.append(model)
            if model == "gemini/gemma-4-31b-it":
                attempts_31b["n"] += 1
                if attempts_31b["n"] == 1:
                    await clock.sleep(500.0)  # hits 120s timeout
                    return _make_response("never")
                # Attempt 2 consumes 55s -> 120 + 2.5 + 55 = 177.5s used (< 30s left of 200s)
                await clock.sleep(55.0)
                err = litellm.ServiceUnavailableError(
                    message="503", model=model, llm_provider="gemini"
                )
                err.status_code = 503
                raise err
            return _make_response("fallback ok", model=model)

        async def run_it() -> str:
            with question_scope(1200.0, 150, members_to_stop_rounds=3, clock=clock.now):
                return await llm.invoke("hi")

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=timeout_then_slow_503
        ):
            out = asyncio.run(run_it())

        self.assertEqual(out, "fallback ok")
        self.assertEqual(attempts_31b["n"], 2)
        self.assertEqual(
            models_called,
            [
                "gemini/gemma-4-31b-it",
                "gemini/gemma-4-31b-it",
                "gemini/gemma-4-26b-a4b-it",
            ],
        )

    def test_default_request_and_custom_request_options_and_to_dict(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        links = _links_3()
        llm_default = ResilientLlm("default", links, pool, temperature=0.3)
        llm_parser = ResilientLlm("parser", links, pool, temperature=0.0)
        seen_kwargs: list[dict[str, Any]] = []

        async def capture(**kwargs: Any) -> ModelResponse:
            seen_kwargs.append(dict(kwargs))
            return _make_response("ok", model=kwargs["model"])

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=capture):
            asyncio.run(llm_default.invoke("hi"))
            asyncio.run(llm_parser.invoke("hi"))

        self.assertNotIn("max_tokens", seen_kwargs[0])
        self.assertNotIn("extra_body", seen_kwargs[0])
        self.assertEqual(seen_kwargs[0]["temperature"], 0.3)
        self.assertNotIn("max_tokens", seen_kwargs[1])
        self.assertNotIn("extra_body", seen_kwargs[1])
        self.assertEqual(seen_kwargs[1]["temperature"], 0.0)

        # Custom options: max_output_tokens=4000, send_temperature=False
        custom_link = ModelLink(
            "gemini/gemma-4-31b-it",
            "gemini/gemma-4-31b-it",
            120.0,
            2,
            2.2,
            14_400,
            key="gemma-31b-short",
            send_temperature=False,
            max_output_tokens=4000,
        )
        llm_custom = ResilientLlm("default", (custom_link,), pool, temperature=0.3)
        custom_kwargs: list[dict[str, Any]] = []

        async def capture_custom(**kwargs: Any) -> ModelResponse:
            custom_kwargs.append(dict(kwargs))
            return _make_response("ok", model=kwargs["model"])

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=capture_custom
        ):
            asyncio.run(llm_custom.invoke("hi"))

        self.assertEqual(custom_kwargs[0]["max_tokens"], 4000)
        self.assertNotIn("temperature", custom_kwargs[0])
        d_custom = llm_custom.to_dict()
        self.assertEqual(
            d_custom,
            {
                "original_model": "gemini/gemma-4-31b-it",
                "temperature": None,
                "max_tokens": 4000,
                "fallbacks": [],
            },
        )
        # Changing timeout_s or attempts does not change to_dict()
        alt_link = ModelLink(
            "gemini/gemma-4-31b-it",
            "gemini/gemma-4-31b-it",
            60.0,
            1,
            5.0,
            10_000,
            key="gemma-31b-short",
            send_temperature=False,
            max_output_tokens=4000,
        )
        self.assertEqual(
            ResilientLlm("default", (alt_link,), pool, temperature=0.9).to_dict(),
            d_custom,
        )

    def test_paid_link_rejected_in_resilient_llm(self) -> None:
        pool = ModelPool()
        paid_link = ModelLink(
            "openrouter/z-ai/glm-5.3-flash",
            "openrouter:personal",
            120.0,
            3,
            0.5,
            None,
            key="glm-53-flash",
            access="paid",
            funding="personal",
            max_output_tokens=8000,
            max_input_usd_per_m=0.15,
            max_output_usd_per_m=0.60,
        )
        with self.assertRaises(ValueError):
            ResilientLlm("default", (paid_link,), pool, temperature=0.3)

    def test_rounds_retry_only_links_with_retry_in_rounds_flag(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        links = (
            ModelLink(
                "openrouter/google/gemma-4-31b-it:free",
                "openrouter:free",
                120.0,
                1,
                1.0,
                None,
                retry_in_rounds=True,
            ),
            ModelLink(
                "gemini/gemma-4-31b-it",
                "gemini/gemma-4-31b-it",
                120.0,
                1,
                1.0,
                None,
                retry_in_rounds=False,
            ),
        )
        llm = ResilientLlm("default", links, pool, temperature=0.3)
        calls: list[str] = []

        async def fail_then_recover(*, model: str, **kwargs: Any) -> ModelResponse:
            calls.append(model)
            if len(calls) <= 2:
                err = litellm.ServiceUnavailableError(message="503", model=model, llm_provider="x")
                err.status_code = 503
                raise err
            return _make_response("back", model=model)

        async def run_it() -> str:
            with question_scope(1200.0, 150, members_to_stop_rounds=3, clock=clock.now):
                return await llm.invoke("hi")

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=fail_then_recover
        ):
            out = asyncio.run(run_it())

        self.assertEqual(out, "back")
        # Initial walk tried both; round 2 retried only the OpenRouter link with retry_in_rounds=True
        self.assertEqual(
            calls,
            [
                "openrouter/google/gemma-4-31b-it:free",
                "gemini/gemma-4-31b-it",
                "openrouter/google/gemma-4-31b-it:free",
            ],
        )

    def test_wakeup_with_threshold_2_of_3_members(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        links = (
            ModelLink(
                "gemini/gemma-4-31b-it",
                "gemini/gemma-4-31b-it",
                120.0,
                1,
                0.0,
                None,
                retry_in_rounds=True,
            ),
        )
        llm = ResilientLlm("default", links, pool, temperature=0.3)

        async def fail_once(*, model: str, **kwargs: Any) -> ModelResponse:
            err = litellm.ServiceUnavailableError(message="503", model=model, llm_provider="gemini")
            err.status_code = 503
            raise err

        async def run_scenario() -> float:
            with question_scope(1200.0, 150, members_to_stop_rounds=2, clock=clock.now):
                waiter = asyncio.create_task(llm.invoke("hi"))

                async def siblings_finish() -> None:
                    await clock.sleep(10.0)
                    note_member_succeeded()
                    note_member_succeeded()

                sib = asyncio.create_task(siblings_finish())
                with self.assertRaises(AllModelsFailed):
                    await waiter
                await sib
                return clock.now()

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=fail_once):
            finished_at = asyncio.run(run_scenario())

        # Woke immediately instead of sleeping 60s
        self.assertLess(finished_at, 60.0)

    def test_free_link_nonzero_cost_triggers_alarm_and_skips_later(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        links = (
            ModelLink(
                "openrouter/google/gemma-4-31b-it:free",
                "openrouter:free",
                120.0,
                2,
                0.0,
                None,
                key="gemma-31b-or",
                access="free",
            ),
            ModelLink(
                "gemini/gemma-4-26b-a4b-it",
                "gemini/gemma-4-26b-a4b-it",
                120.0,
                2,
                0.0,
                None,
                key="gemma-26b",
                access="free",
            ),
        )
        llm = ResilientLlm("default", links, pool, temperature=0.3)
        calls: list[str] = []

        async def charge_on_first(*, model: str, **kwargs: Any) -> ModelResponse:
            calls.append(model)
            if model == "openrouter/google/gemma-4-31b-it:free":
                return _make_response("charged reply", model=model, cost=0.002, reasoning_tokens=17)
            return _make_response("second reply", model=model)

        with (
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion", side_effect=charge_on_first
            ),
            self.assertLogs("bot_runtime.resilient_llm", level="ERROR") as logs,
        ):
            r1 = asyncio.run(llm.invoke("q1"))
            r2 = asyncio.run(llm.invoke("q2"))

        self.assertEqual(r1, "charged reply")
        self.assertEqual(r2, "second reply")
        self.assertEqual(
            calls,
            ["openrouter/google/gemma-4-31b-it:free", "gemini/gemma-4-26b-a4b-it"],
        )
        self.assertEqual(len(pool.money_alarms), 1)
        self.assertAlmostEqual(pool.money_alarms[0]["usd"], 0.002, places=9)
        self.assertTrue(pool.is_cost_blocked("openrouter/google/gemma-4-31b-it:free"))
        self.assertTrue(any("MONEY_ALARM" in line for line in logs.output))


class TestTurnTaking(_IsolatedLlmTest):
    def _503(self, model: str) -> Exception:
        err = litellm.ServiceUnavailableError(message="503", model=model, llm_provider="gemini")
        err.status_code = 503
        return err

    def _400(self, model: str) -> Exception:
        err = litellm.BadRequestError(message="400", model=model, llm_provider="gemini")
        err.status_code = 400
        return err

    def _429_hint(self, model: str, seconds: int) -> Exception:
        err = litellm.RateLimitError(
            message=f'{{"retryDelay": "{seconds}s"}}', model=model, llm_provider="gemini"
        )
        err.status_code = 429
        return err

    def test_turn_groups_on_shipped_profiles(self) -> None:
        book = load_profiles(Path(__file__).resolve().parents[2] / "bot_profiles.toml")
        self.assertEqual(turn_groups(book.profiles["agent-free"].forecast), [[0, 1]])
        self.assertEqual(turn_groups(book.profiles["agent-nemotron-super"].forecast), [[0], [1]])
        self.assertEqual(turn_groups(book.profiles["free-then-paid"].forecast), [[0, 1], [2], [3]])
        self.assertEqual(turn_groups(book.profiles["gemma-31b-only"].forecast), [[0]])

    def test_all_fail_takes_turns_then_openrouter(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        llm = ResilientLlm("default", _links_3(), pool, temperature=0.3, take_turns=True)
        calls: list[tuple[str, float]] = []

        async def fail_all(*, model: str, **kwargs: Any) -> ModelResponse:
            calls.append((model, round(clock.now(), 2)))
            raise self._503(model)

        async def go() -> None:
            with question_scope(170.0, 150, members_to_stop_rounds=1, clock=clock.now):
                await llm.invoke("hi")

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=fail_all):
            with self.assertRaises(AllModelsFailed):
                asyncio.run(go())

        m31, m26, mor = (link.model for link in _links_3())
        self.assertEqual(
            calls,
            [
                (m31, 0.0),
                (m26, 0.0),
                (m31, 2.5),
                (m26, 2.5),
                (m31, 7.5),
                (m26, 7.5),
                (mor, 7.5),
                (mor, 11.0),
            ],
        )

    def test_31b_fails_26b_answers_with_and_without_turns(self) -> None:
        m31, m26, _ = (link.model for link in _links_3())

        # With take_turns=True
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        llm = ResilientLlm("default", _links_3(), pool, temperature=0.3, take_turns=True)
        calls: list[tuple[str, float]] = []

        async def fail_31b(*, model: str, **kwargs: Any) -> ModelResponse:
            calls.append((model, round(clock.now(), 2)))
            if model == m31:
                raise self._503(model)
            return _make_response("ok", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=fail_31b):
            self.assertEqual(asyncio.run(llm.invoke("hi")), "ok")
        self.assertEqual(calls, [(m31, 0.0), (m26, 0.0)])

        # With take_turns=False
        clock2 = FakeClock()
        pool2 = ModelPool(clock=clock2.now, sleep=clock2.sleep, random=lambda: 0.0)
        llm2 = ResilientLlm("default", _links_3(), pool2, temperature=0.3, take_turns=False)
        calls2: list[tuple[str, float]] = []

        async def fail_31b_2(*, model: str, **kwargs: Any) -> ModelResponse:
            calls2.append((model, round(clock2.now(), 2)))
            if model == m31:
                raise self._503(model)
            return _make_response("ok", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=fail_31b_2):
            self.assertEqual(asyncio.run(llm2.invoke("hi")), "ok")
        self.assertEqual(calls2, [(m31, 0.0), (m31, 2.5), (m31, 7.5), (m26, 7.5)])

    def test_long_prompt_tpm_pacing_in_turns(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        links = _links_3()[:2]
        llm = ResilientLlm("default", links, pool, temperature=0.3, take_turns=True)
        calls: list[tuple[str, float]] = []

        async def fail_all(*, model: str, **kwargs: Any) -> ModelResponse:
            calls.append((model, round(clock.now(), 2)))
            raise self._503(model)

        async def go() -> None:
            with question_scope(175.0, 150, members_to_stop_rounds=1, clock=clock.now):
                await llm.invoke("x" * 29_400)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=fail_all):
            with self.assertRaises(AllModelsFailed):
                asyncio.run(go())

        m31, m26 = (link.model for link in links)
        self.assertEqual(
            calls,
            [
                (m31, 0.0),
                (m26, 0.0),
                (m31, 60.0),
                (m26, 60.0),
                (m31, 120.0),
                (m26, 120.0),
            ],
        )

    def test_31b_400_leaves_group_while_26b_finishes_then_openrouter(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        llm = ResilientLlm("default", _links_3(), pool, temperature=0.3, take_turns=True)
        m31, m26, mor = (link.model for link in _links_3())
        calls: list[tuple[str, float]] = []

        async def responder(*, model: str, **kwargs: Any) -> ModelResponse:
            calls.append((model, round(clock.now(), 2)))
            if model == m31:
                raise self._400(model)
            if model == m26:
                raise self._503(model)
            return _make_response("or answer", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=responder):
            self.assertEqual(asyncio.run(llm.invoke("hi")), "or answer")

        self.assertEqual(
            calls,
            [(m31, 0.0), (m26, 0.0), (m26, 2.5), (m26, 7.5), (mor, 7.5)],
        )

    def test_31b_hangs_stopped_by_link_budget_and_26b_answers(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        llm = ResilientLlm("default", _links_3(), pool, temperature=0.3, take_turns=True)
        m31, m26, _ = (link.model for link in _links_3())
        calls: list[tuple[str, float]] = []
        seen_26b = {"n": 0}

        async def responder(*, model: str, **kwargs: Any) -> ModelResponse:
            calls.append((model, round(clock.now(), 2)))
            if model == m31:
                await clock.sleep(10_000.0)
                return _make_response("never", model=model)
            seen_26b["n"] += 1
            if seen_26b["n"] == 1:
                raise self._503(model)
            return _make_response("26b ok", model=model)

        async def go() -> str:
            with question_scope(1200.0, 150, members_to_stop_rounds=1, clock=clock.now):
                return await llm.invoke("hi")

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=responder):
            self.assertEqual(asyncio.run(go()), "26b ok")

        self.assertEqual(
            calls,
            [(m31, 0.0), (m26, 120.0), (m31, 122.5), (m26, 200.0)],
        )

    def test_non_grouping_chains_keep_serial_order(self) -> None:
        m31, m26, mor = _links_3()

        # Case 1: 31b then OpenRouter (only one free retry_in_rounds link)
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        llm = ResilientLlm("default", (m31, mor), pool, temperature=0.3, take_turns=True)
        calls: list[tuple[str, float]] = []

        async def fail_31b(*, model: str, **kwargs: Any) -> ModelResponse:
            calls.append((model, round(clock.now(), 2)))
            if model == m31.model:
                raise self._503(model)
            return _make_response("ok", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=fail_31b):
            self.assertEqual(asyncio.run(llm.invoke("hi")), "ok")
        self.assertEqual(
            calls,
            [(m31.model, 0.0), (m31.model, 2.5), (m31.model, 7.5), (mor.model, 7.5)],
        )

        # Case 2: 26b shares limit_group of 31b -> no turns
        clock2 = FakeClock()
        pool2 = ModelPool(clock=clock2.now, sleep=clock2.sleep, random=lambda: 0.0)
        same_group_26 = replace(m26, limit_group=m31.limit_group)
        llm2 = ResilientLlm(
            "default", (m31, same_group_26, mor), pool2, temperature=0.3, take_turns=True
        )
        calls2: list[tuple[str, float]] = []

        async def fail_google(*, model: str, **kwargs: Any) -> ModelResponse:
            calls2.append((model, round(clock2.now(), 2)))
            if model != mor.model:
                raise self._503(model)
            return _make_response("ok", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=fail_google):
            self.assertEqual(asyncio.run(llm2.invoke("hi")), "ok")
        self.assertEqual(
            calls2,
            [
                (m31.model, 0.0),
                (m31.model, 2.5),
                (m31.model, 7.5),
                (m26.model, 9.7),
                (m26.model, 12.2),
                (m26.model, 17.2),
                (mor.model, 17.2),
            ],
        )

        # Case 3: 26b has access="free_tier" -> no turns
        clock3 = FakeClock()
        pool3 = ModelPool(clock=clock3.now, sleep=clock3.sleep, random=lambda: 0.0)
        tier_26 = replace(m26, access="free_tier")
        llm3 = ResilientLlm("default", (m31, tier_26, mor), pool3, temperature=0.3, take_turns=True)
        calls3: list[tuple[str, float]] = []

        async def fail_31b_3(*, model: str, **kwargs: Any) -> ModelResponse:
            calls3.append((model, round(clock3.now(), 2)))
            if model == m31.model:
                raise self._503(model)
            return _make_response("ok", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=fail_31b_3):
            self.assertEqual(asyncio.run(llm3.invoke("hi")), "ok")
        self.assertEqual(
            calls3,
            [(m31.model, 0.0), (m31.model, 2.5), (m31.model, 7.5), (m26.model, 7.5)],
        )

    def test_failed_turn_breaker_counts_failures_timeouts_resets_and_early_exits(self) -> None:
        m31_link, m26_link, _ = _links_3()
        m31 = m31_link.model

        # 31b always fails, 26b answers, 30 calls -> 31b called 9 times then never
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        llm = ResilientLlm("default", _links_3(), pool, temperature=0.3, take_turns=True)
        seen: list[str] = []

        async def always_503(*, model: str, **kwargs: Any) -> ModelResponse:
            seen.append(model)
            if model == m31:
                raise self._503(model)
            return _make_response("ok", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=always_503):
            for _ in range(30):
                self.assertEqual(asyncio.run(llm.invoke("hi")), "ok")
        self.assertEqual(seen.count(m31), 9)

        # 31b always hangs, 26b answers, 6 calls -> 31b called 3 times then never
        clock2 = FakeClock()
        pool2 = ModelPool(clock=clock2.now, sleep=clock2.sleep, random=lambda: 0.0)
        llm2 = ResilientLlm("default", _links_3(), pool2, temperature=0.3, take_turns=True)
        seen2: list[str] = []

        async def always_hang(*, model: str, **kwargs: Any) -> ModelResponse:
            seen2.append(model)
            if model == m31:
                await clock2.sleep(10_000.0)
                return _make_response("never", model=model)
            return _make_response("ok", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=always_hang):
            for _ in range(6):
                self.assertEqual(asyncio.run(llm2.invoke("hi")), "ok")
        self.assertEqual(seen2.count(m31), 3)

        # 31b fails 8 times, answers once, then fails -> not skipped after 8 more, skipped after 9th
        clock3 = FakeClock()
        pool3 = ModelPool(clock=clock3.now, sleep=clock3.sleep, random=lambda: 0.0)
        llm3 = ResilientLlm("default", _links_3(), pool3, temperature=0.3, take_turns=True)
        state = {"succeed_31b": False}

        async def toggle_31b(*, model: str, **kwargs: Any) -> ModelResponse:
            if model == m31 and not state["succeed_31b"]:
                raise self._503(model)
            return _make_response("ok", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=toggle_31b):
            for _ in range(8):
                asyncio.run(llm3.invoke("hi"))
            self.assertFalse(pool3.is_skipped(m31_link))
            state["succeed_31b"] = True
            asyncio.run(llm3.invoke("hi"))
            state["succeed_31b"] = False
            for _ in range(8):
                asyncio.run(llm3.invoke("hi"))
            self.assertFalse(pool3.is_skipped(m31_link))
            asyncio.run(llm3.invoke("hi"))
            self.assertTrue(pool3.is_skipped(m31_link))

        # 31b answers 429 asking for 90s, 26b answers -> 3 calls to 31b, then never
        clock4 = FakeClock()
        pool4 = ModelPool(clock=clock4.now, sleep=clock4.sleep, random=lambda: 0.0)
        llm4 = ResilientLlm("default", _links_3(), pool4, temperature=0.3, take_turns=True)
        seen4: list[str] = []

        async def hint_90(*, model: str, **kwargs: Any) -> ModelResponse:
            seen4.append(model)
            if model == m31:
                raise self._429_hint(model, 90)
            return _make_response("ok", model=model)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=hint_90):
            for _ in range(10):
                self.assertEqual(asyncio.run(llm4.invoke("hi")), "ok")
        self.assertEqual(seen4.count(m31), 3)
        self.assertFalse(pool4.is_skipped(m26_link))

    def test_pacing_deadline_in_group_only_drops_that_link_until_all_exhausted(self) -> None:
        clock = FakeClock()
        pool = ModelPool(clock=clock.now, sleep=clock.sleep, random=lambda: 0.0)
        links = _links_3()[:2]
        llm = ResilientLlm("default", links, pool, temperature=0.3, take_turns=True)
        calls: list[tuple[str, float]] = []

        async def answer_fast(*, model: str, **kwargs: Any) -> ModelResponse:
            calls.append((model, round(clock.now(), 2)))
            return _make_response("ok", model=model)

        prompt = "x" * 29_400

        async def go() -> tuple[str, str]:
            with question_scope(40.0, 150, members_to_stop_rounds=1, clock=clock.now):
                r1 = await llm.invoke(prompt)
                r2 = await llm.invoke(prompt)
                with self.assertRaises(DeadlineExceeded):
                    await llm.invoke(prompt)
                return r1, r2

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=answer_fast):
            r1, r2 = asyncio.run(go())

        m31, m26 = (link.model for link in links)
        self.assertEqual((r1, r2), ("ok", "ok"))
        self.assertEqual(calls, [(m31, 0.0), (m26, 0.0)])

    def test_member_scope_retry_helpers_and_held_early(self) -> None:
        # Outside a member scope: another_try_follows is False, hold_early is a no-op, held_early is None
        self.assertFalse(another_try_follows())
        hold_early("outside")
        self.assertIsNone(held_early())
        note_last_try()
        self.assertFalse(another_try_follows())

        # Inside a member scope: True before last try, False after note_last_try, holds value
        with member_scope():
            self.assertTrue(another_try_follows())
            self.assertIsNone(held_early())
            hold_early("early-run-1")
            self.assertEqual(held_early(), "early-run-1")
            note_last_try()
            self.assertFalse(another_try_follows())
            self.assertEqual(held_early(), "early-run-1")

        # After a ChainFailed in scope: another_try_follows is False
        with member_scope():
            self.assertTrue(another_try_follows())
            _record_terminal(AllModelsFailed("all down"))
            self.assertFalse(another_try_follows())


if __name__ == "__main__":
    unittest.main()
