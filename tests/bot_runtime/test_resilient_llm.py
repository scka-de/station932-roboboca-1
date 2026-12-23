from __future__ import annotations

import asyncio
import heapq
import os
import socket
import unittest
from typing import Any
from unittest.mock import patch

import litellm
from forecasting_tools.data_models.binary_report import BinaryPrediction
from forecasting_tools.helpers.structure_output import structure_output
from litellm.files.main import ModelResponse
from litellm.types.utils import Choices, Message, Usage

from bot_runtime.failures import FailureKind
from bot_runtime.resilient_llm import (
    AllModelsFailed,
    CallBudgetExceeded,
    DeadlineExceeded,
    ModelPool,
    ResilientLlm,
    member_scope,
    note_member_succeeded,
    question_scope,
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


if __name__ == "__main__":
    unittest.main()
