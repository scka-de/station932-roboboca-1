"""Tests for paid models inside `ResilientLlm` and the agent bot; nothing here leaves the computer."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import litellm

from agent.loop import AgentFailed
from bot_runtime import resilient_llm
from bot_runtime.agent_bot import build_agent_bot
from bot_runtime.bot import build_bot
from bot_runtime.profiles import load_profiles, run_metadata
from bot_runtime.resilient_llm import (
    AllModelsFailed,
    ModelPool,
    ResilientLlm,
    question_scope,
    question_spent_usd,
)
from bot_runtime.settings import ModelLink
from bot_runtime.spending import KeyStatus, SpendingCaps, SpendingGate
from forecast_log import ForecastLogStore
from forecast_log.records import LlmCall
from tests.bot_runtime.test_agent_bot import _make_binary, _make_fake_toolbox_factory
from tests.bot_runtime.test_profiles import write_paid_profiles
from tests.bot_runtime.test_resilient_llm import FakeClock, _IsolatedLlmTest, _make_response

PAID_KEY = "fake-personal-key-12345678"
MODEL = "openrouter/z-ai/glm-5.3"
LINK = ModelLink(
    model=MODEL,
    limit_group="openrouter:personal:glm-53",
    timeout_s=180.0,
    attempts=1,
    min_interval_s=0.0,
    tokens_per_minute=None,
    key="glm-53",
    access="paid",
    funding="personal",
    max_output_tokens=16000,
    max_input_usd_per_m=1.00,
    max_output_usd_per_m=3.00,
    reasoning_effort="high",
)
CAPS = SpendingCaps(per_question=0.50, per_run=1.50, per_day=4.00, key_limit=10.00)
STATUS = KeyStatus(limit_usd=10.0, remaining_usd=9.0, used_today_usd=0.5)
_ACOMPLETION = "forecasting_tools.ai_models.general_llm.acompletion"


def _gate(caps: SpendingCaps = CAPS) -> SpendingGate:
    return SpendingGate(PAID_KEY, STATUS, caps)


def _api_error(status: int) -> Exception:
    return litellm.APIError(
        status_code=status, message=f"HTTP {status}", llm_provider="openrouter", model=MODEL
    )


class TestPaidCalls(_IsolatedLlmTest):
    """Money of single calls: what is sent, what is charged, and what is refused."""

    def setUp(self) -> None:
        super().setUp()
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.calls: list[LlmCall] = []
        for name, fake in (
            ("record_event", lambda event, data: self.events.append((event, dict(data)))),
            ("record_llm_call", lambda call, reply_text=None: self.calls.append(call)),
        ):
            patcher = patch.object(resilient_llm, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.clock = FakeClock()

    def _llm(self, gate: SpendingGate, link: ModelLink = LINK) -> ResilientLlm:
        pool = ModelPool(
            clock=self.clock.now, sleep=self.clock.sleep, random=lambda: 0.0, gate=gate
        )
        return ResilientLlm("default", (link,), pool, temperature=0.3)

    def _run(self, llm: ResilientLlm, replies: list[Any], *, invokes: int = 1) -> list[Any]:
        """Call `llm` in one question; returns its answers or errors, then what the question cost."""
        left = list(replies)
        self.sent = 0

        async def fake(**_kwargs: Any) -> Any:
            self.sent += 1
            item = left.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        async def question() -> list[Any]:
            out: list[Any] = []
            with question_scope(3000.0, 150, members_to_stop_rounds=1, clock=self.clock.now):
                for _ in range(invokes):
                    try:
                        out.append(await llm.invoke("hello"))
                    except AllModelsFailed as exc:
                        out.append(exc)
                out.append(question_spent_usd())
            return out

        with patch(_ACOMPLETION, side_effect=fake):
            return asyncio.run(question())

    def test_request_carries_own_key_prices_privacy_and_effort(self) -> None:
        seen: list[dict[str, Any]] = []

        async def fake(**kwargs: Any) -> Any:
            seen.append(kwargs)
            return _make_response("ok", model=MODEL, cost=0.01)

        llm = self._llm(_gate())
        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "fake-other-key-12345678"}),
            patch(_ACOMPLETION, side_effect=fake),
        ):
            self.assertEqual(asyncio.run(llm.invoke("hello")), "ok")
        self.assertEqual(seen[0]["api_key"], PAID_KEY)
        self.assertEqual(seen[0]["max_tokens"], 16000)
        self.assertEqual(
            seen[0]["extra_body"],
            {
                "provider": {
                    "max_price": {"prompt": 1.00, "completion": 3.00},
                    "data_collection": "deny",
                },
                "reasoning": {"effort": "high"},
            },
        )
        self.assertNotIn(PAID_KEY, repr(llm.to_dict()))
        self.assertEqual(llm.to_dict()["reasoning_effort"], "high")

    def test_paid_link_without_gate_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "needs a spending gate"):
            ResilientLlm("default", (LINK,), ModelPool(), temperature=0.3)
        keyless = _gate()
        keyless.api_key = ""
        with self.assertRaisesRegex(ValueError, "needs a spending gate"):
            ResilientLlm("default", (LINK,), ModelPool(gate=keyless), temperature=0.3)

    def test_failed_calls_charge_the_reservation_or_nothing(self) -> None:
        common = {"llm_provider": "openrouter", "model": MODEL}
        full: list[Exception] = [
            litellm.Timeout(message="slow", **common),
            litellm.APIConnectionError(message="lost", **common),
            _api_error(504),
            _api_error(524),
        ]
        nothing: list[Exception] = [
            litellm.RateLimitError(message="429", **common),
            litellm.ServiceUnavailableError(message="503", **common),
            litellm.NotFoundError(message="404", **common),
            _api_error(500),
            _api_error(502),
            _api_error(529),
            _api_error(402),
        ]
        for error, charged in [(e, True) for e in full] + [(e, False) for e in nothing]:
            with self.subTest(error=f"{type(error).__name__} {error}"):
                self.calls.clear()
                gate = _gate()
                need = gate.need_usd(LINK, "hello")
                out = self._run(self._llm(gate), [error])
                self.assertIsInstance(out[0], AllModelsFailed)
                self.assertEqual(self.sent, 1)
                expected = (need, "reserved") if charged else (0.0, "not_charged")
                self.assertEqual((self.calls[0].cost_usd, self.calls[0].cost_source), expected)
                self.assertAlmostEqual(out[-1], expected[0], places=12)
                self.assertAlmostEqual(gate.spent_usd, expected[0], places=12)

    def test_reply_without_cost_or_text_charges_the_reservation(self) -> None:
        for reply in (_make_response("ok", model=MODEL), _make_response("", model=MODEL)):
            gate = _gate()
            self._run(self._llm(gate), [reply])
            self.assertAlmostEqual(gate.reserved_usd, gate.need_usd(LINK, "hello"), places=12)
            self.assertEqual(gate.reported_usd, 0.0)

    def test_402_closes_the_gate_for_the_run(self) -> None:
        gate = _gate()
        self._run(self._llm(gate), [_api_error(402)], invokes=2)
        self.assertEqual(self.sent, 1)
        self.assertEqual(gate.startable_questions(), 0)
        stops = [data for event, data in self.events if event == "spending_stopped"]
        self.assertEqual(len(stops), 1)
        self.assertEqual((stops[0]["cap"], stops[0]["left_usd"]), ("key", 0.0))
        self.assertIn("402", stops[0]["text"])

    def test_cancelled_call_is_charged_logged_and_raised(self) -> None:
        gate = _gate()
        pool = ModelPool(gate=gate)
        llm = ResilientLlm("default", (LINK,), pool, temperature=0.3)
        spent: list[float] = []

        async def hang(**_kwargs: Any) -> Any:
            await asyncio.sleep(30)

        async def question() -> None:
            with question_scope(3000.0, 150, members_to_stop_rounds=1):
                try:
                    await asyncio.wait_for(llm.invoke("hello"), timeout=0.2)
                finally:
                    spent.append(question_spent_usd())

        with patch(_ACOMPLETION, side_effect=hang), self.assertRaises(TimeoutError):
            asyncio.run(question())
        need = gate.need_usd(LINK, "hello")
        self.assertEqual(len(self.calls), 1)
        call = self.calls[0]
        self.assertEqual(
            (call.outcome, call.cost_source, call.cost_usd), ("cancelled", "reserved", need)
        )
        self.assertAlmostEqual(spent[0], need, places=12)

    def test_question_cap_refuses_the_call_and_is_reported_once(self) -> None:
        gate = _gate(SpendingCaps(0.06, 1.50, 4.00, 10.00))
        ok = _make_response("ok", model=MODEL, cost=0.03)
        out = self._run(self._llm(gate), [ok], invokes=3)
        self.assertEqual(out[0], "ok")
        self.assertIsInstance(out[1], AllModelsFailed)
        self.assertIsInstance(out[2], AllModelsFailed)
        self.assertEqual(self.sent, 1)
        self.assertEqual(self.clock.now(), 0.0)
        self.assertEqual(
            [c.outcome for c in self.calls], ["ok", "skipped_budget", "skipped_budget"]
        )
        self.assertIn("left $0.030000", self.calls[1].error or "")
        stops = [data for event, data in self.events if event == "spending_stopped"]
        self.assertEqual(len(stops), 1)
        self.assertEqual((stops[0]["stage"], stops[0]["cap"]), ("call", "question"))

    def test_last_chance_after_the_breaker_also_asks_the_gate(self) -> None:
        gate = _gate(SpendingCaps(0.01, 1.50, 4.00, 10.00))
        llm = self._llm(gate)
        with patch.object(llm.pool, "is_skipped", return_value=True):
            out = self._run(llm, [])
        self.assertIsInstance(out[0], AllModelsFailed)
        self.assertEqual(self.sent, 0)
        self.assertEqual([c.outcome for c in self.calls], ["skipped_breaker", "skipped_budget"])

    def test_refusal_after_a_server_failure_waits_for_no_round(self) -> None:
        link = replace(LINK, attempts=2, retry_in_rounds=True)
        gate = _gate(SpendingCaps(0.06, 1.50, 4.00, 10.00))
        out = self._run(self._llm(gate, link), [_api_error(504)])
        self.assertIsInstance(out[0], AllModelsFailed)
        self.assertEqual(self.sent, 1)
        self.assertEqual([c.outcome for c in self.calls][-1], "skipped_budget")
        self.assertLess(self.clock.now(), min(resilient_llm.ROUND_WAITS_S))

    def test_costs_add_up_per_question_and_start_again_at_zero(self) -> None:
        gate = _gate()
        llm = self._llm(gate)
        replies = [_make_response("ok", model=MODEL, cost=0.03) for _ in range(2)]
        self.assertAlmostEqual(self._run(llm, replies, invokes=2)[-1], 0.06, places=12)
        self.assertEqual(self._run(llm, [], invokes=0)[-1], 0.0)
        self.assertEqual(question_spent_usd(), 0.0)
        self.assertAlmostEqual(gate.reported_usd, 0.06, places=12)

    def test_cost_far_above_the_reservation_raises_the_alarm(self) -> None:
        need = _gate().need_usd(LINK, "hello")
        for extra, alarm in ((0.0099, False), (0.0101, True)):
            with self.subTest(extra=extra):
                self.events.clear()
                llm = self._llm(_gate())
                out = self._run(llm, [_make_response("ok", model=MODEL, cost=need + extra)])
                self.assertEqual(out[0], "ok")
                alarms = [data for event, data in self.events if event == "money_alarm"]
                self.assertEqual(len(alarms), int(alarm))
                self.assertEqual(llm.pool.is_cost_blocked(MODEL), alarm)
                if alarm:
                    self.assertIn("cost above the reservation", alarms[0]["reason"])

    def test_refused_model_is_reported_once_per_run(self) -> None:
        errors = [
            litellm.NotFoundError(message="404", llm_provider="openrouter", model=MODEL)
            for _ in range(2)
        ]
        self._run(self._llm(_gate()), errors, invokes=2)
        self.assertEqual(self.sent, 2)
        self.assertEqual(
            [item for item in self.events if item[0] == "paid_model_refused"],
            [("paid_model_refused", {"model": MODEL, "http_status": 404})],
        )


class TestAgentBotMoney(_IsolatedLlmTest):
    """How the agent bot tells the loop that the money of a question runs out."""

    def setUp(self) -> None:
        super().setUp()
        os.environ["METACULUS_TOKEN"] = "fake-token-12345678"  # undone by the parent's tearDown
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.tmp_path = Path(tmpdir.name)
        self.book = load_profiles(write_paid_profiles(self.tmp_path / "paid.toml", fast=True))

    def _answers(self, profile_name: str, gate: SpendingGate | None) -> list[bool]:
        """Run one question and return `money_short` with nothing spent and with 0.36 USD spent."""
        profile = self.book.profiles[profile_name]
        answers: list[bool] = []

        async def fake_agent(*_args: Any, money_short: Any, **_kwargs: Any) -> Any:
            messages = [{"role": "user", "content": "abc"}]
            answers.append(money_short(messages))
            scope = resilient_llm._current_question_scope.get()
            assert scope is not None
            scope.spent_usd = 0.36
            answers.append(money_short(messages))
            raise AgentFailed("stop here")

        bot = build_agent_bot(
            profile=profile,
            run_metadata=run_metadata(self.book, profile),
            publish=False,
            reforecast=False,
            max_questions=None,
            store=ForecastLogStore(self.tmp_path / f"log-{profile_name}"),
            run_label="test",
            make_toolbox=_make_fake_toolbox_factory(profile),
            gate=gate,
        )
        with patch("bot_runtime.agent_bot.run_agent", fake_agent):
            asyncio.run(bot.forecast_questions([_make_binary()], return_exceptions=True))
        return answers[:2]

    def test_money_short_needs_a_gate_and_looks_at_the_question(self) -> None:
        self.assertEqual(self._answers("agent-free-careful", None), [False, False])
        self.assertEqual(self._answers("agent-glm-53-careful", _gate()), [False, True])

    def test_template_profile_refuses_a_gate(self) -> None:
        profile = self.book.profiles["baseline-noresearch"]
        with self.assertRaisesRegex(ValueError, "need an agent profile"):
            build_bot(
                profile=profile,
                run_metadata=run_metadata(self.book, profile),
                publish=False,
                reforecast=False,
                max_questions=None,
                store=ForecastLogStore(self.tmp_path / "log-template"),
                run_label="test",
                gate=_gate(),
            )


if __name__ == "__main__":
    unittest.main()
