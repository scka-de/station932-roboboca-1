from __future__ import annotations

import math
import random
import unittest
from typing import Any

import requests

from bot_runtime.settings import ModelLink
from bot_runtime.spending import (
    KeyStatus,
    Refusal,
    SpendingCaps,
    SpendingError,
    SpendingGate,
    check_key,
    prompt_token_bound,
    read_key_status,
)

FAKE_KEY = "sk-or-v1-fake-personal-key-0123456789"
FAKE_LABEL = "sk-or-v1-abc...xyz"

LINK = ModelLink(
    model="openrouter/z-ai/glm-5.3",
    limit_group="openrouter:personal:glm-53",
    timeout_s=180.0,
    attempts=2,
    min_interval_s=0.5,
    tokens_per_minute=None,
    key="glm-53",
    access="paid",
    funding="personal",
    max_output_tokens=16000,
    max_input_usd_per_m=1.00,
    max_output_usd_per_m=3.00,
)
CAPS = SpendingCaps(per_question=0.50, per_run=1.50, per_day=4.00, key_limit=10.00)
STATUS = KeyStatus(limit_usd=10.0, remaining_usd=9.0, used_today_usd=0.5)
NEED_ABC = 0.048205


def _gate(status: KeyStatus = STATUS, caps: SpendingCaps = CAPS) -> SpendingGate:
    return SpendingGate(FAKE_KEY, status, caps)


class _Reply:
    def __init__(self, status_code: int, body: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self._body = body
        self.text = text

    def json(self) -> Any:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def _key_body(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "label": FAKE_LABEL,
        "limit": 10,
        "limit_reset": None,
        "limit_remaining": 9.0,
        "usage": 1.0,
        "usage_daily": 0.5,
    }
    for key, value in overrides.items():
        if value is _MISSING:
            data.pop(key, None)
        else:
            data[key] = value
    return {"data": data}


_MISSING = object()


class _FakeGet:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url: str, **kwargs: Any) -> Any:
        self.calls.append({"url": url, **kwargs})
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class TestBoundAndReserve(unittest.TestCase):
    def test_g1_prompt_token_bound(self) -> None:
        self.assertEqual(prompt_token_bound("abc"), 205)
        self.assertEqual(prompt_token_bound("é"), 204)
        self.assertIsInstance(prompt_token_bound("\ud800"), int)

    def test_g2_reserve(self) -> None:
        gate = _gate()
        self.assertAlmostEqual(gate.need_usd(LINK, "abc"), NEED_ABC, places=12)
        got = gate.reserve(LINK, "abc", question_usd=0.0)
        self.assertIsInstance(got, float)
        self.assertAlmostEqual(got, NEED_ABC, places=12)

    def test_g3_question_cap(self) -> None:
        got = _gate().reserve(LINK, "abc", question_usd=0.47)
        self.assertIsInstance(got, Refusal)
        assert isinstance(got, Refusal)
        self.assertEqual(got.cap, "question")
        self.assertAlmostEqual(got.needed_usd, NEED_ABC, places=12)
        self.assertAlmostEqual(got.left_usd, 0.03, places=12)

    def test_g4_run_cap(self) -> None:
        caps = SpendingCaps(per_question=0.06, per_run=0.06, per_day=4.0, key_limit=10.0)
        gate = _gate(caps=caps)
        res = gate.reserve(LINK, "abc", question_usd=0.0)
        assert isinstance(res, float)
        gate.settle(res, reported_usd=0.03, not_charged=False)
        got = gate.reserve(LINK, "abc", question_usd=0.0)
        assert isinstance(got, Refusal)
        self.assertEqual(got.cap, "run")
        self.assertAlmostEqual(got.left_usd, 0.03, places=12)

    def test_g5_day_cap(self) -> None:
        gate = _gate(KeyStatus(limit_usd=10.0, remaining_usd=9.0, used_today_usd=3.98))
        got = gate.reserve(LINK, "abc", question_usd=0.0)
        assert isinstance(got, Refusal)
        self.assertEqual(got.cap, "day")
        self.assertAlmostEqual(got.left_usd, 0.02, places=12)

    def test_g6_key_cap(self) -> None:
        gate = _gate(KeyStatus(limit_usd=10.0, remaining_usd=0.04, used_today_usd=0.5))
        got = gate.reserve(LINK, "abc", question_usd=0.0)
        assert isinstance(got, Refusal)
        self.assertEqual(got.cap, "key")
        self.assertAlmostEqual(got.left_usd, 0.04, places=12)

    def test_g7_equality_fits(self) -> None:
        got = _gate().reserve(LINK, "abc", question_usd=0.451795)
        self.assertIsInstance(got, float)
        self.assertAlmostEqual(got, NEED_ABC, places=12)

    def test_g8_order(self) -> None:
        gate = _gate(KeyStatus(limit_usd=10.0, remaining_usd=9.0, used_today_usd=3.98))
        got = gate.reserve(LINK, "abc", question_usd=0.47)
        assert isinstance(got, Refusal)
        self.assertEqual(got.cap, "question")

    def test_g9_after_key_refused(self) -> None:
        gate = _gate()
        gate.key_refused()
        got = gate.reserve(LINK, "abc", question_usd=0.0)
        assert isinstance(got, Refusal)
        self.assertEqual(got.cap, "key")
        self.assertEqual(got.left_usd, 0.0)
        self.assertEqual(gate.startable_questions(), 0)

    def test_g10_settle(self) -> None:
        gate = _gate()
        self.assertEqual(
            gate.settle(NEED_ABC, reported_usd=0.0123, not_charged=False), (0.0123, "reported")
        )
        self.assertEqual(
            gate.settle(NEED_ABC, reported_usd=None, not_charged=True), (0.0, "not_charged")
        )
        self.assertEqual(
            gate.settle(NEED_ABC, reported_usd=None, not_charged=False), (NEED_ABC, "reserved")
        )
        self.assertAlmostEqual(gate.reported_usd, 0.0123, places=12)
        self.assertAlmostEqual(gate.reserved_usd, NEED_ABC, places=12)

    def test_g11_describe(self) -> None:
        gate = _gate()
        gate.settle(NEED_ABC, reported_usd=0.0312, not_charged=False)
        self.assertEqual(
            gate.describe(),
            "SPENDING: run $0.0312 of $1.50, today $0.5312 of $4.00, key $8.9688 left of $10.00",
        )

    def test_g12_describe_with_reserved(self) -> None:
        gate = _gate()
        gate.settle(NEED_ABC, reported_usd=0.0312, not_charged=False)
        gate.settle(NEED_ABC, reported_usd=None, not_charged=False)
        self.assertEqual(
            gate.describe(),
            "SPENDING: run $0.0794 of $1.50, today $0.5794 of $4.00, key $8.9206 left of $10.00"
            "; $0.0482 of it is reserved, not reported",
        )

    def test_g13_startable(self) -> None:
        cases = [
            (STATUS, 3),
            (KeyStatus(10.0, 9.0, 3.2), 1),
            (KeyStatus(10.0, 9.0, 3.6), 0),
            (KeyStatus(10.0, 0.9, 0.5), 1),
            (KeyStatus(10.0, 1.0, 0.5), 2),
        ]
        for status, expected in cases:
            with self.subTest(status=status):
                self.assertEqual(_gate(status).startable_questions(), expected)

    def test_g14_random_order_never_passes_a_cap(self) -> None:
        for seed in range(1000):
            rng = random.Random(seed)
            per_q = rng.uniform(0.05, 0.6)
            per_run = per_q * rng.uniform(1.0, 4.0)
            per_day = per_run * rng.uniform(1.0, 3.0)
            limit = per_day * rng.uniform(1.0, 3.0)
            status = KeyStatus(
                limit_usd=limit,
                remaining_usd=rng.uniform(0.0, limit),
                used_today_usd=rng.uniform(0.0, per_day),
            )
            gate = SpendingGate(FAKE_KEY, status, SpendingCaps(per_q, per_run, per_day, limit))
            question_usd = 0.0
            run_usd = 0.0
            for _ in range(rng.randint(1, 40)):
                if rng.random() < 0.15:
                    question_usd = 0.0
                prompt = "x" * rng.randint(0, 20000)
                res = gate.reserve(LINK, prompt, question_usd=question_usd)
                if isinstance(res, Refusal):
                    self.assertGreaterEqual(res.left_usd, 0.0)
                    continue
                choice = rng.random()
                if choice < 0.5:
                    usd, _ = gate.settle(res, reported_usd=rng.uniform(0.0, res), not_charged=False)
                elif choice < 0.75:
                    usd, _ = gate.settle(res, reported_usd=None, not_charged=True)
                else:
                    usd, _ = gate.settle(res, reported_usd=None, not_charged=False)
                question_usd += usd
                run_usd += usd
                with self.subTest(seed=seed):
                    self.assertLessEqual(question_usd, per_q + 1e-9)
                    self.assertLessEqual(run_usd, per_run + 1e-9)
                    self.assertLessEqual(run_usd + status.used_today_usd, per_day + 1e-9)
                    self.assertLessEqual(run_usd, status.remaining_usd + 1e-9)
            self.assertTrue(math.isclose(gate.reported_usd + gate.reserved_usd, run_usd))

    def test_g15_money_short(self) -> None:
        gate = _gate()
        self.assertFalse(gate.money_short(LINK, "abc", question_usd=0.35))
        self.assertTrue(gate.money_short(LINK, "abc", question_usd=0.36))

    def test_gate_refuses_empty_key_and_zero_caps(self) -> None:
        with self.assertRaises(ValueError):
            SpendingGate("", STATUS, CAPS)
        with self.assertRaises(ValueError):
            SpendingGate("  ", STATUS, CAPS)
        with self.assertRaises(ValueError):
            SpendingGate(FAKE_KEY, STATUS, SpendingCaps(0.0, 1.5, 4.0, 10.0))


class TestKeyStatus(unittest.TestCase):
    def test_good_reply(self) -> None:
        fake = _FakeGet([_Reply(200, _key_body())])
        status = read_key_status(FAKE_KEY, get=fake, sleep=lambda _s: None)
        self.assertEqual(status, KeyStatus(limit_usd=10.0, remaining_usd=9.0, used_today_usd=0.5))
        self.assertEqual(fake.calls[0]["headers"], {"Authorization": f"Bearer {FAKE_KEY}"})
        self.assertEqual(fake.calls[0]["timeout"], 10.0)

    def test_k1_bad_replies(self) -> None:
        cases: list[tuple[str, list[Any], str]] = [
            ("limit null", [_Reply(200, _key_body(limit=None))], "no credit limit"),
            ("reset daily", [_Reply(200, _key_body(limit_reset="daily"))], "resets"),
            ("reset missing", [_Reply(200, _key_body(limit_reset=_MISSING))], "resets"),
            ("daily string", [_Reply(200, _key_body(usage_daily="1"))], "usage_daily"),
            ("daily bool", [_Reply(200, _key_body(usage_daily=True))], "usage_daily"),
            ("daily nan", [_Reply(200, _key_body(usage_daily=float("nan")))], "usage_daily"),
            (
                "remaining missing",
                [_Reply(200, _key_body(limit_remaining=_MISSING))],
                "limit_remaining",
            ),
            ("401", [_Reply(401, {"error": "no"})], "HTTP 401"),
            ("403", [_Reply(403, {"error": "no"})], "HTTP 403"),
            (
                "three connection errors",
                [requests.ConnectionError("x")] * 3,
                "ConnectionError",
            ),
        ]
        for name, replies, text in cases:
            with self.subTest(name=name):
                fake = _FakeGet(replies)
                waits: list[float] = []
                with self.assertRaises(SpendingError) as ctx:
                    read_key_status(FAKE_KEY, get=fake, sleep=waits.append)
                self.assertIn(text, str(ctx.exception))
                if name in ("401", "403") or not name.startswith("three"):
                    self.assertEqual(len(fake.calls), 1)
                else:
                    self.assertEqual(len(fake.calls), 3)
                    self.assertEqual(waits, [5.0, 15.0])

    def test_k1_two_errors_then_ok(self) -> None:
        fake = _FakeGet([requests.Timeout("slow"), _Reply(500, {}), _Reply(200, _key_body())])
        waits: list[float] = []
        status = read_key_status(FAKE_KEY, get=fake, sleep=waits.append)
        self.assertEqual(status.remaining_usd, 9.0)
        self.assertEqual(len(fake.calls), 3)
        self.assertEqual(waits, [5.0, 15.0])

    def test_k2_secrecy(self) -> None:
        body_text = f'{{"label": "{FAKE_LABEL}", "key": "{FAKE_KEY}"}}'
        fake = _FakeGet([_Reply(500, {"label": FAKE_LABEL}, text=body_text)] * 3)
        with self.assertRaises(SpendingError) as ctx:
            read_key_status(FAKE_KEY, get=fake, sleep=lambda _s: None)
        message = str(ctx.exception)
        self.assertNotIn(FAKE_KEY, message)
        self.assertNotIn(FAKE_LABEL, message)
        self.assertIn("HTTP 500", message)
        self.assertNotIn(FAKE_KEY, repr(_gate()))

    def test_k3_check_key(self) -> None:
        self.assertEqual(len(check_key(KeyStatus(100.0, 9.0, 0.5), CAPS)), 1)
        self.assertEqual(len(check_key(KeyStatus(10.0, 0.0, 0.5), CAPS)), 1)
        self.assertEqual(check_key(STATUS, CAPS), [])


if __name__ == "__main__":
    unittest.main()
