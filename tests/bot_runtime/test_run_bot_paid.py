"""Tests for the start of a run with a paid profile in `run_bot.main`; the bot and the key are fakes."""

from __future__ import annotations

import io
import os
import socket
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

import run_bot
from bot_runtime.spending import KeyStatus, SpendingError
from forecast_log import ForecastLogStore
from tests.bot_runtime.test_profiles import REAL_PROFILES_PATH, write_paid_profiles

PAID_KEY = "fake-personal-key-12345678"
PAID = ["--profile", "agent-glm-53-careful"]


def _status(*, limit: float = 10.0, remaining: float = 9.0, today: float = 0.5) -> KeyStatus:
    return KeyStatus(limit_usd=limit, remaining_usd=remaining, used_today_usd=today)


def _block_network(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


class _FakeBot:
    """A bot that answers no question and only shows that it was started."""

    log_failures = 0
    last_run_id = "bot-run-1"
    money_alarms: tuple[Any, ...] = ()
    queue_rank: Any = None

    async def forecast_on_tournament(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        return []


class TestPaidStart(unittest.TestCase):
    def setUp(self) -> None:
        for name in ("connect", "connect_ex"):
            patcher = patch.object(socket.socket, name, _block_network)
            patcher.start()
            self.addCleanup(patcher.stop)
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.tmp = Path(tmpdir.name)
        self.log_dir = self.tmp / "log"
        self.paid_path = write_paid_profiles(self.tmp / "paid.toml")
        self.env = {
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "METACULUS_TOKEN": "fake-metaculus-token-987654321",
            "GEMINI_API_KEY": "fake-gemini-secret-123456789",
            "OPENROUTER_API_KEY": "fake-openrouter-secret-111222333",
            "OPENROUTER_PERSONAL_API_KEY": PAID_KEY,
            "FRED_API_KEY": "fake-fred-secret-111222333",
            "TAVILY_API_KEY": "fake-tavily-secret-111222333",
        }
        self.built: list[dict[str, Any]] = []
        self.keys_read: list[str] = []

    def _main(
        self,
        *extra: str,
        key: KeyStatus | Exception | None = None,
        path: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> tuple[int, str, str]:
        """Run `run_bot.main` with a fake key reader and bot; returns exit code, stdout and stderr."""

        def read_key(api_key: str) -> KeyStatus:
            self.keys_read.append(api_key)
            if isinstance(key, Exception):
                raise key
            assert key is not None
            return key

        def build(**kwargs: Any) -> _FakeBot:
            self.built.append(kwargs)
            return _FakeBot()

        out, err = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.env if env is None else env, clear=True),
            patch("bot_runtime.bot.build_bot", side_effect=build),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = run_bot.main(
                ["--mode", "test_questions", *extra],
                profiles_path=self.paid_path if path is None else path,
                log_dir=self.log_dir,
                lock_path=self.tmp / "run_bot.lock",
                load_dotenv_file=False,
                read_key=read_key,
            )
        return code, out.getvalue(), err.getvalue()

    def _events(self) -> list[tuple[str, dict[str, Any]]]:
        records = ForecastLogStore(self.log_dir).read_events().records
        return [(e.event, e.data) for e in records]

    def test_bad_key_stops_the_run_and_leaves_a_trace(self) -> None:
        cases: list[tuple[KeyStatus | Exception, str]] = [
            (SpendingError("the key has no credit limit"), "the key has no credit limit"),
            (_status(limit=100.0), "the key's limit is above max_key_limit_usd"),
            (_status(remaining=0.0), "no money left on the key"),
        ]
        for number, (key, text) in enumerate(cases, start=1):
            with self.subTest(text=text):
                code, _, err = self._main(*PAID, key=key)
                self.assertEqual(code, 2)
                self.assertIn(f"Spending error: {text}", err)
                self.assertNotIn(PAID_KEY, err)
                events = self._events()
                self.assertEqual(len(events), number)
                self.assertEqual(events[-1][0], "spending_stopped")
                self.assertEqual(
                    (events[-1][1]["stage"], events[-1][1]["cap"]), ("start", "key_check")
                )
        self.assertEqual(self.built, [])

    def test_good_key_starts_the_bot_with_a_gate(self) -> None:
        code, out, err = self._main(*PAID, key=_status())
        self.assertEqual(code, 0, err)
        self.assertEqual(self.keys_read, [PAID_KEY])
        self.assertEqual(self.built[0]["gate"].api_key, PAID_KEY)
        self.assertEqual(
            [name for name, _ in self._events()], ["spending_started", "spending_finished"]
        )
        self.assertIn(
            "SPENDING: run $0.0000 of $1.50, today $0.5000 of $4.00, key $9.0000 left of $10.00",
            out,
        )
        log_text = (self.log_dir / "events.jsonl").read_text(encoding="utf-8")
        self.assertNotIn(PAID_KEY, log_text + out + err)

    def test_spending_line_is_printed_also_when_the_summary_fails(self) -> None:
        with patch.object(run_bot, "_print_summary", side_effect=RuntimeError("broken")):
            _, out, _ = self._main(*PAID, key=_status())
        self.assertIn("SPENDING: run $", out)

    def test_only_as_many_questions_as_the_caps_can_pay(self) -> None:
        for today, limit, expected in ((3.2, "2", 1), (0.5, "2", 2), (0.5, "9", 3)):
            with self.subTest(today=today, limit=limit):
                self._main(*PAID, "--limit", limit, key=_status(today=today))
                self.assertEqual(self.built[-1]["max_questions"], expected)

    def test_no_startable_question_builds_no_bot_but_settles_comments(self) -> None:
        settled: list[Any] = []
        with patch.object(
            run_bot, "_settle_and_log_comments", side_effect=lambda **kw: settled.append(kw)
        ):
            code, _, err = self._main(*PAID, key=_status(today=3.6))
            self.assertEqual((code, settled), (1, []))
            code, _, _ = self._main(*PAID, "--publish", key=_status(today=3.6))
        self.assertEqual((code, len(settled)), (1, 1))
        self.assertEqual(self.built, [])
        self.assertIn("no question can start", err)
        name, data = [e for e in self._events() if e[0] == "spending_stopped"][-1]
        self.assertEqual((name, data["stage"], data["cap"]), ("spending_stopped", "start", "day"))
        self.assertAlmostEqual(data["left_usd"], 0.4)
        self.assertNotIn("run_started", [event for event, _ in self._events()])

    def test_paid_default_must_be_named_on_this_computer(self) -> None:
        code, _, err = self._main(key=_status())
        self.assertEqual(code, 2)
        self.assertIn("must be named with --profile", err)
        self.assertEqual((self.keys_read, self.built), ([], []))
        code, _, _ = self._main(key=_status(), env={**self.env, "GITHUB_ACTIONS": "true"})
        self.assertEqual((code, len(self.built)), (0, 1))

    def test_free_profile_never_reads_the_key(self) -> None:
        code, out, _ = self._main("--profile", "agent-free-careful", path=REAL_PROFILES_PATH)
        self.assertEqual((code, self.keys_read, self._events()), (0, [], []))
        self.assertIsNone(self.built[0]["gate"])
        self.assertNotIn("SPENDING", out)


if __name__ == "__main__":
    unittest.main()
