"""Tests for `bot_runtime.release` (decide D1-D12, deadline L1-L4, slot/scope, and whole-path P1-P10)."""

from __future__ import annotations

import asyncio
import math
import unittest
from datetime import UTC, datetime
from types import SimpleNamespace

from bot_runtime.release import (
    ReleaseFacts,
    decide,
    is_held,
    note_release_facts,
    release_scope,
    score_deadline,
)
from forecast_log.checks import describe_checks
from forecast_log.records import ForecastRecord
from forecast_log.releases import Postponed


def _facts(
    *,
    final: float | None = 0.70,
    price: float | None = 0.40,
    price_age_days: int | None = 1,
    dropped_price: float | None = None,
    problem: str | None = None,
) -> ReleaseFacts:
    return ReleaseFacts(
        question_id=101,
        agent_run="abcd1234",
        final=final,
        price=price,
        price_age_days=price_age_days,
        dropped_price=dropped_price,
        problem=problem,
    )


def _dummy_record() -> ForecastRecord:
    return ForecastRecord(
        schema_version=1,
        record_id="r1",
        run_id="run1",
        variant="agent-free-careful",
        account="main",
        config_hash="cfg",
        source_hash="src",
        question_id=101,
        post_id=1101,
        question_type="binary",
        question={"title": "Test"},
        already_forecasted=False,
        started_at="2026-12-27T10:00:00+00:00",
        predicted_at="2026-12-27T10:01:00+00:00",
        finished_at="2026-12-27T10:01:05+00:00",
        status="ok",
        error=None,
        research=[],
        members=[],
        members_configured=1,
        members_used=1,
        aggregation="median(1)",
        payload={"probability_yes": 0.6001},
        payload_problems=[],
        publish=True,
        submit_status="postponed",
        submitted_at=None,
        submit_error=None,
        comment_status="not_attempted",
        cost_usd=0.0,
        llm_calls=[],
    )


class TestDecide(unittest.TestCase):
    def test_d1_far_first_try_with_time_postpones(self) -> None:
        dec = decide(
            _facts(final=0.70, price=0.40), earlier=None, minutes_left=140.0, withheld_24h=0
        )
        self.assertEqual(dec.action, "postpone")
        self.assertEqual(dec.reason, "price_far")
        self.assertEqual(dec.try_number, 1)
        self.assertEqual(dec.distance, 0.30)

    def test_d2_exactly_twenty_points_sends(self) -> None:
        dec = decide(
            _facts(final=0.60, price=0.40), earlier=None, minutes_left=140.0, withheld_24h=0
        )
        self.assertEqual(dec.action, "send")
        self.assertIsNone(dec.reason)
        self.assertEqual(dec.distance, 0.20)

    def test_d3_just_over_twenty_points_postpones_and_formats_one_decimal(self) -> None:
        dec = decide(
            _facts(final=0.6001, price=0.40), earlier=None, minutes_left=140.0, withheld_24h=0
        )
        self.assertEqual(dec.action, "postpone")
        self.assertEqual(dec.distance, 0.2001)
        lines = describe_checks(
            _dummy_record(),
            [],
            release_events=[
                {
                    "publish": True,
                    "action": dec.action,
                    "reason": dec.reason,
                    "try": dec.try_number,
                    "distance": dec.distance,
                    "price": 0.40,
                }
            ],
        )
        decision_rows = [ln for ln in lines if "Decision" in ln]
        self.assertEqual(len(decision_rows), 1)
        self.assertIn("20.0 points from a price of 40%", decision_rows[0])

    def test_d4_time_boundary(self) -> None:
        d_short = decide(_facts(), earlier=None, minutes_left=99.9, withheld_24h=0)
        self.assertEqual(d_short.action, "withhold")
        self.assertEqual(d_short.try_number, 1)

        d_exact = decide(_facts(), earlier=None, minutes_left=100.0, withheld_24h=0)
        self.assertEqual(d_exact.action, "postpone")

        d_none = decide(_facts(), earlier=None, minutes_left=None, withheld_24h=0)
        self.assertEqual(d_none.action, "postpone")

    def test_d5_far_after_postponement_withholds(self) -> None:
        earlier = Postponed(at=datetime(2026, 12, 27, 9, 0, tzinfo=UTC), price=0.40)
        dec = decide(_facts(), earlier=earlier, minutes_left=140.0, withheld_24h=0)
        self.assertEqual(dec.action, "withhold")
        self.assertEqual(dec.reason, "price_far")
        self.assertEqual(dec.try_number, 2)

    def test_d6_near_after_postponement_sends(self) -> None:
        earlier = Postponed(at=datetime(2026, 12, 27, 9, 0, tzinfo=UTC), price=0.40)
        dec = decide(
            _facts(final=0.55, price=0.40), earlier=earlier, minutes_left=140.0, withheld_24h=0
        )
        self.assertEqual(dec.action, "send")
        self.assertIsNone(dec.reason)
        self.assertEqual(dec.try_number, 2)
        self.assertEqual(dec.distance, 0.15)

    def test_d7_no_price_on_second_try_sends_with_price_lost(self) -> None:
        earlier = Postponed(at=datetime(2026, 12, 27, 9, 0, tzinfo=UTC), price=0.45)
        dec = decide(
            _facts(final=0.70, price=None), earlier=earlier, minutes_left=140.0, withheld_24h=0
        )
        self.assertEqual(dec.action, "send")
        self.assertEqual(dec.reason, "price_lost")
        self.assertEqual(dec.try_number, 2)

    def test_d8_dropped_price_sends_first_and_second_try(self) -> None:
        dec1 = decide(
            _facts(final=0.70, price=None, dropped_price=0.40),
            earlier=None,
            minutes_left=140.0,
            withheld_24h=0,
        )
        self.assertEqual(dec1.action, "send")
        self.assertEqual(dec1.reason, "price_dropped")

        earlier = Postponed(at=datetime(2026, 12, 27, 9, 0, tzinfo=UTC), price=0.45)
        dec2 = decide(
            _facts(final=0.70, price=None, dropped_price=0.40),
            earlier=earlier,
            minutes_left=140.0,
            withheld_24h=0,
        )
        self.assertEqual(dec2.action, "send")
        self.assertEqual(dec2.reason, "price_dropped")
        self.assertEqual(dec2.try_number, 2)

    def test_d9_daily_withholding_limit(self) -> None:
        earlier = Postponed(at=datetime(2026, 12, 27, 9, 0, tzinfo=UTC), price=0.40)

        # Still postpones when first try has time even at cap
        d_post = decide(_facts(), earlier=None, minutes_left=140.0, withheld_24h=3)
        self.assertEqual(d_post.action, "postpone")

        # Short time at cap -> sends with limit_reached
        d_short = decide(_facts(), earlier=None, minutes_left=99.9, withheld_24h=3)
        self.assertEqual(d_short.action, "send")
        self.assertEqual(d_short.reason, "limit_reached")

        # Second try at cap -> sends with limit_reached
        d_second = decide(_facts(), earlier=earlier, minutes_left=140.0, withheld_24h=3)
        self.assertEqual(d_second.action, "send")
        self.assertEqual(d_second.reason, "limit_reached")

        # Second try below cap -> withholds
        d_under = decide(_facts(), earlier=earlier, minutes_left=140.0, withheld_24h=2)
        self.assertEqual(d_under.action, "withhold")

    def test_d10_zero_price_is_a_price(self) -> None:
        dec = decide(
            _facts(final=0.30, price=0.0), earlier=None, minutes_left=140.0, withheld_24h=0
        )
        self.assertEqual(dec.action, "postpone")
        self.assertEqual(dec.distance, 0.30)

    def test_d11_non_finite_missing_or_problem_is_not_judged(self) -> None:
        for facts in (
            _facts(final=math.nan, price=0.40),
            _facts(final=0.70, price=math.nan),
            None,
            _facts(final=0.70, price=None, problem="confidence_error"),
        ):
            dec = decide(facts, earlier=None, minutes_left=140.0, withheld_24h=0)
            self.assertEqual(dec.action, "send")
            self.assertEqual(dec.reason, "not_judged")

    def test_d12_numeric_question_sends_with_null_reason(self) -> None:
        dec = decide(
            _facts(final=None, price=None), earlier=None, minutes_left=140.0, withheld_24h=0
        )
        self.assertEqual(dec.action, "send")
        self.assertIsNone(dec.reason)


class TestScoreDeadline(unittest.TestCase):
    def test_l1_l2_l3_l4_deadlines(self) -> None:
        now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
        t_open = datetime(2026, 12, 27, 10, 0, tzinfo=UTC)

        q1 = SimpleNamespace(
            open_time=t_open,
            cp_reveal_time=datetime(2026, 12, 27, 13, 0, tzinfo=UTC),
            close_time=datetime(2026, 12, 27, 22, 0, tzinfo=UTC),
        )
        self.assertEqual(score_deadline(q1, now), datetime(2026, 12, 27, 13, 0, tzinfo=UTC))

        q2 = SimpleNamespace(
            open_time=t_open,
            cp_reveal_time=t_open,
            close_time=datetime(2026, 12, 27, 13, 30, tzinfo=UTC),
        )
        self.assertEqual(score_deadline(q2, now), datetime(2026, 12, 27, 13, 30, tzinfo=UTC))

        q3 = SimpleNamespace(
            open_time=t_open,
            cp_reveal_time=datetime(2026, 12, 27, 11, 0, tzinfo=UTC),
            close_time=datetime(2026, 12, 27, 22, 0, tzinfo=UTC),
        )
        self.assertEqual(score_deadline(q3, now), datetime(2026, 12, 27, 22, 0, tzinfo=UTC))

        q4 = SimpleNamespace(open_time=t_open, cp_reveal_time=None, close_time=None)
        self.assertIsNone(score_deadline(q4, now))


class TestReleaseScope(unittest.TestCase):
    def test_child_asyncio_task_fills_parent_slot(self) -> None:
        async def _run() -> None:
            self.assertFalse(is_held())
            note_release_facts(_facts())  # outside scope: no-op
            with release_scope() as slot:

                async def _child() -> None:
                    note_release_facts(_facts(final=0.80, price=0.30))

                await asyncio.create_task(_child())
                self.assertIsNotNone(slot.facts)
                assert slot.facts is not None
                self.assertEqual(slot.facts.final, 0.80)
                slot.held = True
                self.assertTrue(is_held())
            self.assertFalse(is_held())

        asyncio.run(_run())


class _FakeHttpResponse:
    def __init__(self, status_code: int = 200, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = {} if payload is None else payload
        self.text = ""
        self.ok = 200 <= status_code < 300
        self.reason = "OK" if self.ok else "ERR"

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if not self.ok:
            raise RuntimeError(f"HTTP {self.status_code}")


class TestReleaseWholePath(unittest.TestCase):
    """Whole-path tests P1-P10 with fake models, tools, client, and clock (no network)."""

    def setUp(self) -> None:
        import socket
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        def _block(*_a: object, **_k: object) -> None:
            raise AssertionError("Network blocked in tests")

        self._sock1 = patch.object(socket.socket, "connect", _block)
        self._sock2 = patch.object(socket.socket, "connect_ex", _block)
        self._sock1.start()
        self._sock2.start()
        sleep_patch = patch(
            "forecasting_tools.helpers.metaculus_client.MetaculusClient._sleep_between_requests",
            return_value=None,
        )
        sleep_patch.start()
        self.addCleanup(sleep_patch.stop)
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()
        self._sock2.stop()
        self._sock1.stop()

    def _make_question(
        self,
        qid: int = 47001,
        post_id: int = 57001,
        *,
        minutes_left: float = 140.0,
    ) -> object:
        from datetime import timedelta

        from forecasting_tools.data_models.questions import BinaryQuestion

        return BinaryQuestion(
            question_text=f"Will event {qid} happen?",
            id_of_question=qid,
            id_of_post=post_id,
            page_url=f"https://www.metaculus.com/questions/{post_id}",
            open_time=self.now - timedelta(hours=2),
            close_time=self.now + timedelta(minutes=minutes_left),
            tournament_slugs=["bot-testing-area"],
            already_forecasted=False,
            api_json={
                "id": post_id,
                "projects": {"default_project": {"slug": "bot-testing-area"}},
                "question": {"id": qid, "my_forecasts": {"history": []}},
            },
        )

    def _make_careful_profile(self) -> object:
        from dataclasses import replace
        from pathlib import Path

        from bot_runtime.profiles import load_profiles

        book = load_profiles(Path(__file__).resolve().parents[2] / "bot_profiles.toml")
        base = book.profiles["agent-free-careful"]
        return replace(
            base,
            forecast=tuple(
                replace(lnk, min_interval_s=0.0, tokens_per_minute=None) for lnk in base.forecast
            ),
        )

    def _write_temp_careful_profiles(self) -> object:
        from pathlib import Path

        raw = (Path(__file__).resolve().parents[2] / "bot_profiles.toml").read_text(
            encoding="utf-8"
        )
        edited = (
            raw.replace(
                'default_profile = "baseline-noresearch"',
                'default_profile = "agent-free-careful"',
                1,
            )
            .replace("min_interval_s = 2.2", "min_interval_s = 0.0")
            .replace("tokens_per_minute = 14400", "# tokens_per_minute removed for fast test")
        )
        p = self.tmp / "careful_profiles.toml"
        p.write_text(edited, encoding="utf-8")
        return p

    def _make_toolbox_factory(self, profile: object) -> object:
        from agent.search import SearchHit
        from agent.tools import build_toolbox
        from agent.web import Page

        def _search(query: str, *, recent_days: int | None = None) -> list[SearchHit]:
            return [
                SearchHit(
                    title="Market price update",
                    url="https://example.org/market",
                    published="2026-12-27",
                    snippet="Polymarket currently prices this exact question at 40%.",
                )
            ]

        def _read_page(url: str) -> Page:
            return Page(url=url, text="Polymarket 40%.", truncated=False, attempts=1)

        return lambda: build_toolbox(
            profile.tools,  # type: ignore[attr-defined]
            profile.limits,  # type: ignore[attr-defined]
            read_page=_read_page,
            search=_search,
            fred=SimpleNamespace(search=lambda _t: [], series=lambda _s: None),  # type: ignore[arg-type]
        )

    @staticmethod
    def _far_replies(prob: float = 0.70, second_prob: float | None = None) -> list[str]:
        import json

        reasoning = (
            "Polymarket currently prices this exact question at 40% based on the search result, "
            "and after reviewing the base rate and evidence I assign my probability."
        )
        first_finish = json.dumps(
            {
                "tool": "finish",
                "args": {
                    "class": "ELECT",
                    "start": {
                        "kind": "price",
                        "value": 0.40,
                        "source": "Polymarket",
                        "date": "2026-12-27",
                        "same_question": True,
                    },
                    "probability": prob,
                    "reasoning": reasoning,
                },
            }
        )
        after_look = json.dumps(
            {
                "tool": "finish",
                "args": {
                    "class": "ELECT",
                    "start": {
                        "kind": "price",
                        "value": 0.40,
                        "source": "Polymarket",
                        "date": "2026-12-27",
                        "same_question": True,
                    },
                    "probability": prob if second_prob is None else second_prob,
                    "reasoning": "Checked again. " + reasoning,
                },
            }
        )
        return [
            json.dumps({"tool": "web_search", "args": {"query": "polymarket price"}}),
            first_finish,
            after_look,
        ]

    @staticmethod
    def _near_replies(prob: float = 0.55) -> list[str]:
        import json

        reasoning = (
            "Polymarket currently prices this exact question at 40% based on the search result, "
            "and after reviewing the base rate and evidence I stay close to the market."
        )
        return [
            json.dumps({"tool": "web_search", "args": {"query": "polymarket price"}}),
            json.dumps(
                {
                    "tool": "finish",
                    "args": {
                        "class": "ELECT",
                        "start": {
                            "kind": "price",
                            "value": 0.40,
                            "source": "Polymarket",
                            "date": "2026-12-27",
                            "same_question": True,
                        },
                        "probability": prob,
                        "reasoning": reasoning,
                    },
                }
            ),
        ]

    def _build_bot(
        self,
        store: object,
        *,
        publish: bool,
        profile: object | None = None,
        pending_dir: object | None = None,
    ) -> object:
        from pathlib import Path

        from bot_runtime.agent_bot import build_agent_bot
        from bot_runtime.posting import PendingComments
        from bot_runtime.settings import ALLOWED_TOURNAMENT_SLUG

        prof = profile if profile is not None else self._make_careful_profile()
        bot = build_agent_bot(
            profile=prof,  # type: ignore[arg-type]
            run_metadata={"name": prof.name},  # type: ignore[attr-defined]
            publish=publish,
            reforecast=False,
            max_questions=None,
            store=store,  # type: ignore[arg-type]
            run_label="test_questions",
            make_toolbox=self._make_toolbox_factory(prof),  # type: ignore[arg-type]
            utc_now=lambda: self.now,
        )
        if publish:
            pdir = Path(pending_dir) if pending_dir is not None else Path(store.root)  # type: ignore[attr-defined]
            bot.configure_publishing(
                tournaments=(ALLOWED_TOURNAMENT_SLUG,),
                minibench_allowed=False,
                pending=PendingComments(pdir),
            )
        return bot

    def test_p1_p2_p3_full_cli_postpone_withhold_skip_and_second_try_send(self) -> None:
        import io
        import os
        from contextlib import redirect_stderr, redirect_stdout
        from unittest.mock import patch

        import run_bot
        from agent.search import SearchHit, TavilySearch
        from bot_runtime.posting import PendingComments
        from forecast_log import ForecastLogStore
        from tests.bot_runtime.test_resilient_llm import _make_response

        profiles_path = self._write_temp_careful_profiles()
        env = {
            "METACULUS_TOKEN": "tok-release-12345678",
            "GEMINI_API_KEY": "gem-release-12345678",
            "FRED_API_KEY": "fred-release-12345678",
            "TAVILY_API_KEY": "tav-release-12345678",
        }

        def _fake_search(
            self_s: object, query: str, *, recent_days: int | None = None
        ) -> list[SearchHit]:
            return [
                SearchHit(
                    title="Market",
                    url="https://example.org/m",
                    published="2026-12-27",
                    snippet="Polymarket shows 40% for this question.",
                )
            ]

        def _run_cli(
            log_dir: object,
            replies: list[str],
            questions: list[object],
        ) -> tuple[int, str, list[tuple[str, str]], int]:
            it = iter(replies)
            llm_calls = {"n": 0}
            http_posts: list[tuple[str, str]] = []

            async def _fake_acompletion(*_a: object, **_k: object) -> object:
                llm_calls["n"] += 1
                return _make_response(next(it))

            def _fake_request(method: str, url: str, **_k: object) -> _FakeHttpResponse:
                if method.upper() == "POST":
                    http_posts.append((method.upper(), url))
                    return _FakeHttpResponse(201, {})
                return _FakeHttpResponse(200, {"id": 99, "results": []})

            out, err = io.StringIO(), io.StringIO()
            with (
                patch.dict(os.environ, env, clear=True),
                patch(
                    "forecasting_tools.ai_models.general_llm.acompletion",
                    side_effect=_fake_acompletion,
                ),
                patch.object(TavilySearch, "search", _fake_search),
                patch(
                    "forecasting_tools.helpers.metaculus_client.MetaculusClient.get_all_open_questions_from_tournament",
                    return_value=questions,
                ),
                patch("requests.api.request", side_effect=_fake_request),
                patch("run_bot.datetime") as dt_mock,
                patch("bot_runtime.bot.datetime") as bot_dt_mock,
                patch("bot_runtime.agent_bot.datetime") as ag_dt_mock,
                redirect_stdout(out),
                redirect_stderr(err),
            ):
                dt_mock.now.return_value = self.now
                bot_dt_mock.now.return_value = self.now
                ag_dt_mock.now.return_value = self.now
                code = run_bot.main(
                    [
                        "--mode",
                        "test_questions",
                        "--publish",
                        "--limit",
                        "1",
                        "--log-dir",
                        str(log_dir),
                    ],
                    profiles_path=profiles_path,  # type: ignore[arg-type]
                    lock_path=self.tmp / "run.lock",
                    load_dotenv_file=False,
                    heartbeat_interval_s=3600.0,
                )
            return code, out.getvalue(), http_posts, llm_calls["n"]

        # P1: First far try -> postponed, no HTTP POST, no pending comment, exit 0
        log_p12 = self.tmp / "log_p12"
        q = self._make_question(47101, 57101, minutes_left=140.0)
        code1, out1, posts1, calls1 = _run_cli(log_p12, self._far_replies(0.70), [q])
        self.assertEqual(code1, 0, out1)
        self.assertEqual(posts1, [])
        self.assertGreater(calls1, 0)
        self.assertEqual(PendingComments(log_p12).read(), ([], []))
        store12 = ForecastLogStore(log_p12)
        recs1 = store12.read_forecasts().records
        self.assertEqual(len(recs1), 1)
        self.assertEqual(recs1[0].status, "ok")
        self.assertEqual(recs1[0].submit_status, "postponed")
        self.assertEqual(recs1[0].payload, {"probability_yes": 0.7})
        self.assertEqual(recs1[0].comment_status, "not_attempted")
        rel_evs1 = [e for e in store12.read_events().records if e.event == "release_decision"]
        self.assertEqual(len(rel_evs1), 1)
        self.assertEqual(rel_evs1[0].data["action"], "postpone")
        self.assertEqual(rel_evs1[0].data["reason"], "price_far")
        self.assertEqual(rel_evs1[0].data["try"], 1)
        self.assertIn("NOT SENT, will be tried again", out1)
        self.assertIn("Decision", out1)

        # P2: Second run with history -> still far -> withheld; third run does not touch question
        code2, out2, posts2, _ = _run_cli(log_p12, self._far_replies(0.70), [q])
        self.assertEqual(code2, 0)
        self.assertEqual(posts2, [])
        self.assertEqual(PendingComments(log_p12).read(), ([], []))
        recs2 = store12.read_forecasts().records
        self.assertEqual(len(recs2), 2)
        self.assertEqual(recs2[1].submit_status, "withheld")
        self.assertIn("NOT SENT, low confidence", out2)
        self.assertIn("still 30 points from a price of 40%; final", out2)

        code3, _, posts3, calls3 = _run_cli(log_p12, [], [q])
        self.assertEqual(code3, 0)
        self.assertEqual(posts3, [])
        self.assertEqual(calls3, 0)
        self.assertEqual(len(store12.read_forecasts().records), 2)

        # P3: After P1, second run gets near answer (0.55 vs 0.40) -> forecast and comment posted once
        log_p3 = self.tmp / "log_p3"
        code_a, _, posts_a, _ = _run_cli(log_p3, self._far_replies(0.70), [q])
        self.assertEqual(code_a, 0)
        self.assertEqual(posts_a, [])
        code_b, _, posts_b, _ = _run_cli(log_p3, self._near_replies(0.55), [q])
        self.assertEqual(code_b, 0)
        self.assertEqual(len(posts_b), 2)  # 1 prediction + 1 comment
        recs_p3 = ForecastLogStore(log_p3).read_forecasts().records
        self.assertEqual(recs_p3[-1].submit_status, "submitted")

    def test_p4_dry_run_logs_publish_false_and_leaves_history_empty(self) -> None:
        from unittest.mock import patch

        from forecast_log import ForecastLogStore, read_release_history
        from tests.bot_runtime.test_resilient_llm import _make_response

        store = ForecastLogStore(self.tmp / "log_p4")
        bot = self._build_bot(store, publish=False)
        replies = iter(self._far_replies(0.70))

        async def _fake(*_a: object, **_k: object) -> object:
            return _make_response(next(replies))

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_fake):
            reports = asyncio.run(bot.forecast_questions([self._make_question(47201, 57201)]))  # type: ignore[attr-defined]

        self.assertEqual(len(reports), 1)
        rec = store.read_forecasts().records[0]
        self.assertEqual(rec.submit_status, "dry_run")
        events = store.read_events().records
        rel = [e for e in events if e.event == "release_decision"]
        self.assertEqual(len(rel), 1)
        self.assertIs(rel[0].data["publish"], False)
        self.assertEqual(rel[0].data["action"], "postpone")
        history = read_release_history(events)
        self.assertEqual(history.postponed, {})
        self.assertEqual(history.withheld, {})

    def test_p5_p6_p7_p8_p9_p10_edge_cases(self) -> None:
        import logging
        from datetime import timedelta
        from pathlib import Path
        from unittest.mock import patch

        from forecasting_tools.data_models.questions import ConditionalQuestion

        from bot_runtime.bot import InvalidForecast, build_bot
        from bot_runtime.profiles import load_profiles
        from forecast_log import ForecastLogStore, ReleaseHistory, describe_checks
        from tests.bot_runtime.test_resilient_llm import _make_response

        # P5a: decide() raises -> sent, reason="error", warning + Decision row
        store_5a = ForecastLogStore(self.tmp / "log_p5a")
        bot_5a = self._build_bot(store_5a, publish=True)
        replies_5a = iter(self._far_replies(0.70))
        posts_5a: list[str] = []

        async def _fake_5a(*_a: object, **_k: object) -> object:
            return _make_response(next(replies_5a))

        def _post_5a(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            posts_5a.append(url)
            return _FakeHttpResponse(201, {})

        with (
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_fake_5a),
            patch("bot_runtime.bot.decide", side_effect=RuntimeError("boom")),
            patch("requests.api.request", side_effect=_post_5a),
            self.assertLogs("bot_runtime.bot", level=logging.WARNING) as logs_5a,
        ):
            asyncio.run(bot_5a.forecast_questions([self._make_question(47301, 57301)]))  # type: ignore[attr-defined]
        self.assertEqual(len(posts_5a), 2)
        self.assertEqual(store_5a.read_forecasts().records[0].submit_status, "submitted")
        rel_5a = [e for e in store_5a.read_events().records if e.event == "release_decision"]
        self.assertEqual(rel_5a[0].data["reason"], "error")
        self.assertTrue(any("Release decision failed" in m for m in logs_5a.output))
        checks_5a = describe_checks(
            store_5a.read_forecasts().records[0], [], release_events=[rel_5a[0].data]
        )
        self.assertIn("  Decision       could not be judged", checks_5a)

        # P5b: confidence step raises -> sent, reason="not_judged", warning + Decision row
        store_5b = ForecastLogStore(self.tmp / "log_p5b")
        bot_5b = self._build_bot(store_5b, publish=True)
        replies_5b = iter(self._near_replies(0.55))
        posts_5b: list[str] = []

        async def _fake_5b(*_a: object, **_k: object) -> object:
            return _make_response(next(replies_5b))

        def _post_5b(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            posts_5b.append(url)
            return _FakeHttpResponse(201, {})

        with (
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_fake_5b),
            patch(
                "bot_runtime.agent_bot._build_confidence_payload",
                side_effect=RuntimeError("conf boom"),
            ),
            patch("requests.api.request", side_effect=_post_5b),
            self.assertLogs("bot_runtime.bot", level=logging.WARNING) as logs_5b,
        ):
            asyncio.run(bot_5b.forecast_questions([self._make_question(47302, 57302)]))  # type: ignore[attr-defined]
        self.assertEqual(len(posts_5b), 2)
        self.assertEqual(store_5b.read_forecasts().records[0].submit_status, "submitted")
        rel_5b = [e for e in store_5b.read_events().records if e.event == "release_decision"]
        self.assertEqual(rel_5b[0].data["reason"], "not_judged")
        self.assertEqual(rel_5b[0].data["problem"], "confidence_error")
        self.assertTrue(any("could not judge" in m for m in logs_5b.output))
        checks_5b = describe_checks(
            store_5b.read_forecasts().records[0], [], release_events=[rel_5b[0].data]
        )
        self.assertIn("  Decision       could not be judged", checks_5b)

        # P6: event cannot be written -> forecast is sent
        store_6 = ForecastLogStore(self.tmp / "log_p6")
        bot_6 = self._build_bot(store_6, publish=True)
        replies_6 = iter(self._far_replies(0.70))
        posts_6: list[str] = []
        orig_append = store_6.append_event

        def _fail_release_event(ev: object) -> None:
            if getattr(ev, "event", None) == "release_decision":
                raise OSError("disk full")
            orig_append(ev)  # type: ignore[arg-type]

        async def _fake_6(*_a: object, **_k: object) -> object:
            return _make_response(next(replies_6))

        def _post_6(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            posts_6.append(url)
            return _FakeHttpResponse(201, {})

        with (
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_fake_6),
            patch.object(store_6, "append_event", side_effect=_fail_release_event),
            patch("requests.api.request", side_effect=_post_6),
            self.assertLogs("bot_runtime.bot", level=logging.WARNING),
        ):
            asyncio.run(bot_6.forecast_questions([self._make_question(47303, 57303)]))  # type: ignore[attr-defined]
        self.assertEqual(len(posts_6), 2)
        self.assertEqual(store_6.read_forecasts().records[0].submit_status, "submitted")

        # P7: held question, then normal question on same bot -> second is sent
        store_7 = ForecastLogStore(self.tmp / "log_p7")
        bot_7 = self._build_bot(store_7, publish=True)
        replies_7 = iter(self._far_replies(0.70) + self._near_replies(0.45))
        posts_7: list[str] = []

        async def _fake_7(*_a: object, **_k: object) -> object:
            return _make_response(next(replies_7))

        def _post_7(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            posts_7.append(url)
            return _FakeHttpResponse(201, {})

        q7a = self._make_question(47304, 57304, minutes_left=140.0)
        q7b = self._make_question(47305, 57305, minutes_left=150.0)
        with (
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_fake_7),
            patch("requests.api.request", side_effect=_post_7),
        ):
            asyncio.run(bot_7.forecast_questions([q7a, q7b]))  # type: ignore[attr-defined]
        recs_7 = {r.question_id: r for r in store_7.read_forecasts().records}
        self.assertEqual(recs_7[47304].submit_status, "postponed")
        self.assertEqual(recs_7[47305].submit_status, "submitted")
        self.assertEqual(len(posts_7), 2)

        # P8: first member try is far and then fails validation, second is near -> sent
        store_8 = ForecastLogStore(self.tmp / "log_p8")
        bot_8 = self._build_bot(store_8, publish=True)
        replies_8 = iter(self._far_replies(0.70) + self._near_replies(0.45))
        posts_8: list[str] = []
        orig_validate = bot_8._validate_member_result  # type: ignore[attr-defined]
        val_calls = {"n": 0}

        def _fail_first_validate(res: object, q: object) -> None:
            val_calls["n"] += 1
            if val_calls["n"] == 1:
                raise InvalidForecast("forced first-try failure")
            orig_validate(res, q)

        async def _fake_8(*_a: object, **_k: object) -> object:
            return _make_response(next(replies_8))

        def _post_8(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            posts_8.append(url)
            return _FakeHttpResponse(201, {})

        with (
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_fake_8),
            patch.object(bot_8, "_validate_member_result", side_effect=_fail_first_validate),
            patch("requests.api.request", side_effect=_post_8),
        ):
            asyncio.run(bot_8.forecast_questions([self._make_question(47306, 57306)]))  # type: ignore[attr-defined]
        self.assertEqual(val_calls["n"], 2)
        self.assertEqual(len(posts_8), 2)
        self.assertEqual(store_8.read_forecasts().records[0].submit_status, "submitted")

        # P9a: conditional question -> sent, no release_decision event
        store_9a = ForecastLogStore(self.tmp / "log_p9a")
        bot_9a = self._build_bot(store_9a, publish=True)
        q_parent = self._make_question(47307, 57307)
        q_child = self._make_question(47308, 57308)
        q_yes = self._make_question(47309, 57309)
        q_no = self._make_question(47310, 57309)
        q_cond = ConditionalQuestion(
            question_text="Conditional?",
            id_of_question=47311,
            id_of_post=57309,
            page_url="https://www.metaculus.com/questions/57309",
            parent=q_parent,  # type: ignore[arg-type]
            child=q_child,  # type: ignore[arg-type]
            question_yes=q_yes,  # type: ignore[arg-type]
            question_no=q_no,  # type: ignore[arg-type]
            tournament_slugs=["bot-testing-area"],
            already_forecasted=False,
            api_json={
                "id": 57309,
                "projects": {"default_project": {"slug": "bot-testing-area"}},
                "question": {"id": 47311, "my_forecasts": {"history": []}},
            },
        )
        replies_9a = iter(self._far_replies(0.70) + self._far_replies(0.70))
        posts_9a: list[str] = []

        async def _fake_9a(*_a: object, **_k: object) -> object:
            return _make_response(next(replies_9a))

        def _post_9a(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            posts_9a.append(url)
            return _FakeHttpResponse(201, {})

        with (
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_fake_9a),
            patch("requests.api.request", side_effect=_post_9a),
        ):
            asyncio.run(bot_9a.forecast_questions([q_cond]))  # type: ignore[attr-defined]
        self.assertGreaterEqual(len(posts_9a), 2)
        self.assertEqual(
            [e for e in store_9a.read_events().records if e.event == "release_decision"], []
        )

        # P9b: agent profile without the option -> sent, no event
        book = load_profiles(Path(__file__).resolve().parents[2] / "bot_profiles.toml")
        from dataclasses import replace

        methods_prof = replace(
            book.profiles["agent-free-methods"],
            forecast=tuple(
                replace(lnk, min_interval_s=0.0, tokens_per_minute=None)
                for lnk in book.profiles["agent-free-methods"].forecast
            ),
        )
        store_9b = ForecastLogStore(self.tmp / "log_p9b")
        bot_9b = self._build_bot(store_9b, publish=True, profile=methods_prof)
        replies_9b = iter(self._far_replies(0.70))
        posts_9b: list[str] = []

        async def _fake_9b(*_a: object, **_k: object) -> object:
            return _make_response(next(replies_9b))

        def _post_9b(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            posts_9b.append(url)
            return _FakeHttpResponse(201, {})

        with (
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_fake_9b),
            patch("requests.api.request", side_effect=_post_9b),
        ):
            asyncio.run(bot_9b.forecast_questions([self._make_question(47312, 57312)]))  # type: ignore[attr-defined]
        self.assertEqual(len(posts_9b), 2)
        self.assertEqual(
            [e for e in store_9b.read_events().records if e.event == "release_decision"], []
        )

        # P9c: template bot -> sent, no event
        tpl_prof = replace(
            book.profiles["baseline-noresearch"],
            members=1,
            forecast=tuple(
                replace(lnk, min_interval_s=0.0, tokens_per_minute=None)
                for lnk in book.profiles["baseline-noresearch"].forecast[:1]
            ),
            parser=tuple(
                replace(lnk, min_interval_s=0.0, tokens_per_minute=None)
                for lnk in book.profiles["baseline-noresearch"].parser[:1]
            ),
        )
        store_9c = ForecastLogStore(self.tmp / "log_p9c")
        bot_9c = build_bot(
            profile=tpl_prof,
            run_metadata={"name": tpl_prof.name},
            publish=True,
            reforecast=False,
            max_questions=1,
            store=store_9c,
            run_label="test_questions",
        )
        bot_9c._utc_now_fn = lambda: self.now  # type: ignore[attr-defined]
        posts_9c: list[str] = []

        async def _fake_9c(*_a: object, **_k: object) -> object:
            return _make_response('```json\n{"prediction_in_decimal": 0.7}\n```\nProbability: 70%')

        def _post_9c(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            posts_9c.append(url)
            return _FakeHttpResponse(201, {})

        with (
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_fake_9c),
            patch("requests.api.request", side_effect=_post_9c),
        ):
            asyncio.run(bot_9c.forecast_questions([self._make_question(47313, 57313)]))  # type: ignore[attr-defined]
        self.assertEqual(len(posts_9c), 2)
        self.assertEqual(
            [e for e in store_9c.read_events().records if e.event == "release_decision"], []
        )

        # P10: two questions withheld in 24h, then two far ones without time -> first withheld, second sent with limit_reached
        store_10 = ForecastLogStore(self.tmp / "log_p10")
        bot_10 = self._build_bot(store_10, publish=True)
        bot_10.set_release_history(  # type: ignore[attr-defined]
            ReleaseHistory(
                postponed={},
                withheld={
                    9901: self.now - timedelta(hours=10),
                    9902: self.now - timedelta(hours=2),
                },
            )
        )
        q10a = self._make_question(47320, 57320, minutes_left=60.0)
        q10b = self._make_question(47321, 57321, minutes_left=65.0)
        replies_10 = iter(self._far_replies(0.70) + self._far_replies(0.70))
        posts_10: list[str] = []

        async def _fake_10(*_a: object, **_k: object) -> object:
            return _make_response(next(replies_10))

        def _post_10(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            posts_10.append(url)
            return _FakeHttpResponse(201, {})

        with (
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_fake_10),
            patch("requests.api.request", side_effect=_post_10),
        ):
            asyncio.run(bot_10.forecast_questions([q10a, q10b]))  # type: ignore[attr-defined]
        recs_10 = {r.question_id: r for r in store_10.read_forecasts().records}
        self.assertEqual(recs_10[47320].submit_status, "withheld")
        self.assertEqual(recs_10[47321].submit_status, "submitted")
        self.assertEqual(len(posts_10), 2)
        rel_10 = {
            e.question_id: e.data
            for e in store_10.read_events().records
            if e.event == "release_decision"
        }
        self.assertEqual(rel_10[47320]["action"], "withhold")
        self.assertEqual(rel_10[47321]["action"], "send")
        self.assertEqual(rel_10[47321]["reason"], "limit_reached")

    def test_finding_3c_3d_3e_3f_history_gate_reveal_deadline_dropped_price_and_log_config(
        self,
    ) -> None:
        import io
        import json
        import os
        from contextlib import redirect_stderr, redirect_stdout
        from dataclasses import replace
        from datetime import timedelta
        from pathlib import Path
        from unittest.mock import patch

        import run_bot
        from agent.search import SearchHit, TavilySearch
        from bot_runtime.profiles import load_profiles
        from forecast_log import ForecastLogStore
        from forecast_log.records import SCHEMA_VERSION, LogEvent
        from tests.bot_runtime.test_resilient_llm import _make_response

        # 3c: profile without low_confidence="withhold" ignores release history in run_bot.main
        raw_profiles = (Path(__file__).resolve().parents[2] / "bot_profiles.toml").read_text(
            encoding="utf-8"
        )
        methods_default = (
            raw_profiles.replace(
                'default_profile = "baseline-noresearch"',
                'default_profile = "agent-free-methods"',
                1,
            )
            .replace("min_interval_s = 2.2", "min_interval_s = 0.0")
            .replace("tokens_per_minute = 14400", "# tokens_per_minute removed for fast test")
        )
        methods_profiles_path = self.tmp / "methods_profiles.toml"
        methods_profiles_path.write_text(methods_default, encoding="utf-8")

        log_3c = self.tmp / "log_3c"
        store_3c = ForecastLogStore(log_3c)
        store_3c.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="release_decision",
                run_id="prev-run",
                at=(self.now - timedelta(hours=1)).isoformat(),
                question_id=47401,
                data={"publish": True, "action": "withhold", "reason": "price_far", "price": 0.4},
            )
        )
        q_3c = self._make_question(47401, 57401, minutes_left=140.0)
        replies_3c = iter(self._near_replies(0.50))
        posts_3c: list[str] = []

        async def _fake_3c(*_a: object, **_k: object) -> object:
            return _make_response(next(replies_3c))

        def _req_3c(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            if method.upper() == "POST":
                posts_3c.append(url)
                return _FakeHttpResponse(201, {})
            return _FakeHttpResponse(200, {"id": 99, "results": []})

        def _search_3c(
            _self: object, _query: str, *, recent_days: int | None = None
        ) -> list[SearchHit]:
            return [
                SearchHit(
                    title="Market",
                    url="https://example.org/m",
                    published="2026-12-27",
                    snippet="Polymarket shows 40% for this question.",
                )
            ]

        env_3c = {
            "METACULUS_TOKEN": "tok-3c-12345678",
            "GEMINI_API_KEY": "gem-3c-12345678",
            "FRED_API_KEY": "fred-3c-12345678",
            "TAVILY_API_KEY": "tav-3c-12345678",
        }
        out_3c, err_3c = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, env_3c, clear=True),
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion",
                side_effect=_fake_3c,
            ),
            patch.object(TavilySearch, "search", _search_3c),
            patch(
                "forecasting_tools.helpers.metaculus_client.MetaculusClient.get_all_open_questions_from_tournament",
                return_value=[q_3c],
            ),
            patch("requests.api.request", side_effect=_req_3c),
            patch("run_bot.datetime") as dt_mock,
            patch("bot_runtime.bot.datetime") as bot_dt_mock,
            patch("bot_runtime.agent_bot.datetime") as ag_dt_mock,
            redirect_stdout(out_3c),
            redirect_stderr(err_3c),
        ):
            dt_mock.now.return_value = self.now
            bot_dt_mock.now.return_value = self.now
            ag_dt_mock.now.return_value = self.now
            code_3c = run_bot.main(
                [
                    "--mode",
                    "test_questions",
                    "--publish",
                    "--limit",
                    "1",
                    "--log-dir",
                    str(log_3c),
                ],
                profiles_path=methods_profiles_path,
                lock_path=self.tmp / "run_3c.lock",
                load_dotenv_file=False,
                heartbeat_interval_s=3600.0,
            )
        self.assertEqual(code_3c, 0, out_3c.getvalue())
        # Question was NOT skipped despite earlier withhold event in events.jsonl
        self.assertEqual(len(posts_3c), 2)
        recs_3c = store_3c.read_forecasts().records
        self.assertEqual(len(recs_3c), 1)
        self.assertEqual(recs_3c[0].question_id, 47401)
        self.assertEqual(recs_3c[0].submit_status, "submitted")

        # 3d: reveal time in 60 min overrides 10h close_time on the whole path -> withheld
        store_3d = ForecastLogStore(self.tmp / "log_3d")
        bot_3d = self._build_bot(store_3d, publish=True)
        q_3d = self._make_question(47402, 57402, minutes_left=600.0)
        q_3d.cp_reveal_time = self.now + timedelta(minutes=60)  # type: ignore[attr-defined]
        replies_3d = iter(self._far_replies(0.70))
        posts_3d: list[str] = []

        async def _fake_3d(*_a: object, **_k: object) -> object:
            return _make_response(next(replies_3d))

        def _req_3d(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            posts_3d.append(url)
            return _FakeHttpResponse(201, {})

        with (
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion",
                side_effect=_fake_3d,
            ),
            patch("requests.api.request", side_effect=_req_3d),
        ):
            asyncio.run(bot_3d.forecast_questions([q_3d]))  # type: ignore[attr-defined]
        self.assertEqual(posts_3d, [])
        self.assertEqual(store_3d.read_forecasts().records[0].submit_status, "withheld")
        rel_3d = [e for e in store_3d.read_events().records if e.event == "release_decision"]
        self.assertEqual(len(rel_3d), 1)
        self.assertEqual(rel_3d[0].data["action"], "withhold")
        self.assertEqual(rel_3d[0].data["minutes_left"], 60.0)

        # 3e: agent drops price after look_again -> sent with reason="price_dropped" and dropped_price=0.4
        store_3e = ForecastLogStore(self.tmp / "log_3e")
        bot_3e = self._build_bot(store_3e, publish=True)
        reasoning_3e = (
            "After checking the Polymarket contract again, it resolves on a different date "
            "and does not match this exact question, so I drop the price and keep 70%."
        )
        dropped_replies = iter(
            [
                json.dumps({"tool": "web_search", "args": {"query": "polymarket price"}}),
                json.dumps(
                    {
                        "tool": "finish",
                        "args": {
                            "class": "ELECT",
                            "start": {
                                "kind": "price",
                                "value": 0.40,
                                "source": "Polymarket",
                                "date": "2026-12-27",
                                "same_question": True,
                            },
                            "probability": 0.70,
                            "reasoning": reasoning_3e,
                        },
                    }
                ),
                json.dumps(
                    {
                        "tool": "finish",
                        "args": {
                            "class": "ELECT",
                            "start": {
                                "kind": "none",
                                "value": None,
                                "source": "",
                                "date": None,
                                "same_question": False,
                            },
                            "probability": 0.70,
                            "reasoning": reasoning_3e,
                        },
                    }
                ),
            ]
        )
        posts_3e: list[str] = []

        async def _fake_3e(*_a: object, **_k: object) -> object:
            return _make_response(next(dropped_replies))

        def _req_3e(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            posts_3e.append(url)
            return _FakeHttpResponse(201, {})

        with (
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion",
                side_effect=_fake_3e,
            ),
            patch("requests.api.request", side_effect=_req_3e),
        ):
            asyncio.run(bot_3e.forecast_questions([self._make_question(47403, 57403)]))  # type: ignore[attr-defined]
        self.assertEqual(len(posts_3e), 2)
        self.assertEqual(store_3e.read_forecasts().records[0].submit_status, "submitted")
        rel_3e = [e for e in store_3e.read_events().records if e.event == "release_decision"]
        self.assertEqual(len(rel_3e), 1)
        self.assertEqual(rel_3e[0].data["action"], "send")
        self.assertEqual(rel_3e[0].data["reason"], "price_dropped")
        self.assertEqual(rel_3e[0].data["dropped_price"], 0.4)

        # 3f: AgentBot log config includes low_confidence only when "withhold"
        started_3d = next(e for e in store_3d.read_events().records if e.event == "run_started")
        self.assertEqual(started_3d.data["config"].get("low_confidence"), "withhold")

        book = load_profiles(Path(__file__).resolve().parents[2] / "bot_profiles.toml")
        methods_prof = replace(
            book.profiles["agent-free-methods"],
            forecast=tuple(
                replace(lnk, min_interval_s=0.0, tokens_per_minute=None)
                for lnk in book.profiles["agent-free-methods"].forecast
            ),
        )
        store_3f = ForecastLogStore(self.tmp / "log_3f")
        bot_3f = self._build_bot(store_3f, publish=False, profile=methods_prof)
        self.assertNotIn("low_confidence", bot_3f._build_log_config())  # type: ignore[attr-defined]
        self.assertEqual(bot_3d._build_log_config().get("low_confidence"), "withhold")  # type: ignore[attr-defined]


if __name__ == "__main__":
    unittest.main()
