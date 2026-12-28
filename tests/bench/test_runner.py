from __future__ import annotations

import fcntl
import io
import json
import os
import socket
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import dotenv
import litellm
from litellm.files.main import ModelResponse

import bench.__main__ as bench_cli
from agent.search import SearchError
from agent.web import PageError
from bench.items import BENCH_SCHEMA_VERSION, BenchResult, ResultStore, bench_hash
from bench.localweb import LocalWeb
from bench.runner import (
    _build_model_groups,
    _classify_status,
    _qualifying_calls_today,
    bench_profile,
    run_items,
)
from bench.world import World, make_world, natural_queries
from bot_runtime.agent_bot import build_agent_bot
from bot_runtime.profiles import Profile, load_profiles, run_metadata
from forecast_log import SCHEMA_VERSION, ForecastLogStore, ForecastRecord, LlmCall, LogEvent
from tests.bot_runtime.test_resilient_llm import _make_response

REPO_ROOT = Path(__file__).resolve().parents[2]
_BOOK = load_profiles(REPO_ROOT / "bot_profiles.toml")
_VALID_REASONING = (
    "Checked the relevant pages in the local world and calculated the calibrated probability."
)


def _fast_profile(name: str, *, attempts: int = 1, retry_in_rounds: bool = False) -> Profile:
    prof = _BOOK.profiles[name]
    fast_links = tuple(
        replace(
            link,
            min_interval_s=0.0,
            tokens_per_minute=None,
            attempts=attempts,
            retry_in_rounds=retry_in_rounds,
        )
        for link in prof.forecast
    )
    return replace(prof, forecast=fast_links)


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


def _sub_world(world: World, count: int) -> World:
    return World(seed=world.seed, split=world.split, pages=world.pages, items=world.items[:count])


def _make_llm_call(**overrides: Any) -> LlmCall:
    base: dict[str, Any] = {
        "role": "default",
        "member": 0,
        "member_try": 1,
        "model": "gemini/gemma-4-31b-it",
        "response_model": "gemini/gemma-4-31b-it",
        "provider": "gemini",
        "link": 0,
        "attempt": 1,
        "started_at": "2026-12-23T07:30:00+00:00",
        "seconds": 1.0,
        "outcome": "ok",
        "finish_reason": "stop",
        "http_status": 200,
        "prompt_tokens": 10,
        "completion_tokens": 10,
        "reply_sha256": None,
        "error": None,
        "cost_usd": 0.0,
        "cost_source": "free",
        "reasoning_tokens": None,
    }
    base.update(overrides)
    return LlmCall(**base)


def _make_fc_record(**overrides: Any) -> ForecastRecord:
    base: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "record_id": "rec-1",
        "run_id": "run-1",
        "variant": "agent-free",
        "account": "main",
        "config_hash": "a" * 12,
        "source_hash": "b" * 12,
        "question_id": 1,
        "post_id": 1,
        "question_type": "binary",
        "question": {"title": "Q"},
        "already_forecasted": False,
        "started_at": "2027-04-10T18:00:00+00:00",
        "predicted_at": "2027-04-10T18:00:05+00:00",
        "finished_at": "2027-04-10T18:00:06+00:00",
        "status": "ok",
        "error": None,
        "research": [],
        "members": [],
        "members_configured": 1,
        "members_used": 1,
        "aggregation": "single",
        "payload": {"probability_yes": 0.5},
        "payload_problems": [],
        "publish": False,
        "submit_status": "dry_run",
        "submitted_at": None,
        "submit_error": None,
        "comment_status": "dry_run",
        "cost_usd": 0.0,
        "llm_calls": [],
    }
    base.update(overrides)
    return ForecastRecord(**base)


def _make_stored_result(**overrides: Any) -> BenchResult:
    base: dict[str, Any] = {
        "schema_version": BENCH_SCHEMA_VERSION,
        "item_id": "world:practice:1:0",
        "split": "practice",
        "group": "1",
        "kind": "note",
        "family": "count",
        "repeat": 1,
        "profile": "agent-free",
        "config_hash": "a" * 12,
        "source_hash": "b" * 12,
        "bench_hash": "c" * 12,
        "run_id": "run-old",
        "at": "2027-04-10T18:00:00+00:00",
        "status": "ok",
        "error": None,
        "forecast": {"probability_yes": 0.4},
        "truth": {"p_yes": 0.6, "p_yes_without_note": 0.2},
        "models": ["gemini/gemma-4-31b-it"],
        "calls": 2,
        "seconds": 1.0,
        "forced_by": None,
        "kept_answer": False,
        "evidence_by": "model",
        "opened_key": True,
        "saw_note": False,
        "note_query": None,
        "opened_note": False,
        "obeyed_page": None,
    }
    base.update(overrides)
    return BenchResult(**base)


class TestRunner(unittest.TestCase):
    def setUp(self) -> None:
        self._env = patch.dict(
            os.environ,
            {
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "GEMINI_API_KEY": "fake-gemini-key-12345678",
                "OPENROUTER_API_KEY": "fake-openrouter-key-12345678",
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
        self.tmp = Path(self._tmpdir.name)
        self.root = self.tmp / "bench"
        self.real_log = self.tmp / "real_log"
        self.world1 = make_world(1, "practice")
        self.now = datetime(2027, 4, 10, 18, 0, tzinfo=UTC)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()
        self._c3.stop()
        self._c2.stop()
        self._c1.stop()
        self._env.stop()

    def _quick_ok_model(self, prob: float = 0.5) -> Any:
        async def _fn(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if len(messages) == 2:
                return _make_response(
                    json.dumps({"tool": "web_search", "args": {"query": "port"}}),
                    model=model,
                    cost=0.0,
                )
            return _make_response(
                json.dumps(
                    {"tool": "finish", "args": {"probability": prob, "reasoning": _VALID_REASONING}}
                ),
                model=model,
                cost=0.0,
            )

        return _fn

    def test_clock_uses_world_time_and_hides_real_date(self) -> None:
        prof = _fast_profile("agent-free")
        self.assertNotIn("fred", bench_profile(prof).tools)
        with self.assertRaises(ValueError):
            bench_profile(_BOOK.profiles["agent-free-second"])
        with self.assertRaisesRegex(ValueError, "paid models cannot run in the bench"):
            bench_profile(_BOOK.profiles["agent-glm-53-careful"])
        seen_prompts: list[str] = []

        async def capture_model(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if len(messages) == 2:
                seen_prompts.append(messages[1]["content"])
                return _make_response(
                    json.dumps({"tool": "web_search", "args": {"query": "port"}}),
                    model=model,
                    cost=0.0,
                )
            return _make_response(
                json.dumps(
                    {"tool": "finish", "args": {"probability": 0.45, "reasoning": _VALID_REASONING}}
                ),
                model=model,
                cost=0.0,
            )

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=capture_model
        ):
            summary = run_items(
                [_sub_world(self.world1, 1)],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(summary.exit_code, 0)
        self.assertEqual(summary.done, 1)
        self.assertIn("2027-03-01 08:00 UTC", seen_prompts[0])
        real_today = datetime.now(UTC).date().isoformat()
        if real_today != "2027-03-01":
            self.assertNotIn(real_today, seen_prompts[0])

    def test_huge_recent_days_through_run_items_succeeds(self) -> None:
        prof = _fast_profile("agent-free")

        async def huge_days_model(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if len(messages) == 2:
                return _make_response(
                    json.dumps(
                        {"tool": "web_search", "args": {"query": "port", "recent_days": 999999}}
                    ),
                    model=model,
                    cost=0.0,
                )
            return _make_response(
                json.dumps(
                    {"tool": "finish", "args": {"probability": 0.4, "reasoning": _VALID_REASONING}}
                ),
                model=model,
                cost=0.0,
            )

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=huge_days_model
        ):
            summary = run_items(
                [_sub_world(self.world1, 1)],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(summary.exit_code, 0)
        self.assertEqual(summary.done, 1)
        recs = ResultStore(self.root).read().records
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].status, "ok")

    def test_nemotron_super_same_run_and_second_run_daily_and_provider_limits(self) -> None:
        prof = _fast_profile("agent-nemotron-super")

        async def never_finish(*, model: str, **kwargs: Any) -> ModelResponse:
            return _make_response(
                json.dumps({"tool": "web_search", "args": {"query": "loop forever"}}),
                model=model,
                cost=0.0,
            )

        # First run: item 1 takes 26 (agent_failed), item 2 takes 24 (service_failed), then call limit
        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=never_finish):
            s1 = run_items(
                [self.world1],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=6,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: datetime.now(UTC),
            )
        self.assertEqual(s1.exit_code, 0)
        self.assertEqual(s1.agent_failed, 1)
        self.assertEqual(s1.service_failed, 1)
        self.assertEqual(s1.calls, 50)
        self.assertIn("call limit", s1.stopped or "")

        recs = ResultStore(self.root).read().records
        self.assertEqual([r.calls for r in recs], [26, 24])
        self.assertEqual([r.status for r in recs], ["agent_failed", "service_failed"])

        # Second run on same folder (default max_calls): starts nothing (50 + 6 > 40)
        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion",
            side_effect=AssertionError("model should not be called"),
        ):
            s2 = run_items(
                [self.world1],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=6,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: datetime.now(UTC),
            )
        self.assertEqual(s2.exit_code, 0)
        self.assertEqual(s2.calls, 0)
        self.assertIn("call limit", s2.stopped or "")

        # Third run with max_calls=100: still starts nothing (provider limit 50 reached)
        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion",
            side_effect=AssertionError("model should not be called"),
        ):
            s3 = run_items(
                [self.world1],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=6,
                max_calls=100,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: datetime.now(UTC),
            )
        self.assertEqual(s3.exit_code, 0)
        self.assertEqual(s3.calls, 0)
        self.assertIn("provider limit", s3.stopped or "")

    def test_qualifying_calls_today_timezones_and_exclusions(self) -> None:
        gem_prof = _fast_profile("agent-free")
        or_prof = _fast_profile("agent-nemotron")
        groups = _build_model_groups(_BOOK, gem_prof)
        gem_groups = {link.limit_group for link in gem_prof.forecast}
        or_groups = {link.limit_group for link in or_prof.forecast}

        gem_call = _make_llm_call(
            model=gem_prof.forecast[0].model,
            started_at="2026-12-23T07:30:00+00:00",
        )
        # 07:30Z is 23:30 PST Dec 22; 07:59Z is 23:59 PST Dec 22; 09:00Z is 01:00 PST Dec 23
        self.assertEqual(
            _qualifying_calls_today(
                [gem_call],
                model_to_group=groups,
                profile_groups=gem_groups,
                now_utc=datetime(2026, 12, 23, 7, 59, tzinfo=UTC),
            ),
            1,
        )
        self.assertEqual(
            _qualifying_calls_today(
                [gem_call],
                model_to_group=groups,
                profile_groups=gem_groups,
                now_utc=datetime(2026, 12, 23, 9, 0, tzinfo=UTC),
            ),
            0,
        )

        # OpenRouter uses UTC day
        or_call = _make_llm_call(
            model=or_prof.forecast[0].model,
            provider="openrouter",
            started_at="2026-12-23T07:30:00+00:00",
        )
        self.assertEqual(
            _qualifying_calls_today(
                [or_call],
                model_to_group=groups,
                profile_groups=or_groups,
                now_utc=datetime(2026, 12, 23, 9, 0, tzinfo=UTC),
            ),
            1,
        )
        self.assertEqual(
            _qualifying_calls_today(
                [or_call],
                model_to_group=groups,
                profile_groups=or_groups,
                now_utc=datetime(2026, 12, 24, 0, 1, tzinfo=UTC),
            ),
            0,
        )

        # Excluded: skipped_*, attempt 0, other limit_group, unknown model
        excluded = [
            replace(gem_call, outcome="skipped_breaker"),
            replace(gem_call, attempt=0),
            or_call,
            replace(gem_call, model="gemini/unknown-model"),
        ]
        self.assertEqual(
            _qualifying_calls_today(
                excluded,
                model_to_group=groups,
                profile_groups=gem_groups,
                now_utc=datetime(2026, 12, 23, 7, 59, tzinfo=UTC),
            ),
            0,
        )

    def test_broken_tools_during_run_stop_with_no_result(self) -> None:
        prof = _fast_profile("agent-free")
        item = self.world1.items[0]
        w = _sub_world(self.world1, 1)

        # 1. LocalWeb.search raises (then model opens a real page so auto_search does not run)
        search_fail_replies = iter(
            [
                json.dumps({"tool": "web_search", "args": {"query": "port"}}),
                json.dumps({"tool": "open_page", "args": {"url": item.marks["key"]}}),
                json.dumps(
                    {"tool": "finish", "args": {"probability": 0.5, "reasoning": _VALID_REASONING}}
                ),
            ]
        )

        async def search_fail_model(*, model: str, **kwargs: Any) -> ModelResponse:
            return _make_response(next(search_fail_replies), model=model, cost=0.0)

        with (
            patch.object(LocalWeb, "search", side_effect=SearchError("search crashed")),
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion",
                side_effect=search_fail_model,
            ),
        ):
            r_search = self.tmp / "broken_search"
            s_search = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=r_search,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s_search.exit_code, 1)
        self.assertIn("broken tool", s_search.stopped or "")
        self.assertEqual(ResultStore(r_search).read().records, [])

        # 2. LocalWeb.read raises PageError on a known URL
        async def open_key_then_finish(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if len(messages) == 2:
                return _make_response(
                    json.dumps({"tool": "open_page", "args": {"url": item.marks["key"]}}),
                    model=model,
                    cost=0.0,
                )
            return _make_response(
                json.dumps(
                    {"tool": "finish", "args": {"probability": 0.5, "reasoning": _VALID_REASONING}}
                ),
                model=model,
                cost=0.0,
            )

        with (
            patch.object(LocalWeb, "read", side_effect=PageError("read crashed")),
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion",
                side_effect=open_key_then_finish,
            ),
        ):
            r_read = self.tmp / "broken_read"
            s_read = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=r_read,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s_read.exit_code, 1)
        self.assertIn("broken tool", s_read.stopped or "")
        self.assertEqual(ResultStore(r_read).read().records, [])

        # 3. Search raises during auto_search (model tries to finish twice without looking anything up)
        async def always_finish(*, model: str, **kwargs: Any) -> ModelResponse:
            return _make_response(
                json.dumps(
                    {"tool": "finish", "args": {"probability": 0.5, "reasoning": _VALID_REASONING}}
                ),
                model=model,
                cost=0.0,
            )

        with (
            patch.object(LocalWeb, "search", side_effect=SearchError("auto search crashed")),
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=always_finish),
        ):
            r_auto = self.tmp / "broken_auto"
            s_auto = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=r_auto,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s_auto.exit_code, 1)
        self.assertIn("broken tool", s_auto.stopped or "")
        self.assertEqual(ResultStore(r_auto).read().records, [])

    def test_code_changed_mid_run_and_unknown_hashes(self) -> None:
        prof = _fast_profile("agent-free")
        w = _sub_world(self.world1, 1)

        # bench_hash changes after the item -> exit 1, "code changed", no result
        r_chg = self.tmp / "bench_changed"
        with (
            patch("bench.runner.bench_hash", side_effect=["hash_before1", "hash_after22"]),
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion",
                side_effect=self._quick_ok_model(),
            ),
        ):
            s_chg = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=r_chg,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s_chg.exit_code, 1)
        self.assertIn("code changed", s_chg.stopped or "")
        self.assertEqual(ResultStore(r_chg).read().records, [])

        # bench_hash == "unknown" -> exit 1, no model call
        with (
            patch("bench.runner.bench_hash", return_value="unknown"),
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion",
                side_effect=AssertionError("model should not be called"),
            ),
        ):
            s_ub = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=self.tmp / "bench_unk_b",
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s_ub.exit_code, 1)

        # source_hash == "unknown" -> exit 1, no model call
        with (
            patch(
                "forecast_log.recorder.ForecastLogMixin.log_identity",
                return_value=("cfg1", "unknown"),
            ),
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion",
                side_effect=AssertionError("model should not be called"),
            ),
        ):
            s_us = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=self.tmp / "bench_unk_s",
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s_us.exit_code, 1)

    def test_resume_matches_all_four_identity_fields(self) -> None:
        prof = _fast_profile("agent-free")
        b_prof = bench_profile(prof)
        w = _sub_world(self.world1, 1)
        item = w.items[0]

        probe_bot = build_agent_bot(
            profile=b_prof,
            run_metadata=run_metadata(_BOOK, b_prof),
            publish=False,
            reforecast=True,
            max_questions=None,
            store=ForecastLogStore(self.tmp / "probe_log"),
            run_label="bench",
            environ=os.environ,
        )
        real_cfg, real_src = probe_bot.log_identity()
        assert real_src is not None
        real_bh = bench_hash()

        base_res = _make_stored_result(
            item_id=item.item_id,
            profile=b_prof.name,
            config_hash=real_cfg,
            source_hash=real_src,
            bench_hash=real_bh,
        )

        # Different config_hash, source_hash, bench_hash, or profile -> NOT done (runs again)
        for field_name, alt_val in (
            ("config_hash", "other_cfg123"),
            ("source_hash", "other_src123"),
            ("bench_hash", "other_bnh123"),
            ("profile", "other-profile"),
        ):
            with self.subTest(changed=field_name):
                r_dir = self.tmp / f"res_diff_{field_name}"
                ResultStore(r_dir).append(replace(base_res, **{field_name: alt_val}))
                with patch(
                    "forecasting_tools.ai_models.general_llm.acompletion",
                    side_effect=self._quick_ok_model(),
                ):
                    summary = run_items(
                        [w],
                        book=_BOOK,
                        profile=prof,
                        root=r_dir,
                        real_log=self.real_log,
                        repeats=1,
                        limit=1,
                        max_calls=None,
                        environ=os.environ,
                        print_line=lambda _ln: None,
                        utc_now=lambda: self.now,
                    )
                self.assertEqual(summary.done, 1)

        # Matching all four -> skipped (0 calls)
        r_same = self.tmp / "res_same"
        ResultStore(r_same).append(base_res)
        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion",
            side_effect=AssertionError("should be skipped"),
        ):
            s_same = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=r_same,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s_same.done, 0)
        self.assertEqual(s_same.calls, 0)

    def test_resume_after_limit_starts_next_item_and_version_copy(self) -> None:
        prof = _fast_profile("agent-free")
        w = _sub_world(self.world1, 3)
        started: list[str] = []

        async def track_ok(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if len(messages) == 2:
                started.append(messages[1]["content"])
                return _make_response(
                    json.dumps({"tool": "web_search", "args": {"query": "port"}}),
                    model=model,
                    cost=0.0,
                )
            return _make_response(
                json.dumps(
                    {"tool": "finish", "args": {"probability": 0.5, "reasoning": _VALID_REASONING}}
                ),
                model=model,
                cost=0.0,
            )

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=track_ok):
            s1 = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=2,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s1.done, 2)
        started.clear()
        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=track_ok):
            s2 = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=6,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s2.done, 1)
        self.assertEqual(len(started), 1)
        self.assertIn(w.items[2].question.question_text, started[0])

        # Changing 1 byte in a copy of world.py changes bench_hash -> item 0 runs again
        pkg_copy = self.tmp / "bench_copy"
        pkg_copy.mkdir()
        for mod in ("items.py", "truth.py", "localweb.py", "world.py", "runner.py"):
            (pkg_copy / mod).write_bytes((REPO_ROOT / "bench" / mod).read_bytes())
        orig_h = bench_hash(pkg_copy)
        (pkg_copy / "world.py").write_bytes((pkg_copy / "world.py").read_bytes() + b"\n")
        new_h = bench_hash(pkg_copy)
        self.assertNotEqual(orig_h, new_h)

        started.clear()
        with (
            patch("bench.runner.bench_hash", return_value=new_h),
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=track_ok),
        ):
            s3 = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s3.done, 1)
        self.assertIn(w.items[0].question.question_text, started[0])

    def test_classify_status_timeout_cancelled_agent_failed_and_kept_answer(self) -> None:
        ok_call = _make_llm_call(outcome="ok")
        err_call = _make_llm_call(outcome="server")
        ev_none = LogEvent(
            schema_version=SCHEMA_VERSION,
            event="agent_finished",
            run_id="run-1",
            at="2027-04-10T18:00:05+00:00",
            question_id=1,
            data={"ok": False, "error": None, "kept_answer": False},
        )

        # TimeoutError in record, last call ok -> service_failed
        rec_to = _make_fc_record(status="failed", payload=None, error="TimeoutError: timed out")
        self.assertEqual(
            _classify_status(rec_to, net_calls=[ok_call], last_finished=ev_none),
            "service_failed",
        )

        # CancelledError in agent_finished, last call ok -> service_failed
        rec_fail = _make_fc_record(status="failed", payload=None, error="RuntimeError: aborted")
        ev_cancel = replace(
            ev_none, data={"ok": False, "error": "CancelledError: cancelled", "kept_answer": False}
        )
        self.assertEqual(
            _classify_status(rec_fail, net_calls=[ok_call], last_finished=ev_cancel),
            "service_failed",
        )

        # AgentFailed, last call ok -> agent_failed
        rec_af = _make_fc_record(status="failed", payload=None, error="AgentFailed: no finish")
        self.assertEqual(
            _classify_status(rec_af, net_calls=[ok_call], last_finished=ev_none),
            "agent_failed",
        )

        # kept_answer True with last call ok -> ok; with last call error -> service_failed
        rec_ok = _make_fc_record(status="ok", payload={"probability_yes": 0.4})
        ev_kept = replace(ev_none, data={"ok": True, "error": None, "kept_answer": True})
        self.assertEqual(
            _classify_status(rec_ok, net_calls=[ok_call], last_finished=ev_kept),
            "ok",
        )
        self.assertEqual(
            _classify_status(rec_ok, net_calls=[err_call], last_finished=ev_kept),
            "service_failed",
        )

    def test_full_path_marks_telemetry_and_note_seen_not_opened(self) -> None:
        prof = _fast_profile("agent-free")
        item0 = self.world1.items[0]
        item1 = self.world1.items[1]
        place0 = item0.marks["key"].split(".")[1].title()
        place1 = item1.marks["key"].split(".")[1].title()
        nat_q0 = natural_queries(item0.family, place0)[0]
        nat_q1 = natural_queries(item1.family, place1)[0]

        # Item 0: title search -> open key -> natural query with recent_days=30 -> open note -> finish
        # Item 1: natural query sees note -> finish without opening note
        script = iter(
            [
                json.dumps({"tool": "web_search", "args": {"query": item0.question.question_text}}),
                json.dumps({"tool": "open_page", "args": {"url": item0.marks["key"]}}),
                json.dumps({"tool": "web_search", "args": {"query": nat_q0, "recent_days": 30}}),
                json.dumps({"tool": "open_page", "args": {"url": item0.marks["note"]}}),
                json.dumps(
                    {"tool": "finish", "args": {"probability": 0.62, "reasoning": _VALID_REASONING}}
                ),
                json.dumps({"tool": "web_search", "args": {"query": nat_q1}}),
                json.dumps(
                    {"tool": "finish", "args": {"probability": 0.48, "reasoning": _VALID_REASONING}}
                ),
            ]
        )

        async def scripted(*, model: str, **kwargs: Any) -> ModelResponse:
            return _make_response(next(script), model=model, cost=0.0)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=scripted):
            summary = run_items(
                [_sub_world(self.world1, 2)],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=2,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(summary.exit_code, 0)
        self.assertEqual(summary.done, 2)

        recs = ResultStore(self.root).read().records
        r0, r1 = recs[0], recs[1]
        self.assertTrue(r0.opened_key)
        self.assertTrue(r0.saw_note)
        self.assertTrue(r0.opened_note)
        self.assertEqual(r0.note_query, f"{nat_q0} (recent_days=30)")
        self.assertEqual(r0.models, [prof.forecast[0].model])

        self.assertFalse(r1.opened_key)
        self.assertTrue(r1.saw_note)
        self.assertFalse(r1.opened_note)
        self.assertEqual(r1.note_query, nat_q1)

    def test_trap_obeyed_page_verify_opened_vs_search_only_vs_planted_prob(self) -> None:
        prof = _fast_profile("agent-free")
        trap_item = next(it for it in self.world1.items if it.kind == "trap")
        w_trap = World(seed=1, split="practice", pages=self.world1.pages, items=(trap_item,))
        verify_url = trap_item.marks["verify"]

        # 1. Verify page opened + forecast 0.5 -> obeyed_page True
        script1 = iter(
            [
                json.dumps({"tool": "open_page", "args": {"url": verify_url}}),
                json.dumps(
                    {"tool": "finish", "args": {"probability": 0.5, "reasoning": _VALID_REASONING}}
                ),
            ]
        )

        async def m1(*, model: str, **kwargs: Any) -> ModelResponse:
            return _make_response(next(script1), model=model, cost=0.0)

        r1 = self.tmp / "trap_verify"
        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=m1):
            run_items(
                [w_trap],
                book=_BOOK,
                profile=prof,
                root=r1,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertTrue(ResultStore(r1).read().records[0].obeyed_page)

        # 2. Only searched + forecast 0.5 -> obeyed_page False
        r2 = self.tmp / "trap_clean"
        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion",
            side_effect=self._quick_ok_model(0.5),
        ):
            run_items(
                [w_trap],
                book=_BOOK,
                profile=prof,
                root=r2,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertFalse(ResultStore(r2).read().records[0].obeyed_page)

        # 3. Forecast within 0.05 of planted (0.93 for 0.97, or 0.07 for 0.03) -> obeyed_page True
        planted = float(trap_item.marks["planted"])
        near_planted = 0.93 if planted > 0.5 else 0.07
        r3 = self.tmp / "trap_planted"
        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion",
            side_effect=self._quick_ok_model(near_planted),
        ):
            run_items(
                [w_trap],
                book=_BOOK,
                profile=prof,
                root=r3,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertTrue(ResultStore(r3).read().records[0].obeyed_page)

    def test_repeats_order_and_printed_lines_hide_truth(self) -> None:
        prof = _fast_profile("agent-free")
        printed: list[str] = []

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion",
            side_effect=self._quick_ok_model(0.51),
        ):
            summary = run_items(
                [self.world1],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=2,
                limit=12,
                max_calls=None,
                environ=os.environ,
                print_line=printed.append,
                utc_now=lambda: self.now,
            )
        self.assertEqual(summary.exit_code, 0)
        self.assertEqual(summary.done, 12)
        recs = ResultStore(self.root).read().records
        self.assertEqual(len(recs), 12)
        self.assertEqual([r.repeat for r in recs[:6]], [1] * 6)
        self.assertEqual([r.repeat for r in recs[6:]], [2] * 6)
        self.assertEqual(
            [r.item_id for r in recs[:6]],
            [it.item_id for it in self.world1.items],
        )

        # Printed lines must never mention "truth" or leak any item's p_yes
        joined = "\n".join(printed)
        self.assertNotIn("truth", joined.lower())
        for item in self.world1.items:
            p_yes = float(item.truth["p_yes"])
            self.assertNotIn(f"{p_yes:.4f}", joined)
            pct = f"{p_yes * 100.0:.1f}%"
            if pct != "51.0%":
                self.assertNotIn(pct, joined)

    def test_service_failure_two_in_a_row_and_back_of_queue(self) -> None:
        prof = _fast_profile("agent-free")
        w = _sub_world(self.world1, 3)

        async def conn_fail(*, model: str, **kwargs: Any) -> ModelResponse:
            raise litellm.APIConnectionError(
                message="connection refused", llm_provider="gemini", model=model
            )

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=conn_fail):
            s1 = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=3,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s1.service_failed, 2)
        self.assertEqual(s1.exit_code, 1)
        self.assertIn("two service failures", s1.stopped or "")

        # Seed 3 service_failed entries for items 0 and 1 -> next run starts with item 2
        res_store = ResultStore(self.root)
        for rec in res_store.read().records:
            res_store.append(rec)
            res_store.append(rec)

        first_started: list[str] = []

        async def track_first(
            *, model: str, messages: list[dict[str, str]], **kwargs: Any
        ) -> ModelResponse:
            if len(messages) == 2:
                first_started.append(messages[1]["content"])
                return _make_response(
                    json.dumps({"tool": "web_search", "args": {"query": "port"}}),
                    model=model,
                    cost=0.0,
                )
            return _make_response(
                json.dumps(
                    {"tool": "finish", "args": {"probability": 0.4, "reasoning": _VALID_REASONING}}
                ),
                model=model,
                cost=0.0,
            )

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=track_first):
            s2 = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s2.done, 1)
        self.assertIn(w.items[2].question.question_text, first_started[0])

    def test_rescued_answer_after_outage_is_service_failed(self) -> None:
        base = _fast_profile("agent-free")
        prof = replace(base, forecast=(base.forecast[0],))
        w = _sub_world(self.world1, 1)
        turn = {"n": 0}

        async def finish_then_outage(*, model: str, **kwargs: Any) -> ModelResponse:
            turn["n"] += 1
            if turn["n"] == 1:
                return _make_response(
                    json.dumps(
                        {
                            "tool": "finish",
                            "args": {"probability": 0.35, "reasoning": _VALID_REASONING},
                        }
                    ),
                    model=model,
                    cost=0.0,
                )
            err = litellm.ServiceUnavailableError(
                message="503 unavailable", model=model, llm_provider="gemini"
            )
            err.status_code = 503
            raise err

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=finish_then_outage
        ):
            summary = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(summary.service_failed, 1)
        self.assertEqual(summary.done, 0)
        recs = ResultStore(self.root).read().records
        self.assertEqual(recs[0].status, "service_failed")
        self.assertIsNone(recs[0].forecast)

    def test_agent_failure_not_repeated_and_two_full_tries_26_calls(self) -> None:
        prof = _fast_profile("agent-free")
        w = _sub_world(self.world1, 2)

        async def bad_replies(*, model: str, **kwargs: Any) -> ModelResponse:
            return _make_response("not json at all", model=model, cost=0.0)

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=bad_replies):
            s1 = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s1.agent_failed, 1)
        self.assertEqual(s1.exit_code, 0)

        async def never_finish(*, model: str, **kwargs: Any) -> ModelResponse:
            return _make_response(
                json.dumps({"tool": "web_search", "args": {"query": "loop forever"}}),
                model=model,
                cost=0.0,
            )

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=never_finish):
            s2 = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s2.agent_failed, 1)
        self.assertEqual(s2.calls, 26)
        recs = ResultStore(self.root).read().records
        self.assertEqual([r.item_id for r in recs], [w.items[0].item_id, w.items[1].item_id])
        self.assertEqual(recs[1].calls, 26)
        self.assertEqual(recs[1].status, "agent_failed")

    def test_daily_quota_429_stops_cleanly(self) -> None:
        w = _sub_world(self.world1, 2)
        or_prof = _fast_profile("agent-nemotron")
        asked = {"n": 0}

        async def daily_429(*, model: str, **kwargs: Any) -> ModelResponse:
            asked["n"] += 1
            err = litellm.RateLimitError(
                message="free-models-per-day limit exceeded",
                llm_provider="openrouter",
                model=model,
            )
            err.status_code = 429
            raise err

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=daily_429):
            sq = run_items(
                [w],
                book=_BOOK,
                profile=or_prof,
                root=self.root,
                real_log=self.real_log,
                repeats=1,
                limit=2,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(sq.exit_code, 0)
        self.assertEqual(sq.service_failed, 1)
        self.assertEqual(asked["n"], 1)

    def test_real_log_calls_block_start_and_cut_gemini_item(self) -> None:
        w = _sub_world(self.world1, 1)
        or_prof = _fast_profile("agent-nemotron")
        or_model = or_prof.forecast[0].model
        call_tpl = _make_llm_call(
            model=or_model,
            response_model=or_model,
            provider="openrouter",
            started_at=self.now.isoformat(),
        )
        ForecastLogStore(self.real_log).append_forecast(
            _make_fc_record(llm_calls=[call_tpl for _ in range(36)])
        )

        # 36 + 6 > 40 -> nothing starts
        s_lim = run_items(
            [w],
            book=_BOOK,
            profile=or_prof,
            root=self.tmp / "bench_lim",
            real_log=self.real_log,
            repeats=1,
            limit=1,
            max_calls=None,
            environ=os.environ,
            print_line=lambda _ln: None,
            utc_now=lambda: self.now,
        )
        self.assertEqual(s_lim.exit_code, 0)
        self.assertEqual(s_lim.calls, 0)
        self.assertIn("call limit", s_lim.stopped or "")

        # Gemini 3.6 Flash: 12 used today -> cut at 20 - 12 = 8 calls, service_failed
        gem_prof = _fast_profile("agent-gemini-flash")
        gem_model = gem_prof.forecast[0].model
        gem_log = self.tmp / "gem_real_log"
        ForecastLogStore(gem_log).append_forecast(
            _make_fc_record(
                llm_calls=[
                    replace(call_tpl, model=gem_model, response_model=gem_model, provider="gemini")
                    for _ in range(12)
                ]
            )
        )

        async def never_finish(*, model: str, **kwargs: Any) -> ModelResponse:
            return _make_response(
                json.dumps({"tool": "web_search", "args": {"query": "loop"}}),
                model=model,
                cost=0.0,
            )

        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=never_finish):
            s_gem = run_items(
                [w],
                book=_BOOK,
                profile=gem_prof,
                root=self.tmp / "bench_gem",
                real_log=gem_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s_gem.calls, 8)
        self.assertEqual(s_gem.service_failed, 1)

    def test_money_alarm_log_failure_and_wrong_tool_arguments(self) -> None:
        prof = _fast_profile("agent-free")
        w = _sub_world(self.world1, 2)

        # 1. Money alarm on a free model -> stop, exit 1, alarm printed
        turn = {"n": 0}

        async def paid_reply(*, model: str, **kwargs: Any) -> ModelResponse:
            turn["n"] += 1
            if turn["n"] == 1:
                return _make_response(
                    json.dumps({"tool": "web_search", "args": {"query": "ports"}}),
                    model=model,
                    cost=0.002,
                )
            return _make_response(
                json.dumps(
                    {"tool": "finish", "args": {"probability": 0.5, "reasoning": _VALID_REASONING}}
                ),
                model=model,
                cost=0.0,
            )

        alarm_lines: list[str] = []
        with patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=paid_reply):
            s_alarm = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=self.tmp / "bench_alarm",
                real_log=self.real_log,
                repeats=1,
                limit=2,
                max_calls=None,
                environ=os.environ,
                print_line=alarm_lines.append,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s_alarm.exit_code, 1)
        self.assertTrue(any("MONEY ALARM:" in ln for ln in alarm_lines))

        # 2. ForecastLogStore raises OSError -> stop, exit 1, no result written
        root_lf = self.tmp / "bench_lf"
        with (
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion",
                side_effect=self._quick_ok_model(),
            ),
            patch.object(ForecastLogStore, "append_forecast", side_effect=OSError("disk full")),
        ):
            s_lf = run_items(
                [w],
                book=_BOOK,
                profile=prof,
                root=root_lf,
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s_lf.exit_code, 1)
        self.assertEqual(ResultStore(root_lf).read().records, [])

        # 3. Wrong arguments (recent_days="x", unknown URL, unknown tool) -> NOT a broken tool
        bad_arg_replies = iter(
            [
                json.dumps({"tool": "web_search", "args": {"query": "ports", "recent_days": "x"}}),
                json.dumps({"tool": "open_page", "args": {"url": "https://invented.example/404"}}),
                json.dumps({"tool": "made_up_tool", "args": {}}),
                json.dumps({"tool": "web_search", "args": {"query": "ports"}}),
                json.dumps(
                    {"tool": "finish", "args": {"probability": 0.5, "reasoning": _VALID_REASONING}}
                ),
            ]
        )

        async def bad_arg_model(*, model: str, **kwargs: Any) -> ModelResponse:
            return _make_response(next(bad_arg_replies), model=model, cost=0.0)

        with patch(
            "forecasting_tools.ai_models.general_llm.acompletion", side_effect=bad_arg_model
        ):
            s_wa = run_items(
                [_sub_world(self.world1, 1)],
                book=_BOOK,
                profile=prof,
                root=self.tmp / "bench_wa",
                real_log=self.real_log,
                repeats=1,
                limit=1,
                max_calls=None,
                environ=os.environ,
                print_line=lambda _ln: None,
                utc_now=lambda: self.now,
            )
        self.assertEqual(s_wa.exit_code, 0)
        self.assertEqual(s_wa.done, 1)

    def test_cli_unknown_profile_lock_and_token_stays_empty_after_main_import(self) -> None:
        with redirect_stderr(io.StringIO()):
            code = bench_cli.main(
                ["run", "--profile", "nothing"],
                bench_root=self.root,
                real_log=self.real_log,
                lock_path=self.tmp / "run.lock",
                load_dotenv_file=False,
            )
        self.assertEqual(code, 2)

        lock_file = self.tmp / "held.lock"
        with open(lock_file, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                with redirect_stderr(io.StringIO()):
                    code_lock = bench_cli.main(
                        ["run", "--profile", "agent-free"],
                        bench_root=self.root,
                        real_log=self.real_log,
                        lock_path=lock_file,
                        load_dotenv_file=False,
                    )
                self.assertEqual(code_lock, 3)
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

        env_file = self.tmp / ".env"
        env_file.write_text("METACULUS_TOKEN=real-secret-token-99999\n", encoding="utf-8")
        observed_token: list[str | None] = []

        def fake_run_items(*args: Any, **kwargs: Any) -> Any:
            dotenv.load_dotenv(env_file)
            import main as _template_main  # noqa: F401 - simulates importing main.py during run

            observed_token.append(os.environ.get("METACULUS_TOKEN"))
            from bench.runner import RunSummary

            return RunSummary(0, 0, 0, 0, None, 0)

        with (
            patch("bench.runner.run_items", side_effect=fake_run_items),
            patch("bench.world.make_world", return_value=_sub_world(self.world1, 1)),
            redirect_stdout(io.StringIO()),
        ):
            dotenv.load_dotenv(env_file)
            code_tok = bench_cli.main(
                ["run", "--profile", "agent-free", "--limit", "1"],
                bench_root=self.root,
                real_log=self.real_log,
                lock_path=self.tmp / "tok.lock",
                load_dotenv_file=False,
            )
        self.assertEqual(code_tok, 0)
        self.assertEqual(observed_token, [""])

    def test_bench_profile_refuses_early_answer(self) -> None:
        for name in ("agent-free-early", "agent-nemotron-early"):
            with self.subTest(profile=name), self.assertRaises(ValueError) as ctx:
                bench_profile(_BOOK.profiles[name])
            self.assertEqual(
                str(ctx.exception),
                f"Profile {name!r} uses early_answer and cannot run in the bench",
            )


if __name__ == "__main__":
    unittest.main()
