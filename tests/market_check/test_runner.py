from __future__ import annotations

import fcntl
import io
import os
import tempfile
import unittest
from collections.abc import Callable, Sequence
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

from agent.fred import FredError, FredSeries
from bot_runtime.profiles import load_profiles
from forecast_log.records import SCHEMA_VERSION as LOG_SCHEMA_VERSION
from forecast_log.records import ForecastRecord, LlmCall, LogEvent
from forecast_log.store import ForecastLogStore
from market_check.__main__ import main as cli_main
from market_check.questions import (
    SCHEMA_VERSION,
    SERIES,
    CheckError,
    Round,
    RoundItem,
    RoundStore,
    Version,
    Yardstick,
    check_hash,
    make_round,
)
from market_check.runner import (
    choose_round,
    create_round,
    open_items,
    refusal,
    run_round,
    use_of_calculator,
)
from run_bot import DEFAULT_PROFILES_PATH


def _weekdays_ending(end: date, count: int) -> tuple[date, ...]:
    days: list[date] = []
    cur = end
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur -= timedelta(days=1)
    days.reverse()
    return tuple(days)


def _series_s(
    *,
    series_id: str = "DGS2",
    end: date = date(2026, 12, 24),
    units: str = "Percent",
    shift: float = 0.0,
) -> FredSeries:
    dates = _weekdays_ending(end, 300)
    values = tuple(round(50.0 + shift + 0.05 * i + 0.01 * ((i * i) % 37), 2) for i in range(300))
    return FredSeries(
        series_id=series_id,
        title=f"Series {series_id}",
        units=units,
        frequency="Daily",
        seasonal_adjustment="Not Seasonally Adjusted",
        last_updated=end.isoformat(),
        dates=dates,
        values=values,
    )


def _ev(
    name: str,
    data: dict[str, Any],
    *,
    run_id: str = "run-1",
    question_id: int | None = None,
) -> LogEvent:
    return LogEvent(
        schema_version=LOG_SCHEMA_VERSION,
        at="2026-12-25T12:00:00+00:00",
        run_id=run_id,
        question_id=question_id,
        event=name,
        data=data,
    )


def _call(outcome: str = "ok", *, model: str = "gemini/gemma-4-31b-it") -> LlmCall:
    return LlmCall(
        role="default",
        member=0,
        member_try=1,
        model=model,
        response_model=model,
        provider="gemini",
        link=0,
        attempt=1,
        started_at="2026-12-25T12:00:00+00:00",
        seconds=1.0,
        outcome=outcome,
        finish_reason="stop" if outcome == "ok" else None,
        http_status=200 if outcome == "ok" else 503,
        prompt_tokens=100,
        completion_tokens=50,
        reply_sha256="abc" if outcome == "ok" else None,
        error=None if outcome == "ok" else outcome,
    )


class _ScriptedFred:
    def __init__(
        self,
        responses: dict[str, list[FredSeries | Exception]] | None = None,
        *,
        default_series: dict[str, FredSeries] | None = None,
    ) -> None:
        self._responses = {k: list(v) for k, v in (responses or {}).items()}
        self._defaults = default_series or {}
        self.calls: list[str] = []

    def series(self, series_id: str) -> FredSeries:
        self.calls.append(series_id)
        if self._responses.get(series_id):
            nxt = self._responses[series_id].pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt
        return self._defaults[series_id]

    def search(self, text: str) -> list[dict[str, str]]:
        return []


class _FakeBot:
    def __init__(
        self,
        fc_store: ForecastLogStore,
        handler: Callable[[Any, str, ForecastLogStore], None],
        *,
        cfg_hash: str = "cfg-1",
        src_hash: str = "src-1",
    ) -> None:
        self._fc_store = fc_store
        self._handler = handler
        self._cfg_hash = cfg_hash
        self._src_hash = src_hash
        self.log_failures = 0
        self.last_run_id: str | None = None
        self.money_alarms: list[dict[str, Any]] = []
        self.asked_ids: list[int] = []
        self.seen_tokens: list[str | None] = []
        self._counter = 0

    def log_identity(self) -> tuple[str, str]:
        return self._cfg_hash, self._src_hash

    async def forecast_questions(
        self, questions: Sequence[Any], *, return_exceptions: bool = True
    ) -> list[Any]:
        _ = return_exceptions
        self._counter += 1
        run_id = f"run-{self._counter}"
        self.last_run_id = run_id
        self.seen_tokens.append(os.environ.get("METACULUS_TOKEN"))
        for q in questions:
            self.asked_ids.append(q.id_of_question)
            self._handler(q, run_id, self._fc_store)
        return []


def _write_fc(
    fc_store: ForecastLogStore,
    *,
    run_id: str,
    qid: int,
    status: str = "ok",
    prob: float | None = 0.40,
    error: str | None = None,
    llm_calls: list[LlmCall] | None = None,
    events: list[LogEvent] | None = None,
) -> None:
    rec = ForecastRecord(
        schema_version=LOG_SCHEMA_VERSION,
        record_id=f"rec-{run_id}-{qid}",
        run_id=run_id,
        variant="agent-free",
        account="main",
        config_hash="cfg-1",
        source_hash="src-1",
        question_id=qid,
        post_id=qid,
        question_type="binary",
        question={"title": f"Q {qid}"},
        already_forecasted=False,
        started_at="2026-12-25T12:00:00+00:00",
        predicted_at="2026-12-25T12:01:00+00:00" if status == "ok" else None,
        finished_at="2026-12-25T12:01:00+00:00",
        status=status,
        error=error,
        research=[],
        members=[],
        members_configured=1,
        members_used=1 if status == "ok" else 0,
        aggregation="agent" if status == "ok" else None,
        payload={"probability_yes": prob} if (status == "ok" and prob is not None) else None,
        payload_problems=[] if status == "ok" else None,
        publish=False,
        submit_status="dry_run",
        submitted_at=None,
        submit_error=None,
        comment_status="not_attempted",
        cost_usd=0.0,
        llm_calls=llm_calls if llm_calls is not None else [_call("ok")],
    )
    fc_store.append_forecast(rec)
    for ev in events or []:
        fc_store.append_event(ev)


class TestUseOfCalculator(unittest.TestCase):
    def setUp(self) -> None:
        self.item = RoundItem("DGS2", "Treasury", "Percent", 0.40, 65.09)
        self.target = date(2027, 1, 1)
        self.yard = Yardstick(chance=0.376667, steps=6, last_date=date(2026, 12, 24))

    def test_u1_asked_exact_and_one_less_step(self) -> None:
        for steps_logged in (6, 5):
            events = [
                _ev(
                    "agent_step",
                    {
                        "agent_run": "a1",
                        "tool": "fred_series",
                        "status": "ok",
                        "args": {"series_id": "DGS2", "threshold": 65.09},
                        "log": {"steps": steps_logged, "last_date": "2026-12-24"},
                    },
                ),
                _ev("agent_finished", {"agent_run": "a1", "ok": True}),
            ]
            self.assertEqual(
                use_of_calculator(events, item=self.item, target=self.target, yard=self.yard),
                "asked",
            )

    def test_u2_ranged_cases(self) -> None:
        # 1. right steps, no threshold
        ev_no_th = [
            _ev(
                "agent_step",
                {
                    "agent_run": "a1",
                    "tool": "fred_series",
                    "status": "ok",
                    "args": {"series_id": "DGS2"},
                    "log": {"steps": 6, "last_date": "2026-12-24"},
                },
            ),
            _ev("agent_finished", {"agent_run": "a1", "ok": True}),
        ]
        # 2. right steps, different threshold (65.10 vs 65.09)
        ev_other_th = [
            _ev(
                "agent_step",
                {
                    "agent_run": "a1",
                    "tool": "fred_series",
                    "status": "ok",
                    "args": {"series_id": "DGS2", "threshold": 65.10},
                    "log": {"steps": 6, "last_date": "2026-12-24"},
                },
            ),
            _ev("agent_finished", {"agent_run": "a1", "ok": True}),
        ]
        # 3. series read, then range_from_values ok
        ev_read_then_range = [
            _ev(
                "agent_step",
                {
                    "agent_run": "a1",
                    "tool": "fred_series",
                    "status": "ok",
                    "args": {"series_id": "DGS2"},
                    "log": {"steps": None, "last_date": "2026-12-24"},
                },
            ),
            _ev(
                "agent_step",
                {
                    "agent_run": "a1",
                    "tool": "range_from_values",
                    "status": "ok",
                    "args": {"values": [1.0, 2.0]},
                    "log": {},
                },
            ),
            _ev("agent_finished", {"agent_run": "a1", "ok": True}),
        ]
        for events in (ev_no_th, ev_other_th, ev_read_then_range):
            self.assertEqual(
                use_of_calculator(events, item=self.item, target=self.target, yard=self.yard),
                "ranged",
            )

    def test_u3_read_and_none(self) -> None:
        ev_read = [
            _ev(
                "agent_step",
                {
                    "agent_run": "a1",
                    "tool": "fred_series",
                    "status": "ok",
                    "args": {"series_id": "DGS2"},
                    "log": {"steps": None, "last_date": "2026-12-24"},
                },
            ),
            _ev("agent_finished", {"agent_run": "a1", "ok": True}),
        ]
        ev_web = [
            _ev(
                "agent_step",
                {
                    "agent_run": "a1",
                    "tool": "web_search",
                    "status": "ok",
                    "args": {"query": "DGS2"},
                    "log": {},
                },
            ),
            _ev("agent_finished", {"agent_run": "a1", "ok": True}),
        ]
        self.assertEqual(
            use_of_calculator(ev_read, item=self.item, target=self.target, yard=self.yard),
            "read",
        )
        self.assertEqual(
            use_of_calculator(ev_web, item=self.item, target=self.target, yard=self.yard),
            "none",
        )

    def test_u4_two_tries_uses_only_last_try(self) -> None:
        events = [
            _ev(
                "agent_step",
                {
                    "agent_run": "try1",
                    "tool": "fred_series",
                    "status": "ok",
                    "args": {"series_id": "DGS2", "threshold": 65.09},
                    "log": {"steps": 6, "last_date": "2026-12-24"},
                },
            ),
            _ev("agent_finished", {"agent_run": "try1", "ok": False, "error": "timeout"}),
            _ev(
                "agent_step",
                {
                    "agent_run": "try2",
                    "tool": "finish",
                    "status": "ok",
                    "args": {"probability_yes": 0.5},
                    "log": {},
                },
            ),
            _ev("agent_finished", {"agent_run": "try2", "ok": True}),
        ]
        self.assertEqual(
            use_of_calculator(events, item=self.item, target=self.target, yard=self.yard),
            "none",
        )


class TestProfilesAndChooseRound(unittest.TestCase):
    def test_p1_profile_refusal_rules(self) -> None:
        book = load_profiles(DEFAULT_PROFILES_PATH)
        for name in (
            "baseline-noresearch",
            "agent-nemotron-super",
            "agent-free-second",
            "agent-free-early",
            "agent-glm-53-careful",
        ):
            self.assertIsNotNone(refusal(book.profiles[name]), msg=f"expected refusal for {name}")
        self.assertIsNone(refusal(book.profiles["agent-free"]))

    def test_n3_choose_round_cases(self) -> None:
        ver = Version("agent-free", "cfg-1", "src-1", "chk-1")
        now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
        r1 = make_round(1, [_series_s(series_id="DGS2")], now=now)
        r2 = Round(
            schema_version=SCHEMA_VERSION,
            number=2,
            created_at=now.isoformat(),
            target_date="2027-01-01",
            items=r1.items,
        )

        # No rounds -> create 1
        c_empty = choose_round([], [], version=ver, today=date(2026, 12, 25), new_round=False)
        self.assertEqual((c_empty.action, c_empty.number), ("create", 1))

        # Target 3 days away -> nothing (names --new-round)
        c_3d = choose_round([r2], [], version=ver, today=date(2026, 12, 29), new_round=False)
        self.assertEqual(c_3d.action, "nothing")
        self.assertIn("--new-round", c_3d.message)

        # Target 4 days away -> use
        c_4d = choose_round([r2], [], version=ver, today=date(2026, 12, 28), new_round=False)
        self.assertEqual(c_4d.action, "use")
        self.assertEqual(c_4d.round, r2)

        # --new-round after round 2 -> create 3
        c_new = choose_round([r1, r2], [], version=ver, today=date(2026, 12, 25), new_round=True)
        self.assertEqual((c_new.action, c_new.number), ("create", 3))


class TestRunRoundBehaviors(unittest.TestCase):
    def setUp(self) -> None:
        self.book = load_profiles(DEFAULT_PROFILES_PATH)
        self.profile = self.book.profiles["agent-free"]
        self.now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
        self.series_map = {sid: _series_s(series_id=sid) for sid in SERIES[:4]}
        self.round1 = make_round(1, list(self.series_map.values()), now=self.now)

    def test_u5_fred_http_429_vs_invalid_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RoundStore(Path(tmp))
            fc_store = ForecastLogStore(store.root / "forecast_log")
            errors = ["FRED HTTP 429", "invalid threshold"]
            idx = 0

            def handler(q: Any, run_id: str, fs: ForecastLogStore) -> None:
                nonlocal idx
                err = errors[idx]
                idx += 1
                _write_fc(
                    fs,
                    run_id=run_id,
                    qid=q.id_of_question,
                    status="ok",
                    prob=0.5,
                    events=[
                        _ev(
                            "agent_step",
                            {
                                "agent_run": "a1",
                                "tool": "fred_series",
                                "status": "error",
                                "args": {"series_id": "DGS2"},
                                "log": {"error": err},
                            },
                            run_id=run_id,
                            question_id=q.id_of_question,
                        ),
                        _ev(
                            "agent_finished",
                            {"agent_run": "a1", "ok": True},
                            run_id=run_id,
                            question_id=q.id_of_question,
                        ),
                    ],
                )

            bot = _FakeBot(fc_store, handler)
            fred = _ScriptedFred(default_series=self.series_map)
            rc = run_round(
                self.round1,
                book=self.book,
                profile=self.profile,
                store=store,
                limit=2,
                fred=fred,  # type: ignore[arg-type]
                environ={},
                print_line=lambda _: None,
                utc_now=lambda: self.now,
                bot=bot,  # type: ignore[arg-type]
            )
            self.assertEqual(rc, 1)
            results = store.results().records
            self.assertEqual(len(results), 2)
            self.assertEqual((results[0].status, results[0].use), ("service_failed", "none"))
            self.assertIsNone(results[0].answer)
            self.assertEqual((results[1].status, results[1].use), ("ok", "none"))
            self.assertEqual(results[1].answer, 0.5)

    def test_n1_n2_two_service_failures_stop_and_resume_puts_unasked_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RoundStore(Path(tmp))
            fc_store = ForecastLogStore(store.root / "forecast_log")
            call_num = 0

            def handler_n1(q: Any, run_id: str, fs: ForecastLogStore) -> None:
                nonlocal call_num
                call_num += 1
                if call_num == 1:
                    _write_fc(
                        fs,
                        run_id=run_id,
                        qid=q.id_of_question,
                        status="ok",
                        prob=0.12,
                        events=[
                            _ev(
                                "agent_finished",
                                {"agent_run": "a1", "ok": True},
                                run_id=run_id,
                                question_id=q.id_of_question,
                            )
                        ],
                    )
                else:
                    _write_fc(
                        fs,
                        run_id=run_id,
                        qid=q.id_of_question,
                        status="failed",
                        error="AllModelsFailed: 503",
                        llm_calls=[_call("server")],
                        events=[
                            _ev(
                                "agent_finished",
                                {"agent_run": "a1", "ok": False, "error": "AllModelsFailed: 503"},
                                run_id=run_id,
                                question_id=q.id_of_question,
                            )
                        ],
                    )

            bot1 = _FakeBot(fc_store, handler_n1)
            fred = _ScriptedFred(default_series=self.series_map)
            rc1 = run_round(
                self.round1,
                book=self.book,
                profile=self.profile,
                store=store,
                limit=12,
                fred=fred,  # type: ignore[arg-type]
                environ={},
                print_line=lambda _: None,
                utc_now=lambda: self.now,
                bot=bot1,  # type: ignore[arg-type]
            )
            self.assertEqual(rc1, 1)
            res1 = store.results().records
            self.assertEqual([r.status for r in res1], ["ok", "service_failed", "service_failed"])

            # N2: run again -> starts with never-asked item 3 (SERIES[3]), skips answered item 0
            asked_series: list[str] = []

            def handler_n2(q: Any, run_id: str, fs: ForecastLogStore) -> None:
                sid = q.page_url.rsplit("/", maxsplit=1)[-1]
                asked_series.append(sid)
                _write_fc(
                    fs,
                    run_id=run_id,
                    qid=q.id_of_question,
                    status="ok",
                    prob=0.5,
                    events=[
                        _ev(
                            "agent_finished",
                            {"agent_run": "a1", "ok": True},
                            run_id=run_id,
                            question_id=q.id_of_question,
                        )
                    ],
                )

            bot2 = _FakeBot(fc_store, handler_n2)
            rc2 = run_round(
                self.round1,
                book=self.book,
                profile=self.profile,
                store=store,
                limit=12,
                fred=fred,  # type: ignore[arg-type]
                environ={},
                print_line=lambda _: None,
                utc_now=lambda: self.now,
                bot=bot2,  # type: ignore[arg-type]
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(asked_series, [SERIES[3], SERIES[1], SERIES[2]])
            self.assertNotIn(SERIES[0], asked_series)

    def test_n4_n5_n9_expired_token_cleared_and_last_failure_exits_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RoundStore(Path(tmp))
            fc_store = ForecastLogStore(store.root / "forecast_log")
            # SERIES[0] already has data on 2027-01-01 -> expired; SERIES[1] ok; SERIES[2] agent_failed
            three_round = make_round(
                1,
                [self.series_map[s] for s in SERIES[:3]],
                now=self.now,
            )
            expired_series = _series_s(series_id=SERIES[0], end=date(2027, 1, 1))
            fred = _ScriptedFred(
                default_series={
                    SERIES[0]: expired_series,
                    SERIES[1]: self.series_map[SERIES[1]],
                    SERIES[2]: self.series_map[SERIES[2]],
                }
            )
            call_i = 0

            def handler(q: Any, run_id: str, fs: ForecastLogStore) -> None:
                nonlocal call_i
                call_i += 1
                if call_i == 1:
                    _write_fc(
                        fs,
                        run_id=run_id,
                        qid=q.id_of_question,
                        status="ok",
                        prob=0.45,
                        events=[
                            _ev(
                                "agent_finished",
                                {"agent_run": "a1", "ok": True},
                                run_id=run_id,
                                question_id=q.id_of_question,
                            )
                        ],
                    )
                else:
                    _write_fc(
                        fs,
                        run_id=run_id,
                        qid=q.id_of_question,
                        status="failed",
                        error="AgentFailed: no finish",
                        llm_calls=[_call("ok")],
                        events=[
                            _ev(
                                "agent_finished",
                                {"agent_run": "a1", "ok": False, "error": "AgentFailed: no finish"},
                                run_id=run_id,
                                question_id=q.id_of_question,
                            )
                        ],
                    )

            bot = _FakeBot(fc_store, handler)
            with patch.dict(os.environ, {"METACULUS_TOKEN": "secret-token"}, clear=False):
                rc = run_round(
                    three_round,
                    book=self.book,
                    profile=self.profile,
                    store=store,
                    limit=12,
                    fred=fred,  # type: ignore[arg-type]
                    environ=dict(os.environ),
                    print_line=lambda _: None,
                    utc_now=lambda: self.now,
                    bot=bot,  # type: ignore[arg-type]
                )
            # N9: last question failed -> exit 1
            self.assertEqual(rc, 1)
            # N5: METACULUS_TOKEN was empty every time the bot ran
            self.assertEqual(bot.seen_tokens, ["", ""])
            # N4: first question expired without calling agent; other two called
            self.assertEqual(len(bot.asked_ids), 2)
            results = store.results().records
            self.assertEqual([r.status for r in results], ["expired", "ok", "agent_failed"])
            self.assertIsNone(results[0].run_id)
            # Expired item is not open anymore
            ver = Version("agent-free", "cfg-1", "src-1", check_hash())
            self.assertEqual(
                [it.series_id for it in open_items(three_round, results, version=ver)], [SERIES[2]]
            )

    def test_n6_same_data_reread_ok_and_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RoundStore(Path(tmp))
            fc_store = ForecastLogStore(store.root / "forecast_log")
            two_round = make_round(
                1, [self.series_map[SERIES[0]], self.series_map[SERIES[1]]], now=self.now
            )

            # For SERIES[0]: first read ends 2026-12-24, agent logs 2026-12-25, second read ends 2026-12-25 -> ok with new yardstick
            # For SERIES[1]: first read ends 2026-12-24, agent logs 2026-12-25, second read STILL ends 2026-12-24 -> stale
            s0_old = _series_s(series_id=SERIES[0], end=date(2026, 12, 24))
            s0_new = _series_s(series_id=SERIES[0], end=date(2026, 12, 25), shift=0.2)
            s1_old = _series_s(series_id=SERIES[1], end=date(2026, 12, 24))
            fred = _ScriptedFred(
                responses={
                    SERIES[0]: [s0_old, s0_new],
                    SERIES[1]: [s1_old, s1_old],
                }
            )
            limits_by_sid = {it.series_id: it.limit for it in two_round.items}

            def handler(q: Any, run_id: str, fs: ForecastLogStore) -> None:
                sid = q.page_url.rsplit("/", maxsplit=1)[-1]
                _write_fc(
                    fs,
                    run_id=run_id,
                    qid=q.id_of_question,
                    status="ok",
                    prob=0.35,
                    events=[
                        _ev(
                            "agent_step",
                            {
                                "agent_run": "a1",
                                "tool": "fred_series",
                                "status": "ok",
                                "args": {"series_id": sid, "threshold": limits_by_sid[sid]},
                                "log": {"steps": 5, "last_date": "2026-12-25"},
                            },
                            run_id=run_id,
                            question_id=q.id_of_question,
                        ),
                        _ev(
                            "agent_finished",
                            {"agent_run": "a1", "ok": True},
                            run_id=run_id,
                            question_id=q.id_of_question,
                        ),
                    ],
                )

            bot = _FakeBot(fc_store, handler)
            rc = run_round(
                two_round,
                book=self.book,
                profile=self.profile,
                store=store,
                limit=12,
                fred=fred,  # type: ignore[arg-type]
                environ={},
                print_line=lambda _: None,
                utc_now=lambda: self.now,
                bot=bot,  # type: ignore[arg-type]
            )
            self.assertEqual(rc, 1)  # because item 2 is stale
            results = store.results().records
            self.assertEqual(results[0].status, "ok")
            self.assertEqual(results[0].yardstick_last_date, "2026-12-25")
            self.assertEqual(results[0].yardstick_steps, 5)
            self.assertEqual(results[1].status, "stale")
            self.assertEqual(results[1].answer, 0.35)

    def test_n8_create_round_fails_on_series_7_writes_nothing(self) -> None:
        responses: dict[str, list[FredSeries | Exception]] = {}
        for idx, sid in enumerate(SERIES):
            if idx == 6:
                responses[sid] = [FredError("FRED HTTP 503")]
            else:
                responses[sid] = [_series_s(series_id=sid)]
        fred = _ScriptedFred(responses=responses)
        with self.assertRaises(CheckError):
            create_round(1, fred=fred, now=self.now)  # type: ignore[arg-type]

        # Also end-to-end through CLI: rounds.jsonl is not created and exit code is 1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mc"
            lock_path = Path(tmp) / "run_bot.lock"
            fred2 = _ScriptedFred(
                responses={
                    sid: [FredError("FRED HTTP 503")] if i == 6 else [_series_s(series_id=sid)]
                    for i, sid in enumerate(SERIES)
                }
            )
            fc_store = ForecastLogStore(root / "forecast_log")
            fake_bot = _FakeBot(fc_store, lambda q, r, s: None)
            env_vars = {
                "GEMINI_API_KEY": "g-key",
                "FRED_API_KEY": "f-key",
                "TAVILY_API_KEY": "t-key",
            }
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with (
                patch.dict(os.environ, env_vars, clear=False),
                redirect_stdout(out_buf),
                redirect_stderr(err_buf),
            ):
                rc = cli_main(
                    ["run", "--profile", "agent-free"],
                    root=root,
                    lock_path=lock_path,
                    load_dotenv_file=False,
                    fred_factory=lambda _k: fred2,  # type: ignore[arg-type]
                    utc_now=lambda: self.now,
                    bot=fake_bot,  # type: ignore[arg-type]
                )
            self.assertEqual(rc, 1)
            self.assertFalse((root / "rounds.jsonl").exists())
            self.assertIn("FRED HTTP 503", err_buf.getvalue())

    def test_p2_refused_profile_exits_2_creates_no_files_and_calls_no_client(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mc"
            lock_path = Path(tmp) / "run_bot.lock"

            def exploding_fred(_key: str) -> Any:
                raise AssertionError("FRED client must not be created for refused profile")

            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc = cli_main(
                    ["run", "--profile", "agent-nemotron-super"],
                    root=root,
                    lock_path=lock_path,
                    load_dotenv_file=False,
                    fred_factory=exploding_fred,
                )
            self.assertEqual(rc, 2)
            self.assertFalse(root.exists())
            self.assertFalse(lock_path.exists())
            self.assertIn("fred", err_buf.getvalue().lower())

    def test_n7_corrupt_rounds_file_exits_1_without_asking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mc"
            root.mkdir(parents=True)
            (root / "rounds.jsonl").write_text("{not valid json\n", encoding="utf-8")
            lock_path = Path(tmp) / "run_bot.lock"
            fc_store = ForecastLogStore(root / "forecast_log")
            fake_bot = _FakeBot(fc_store, lambda q, r, s: None)

            def exploding_fred(_key: str) -> Any:
                raise AssertionError("FRED client must not be called when rounds.jsonl is corrupt")

            env_vars = {
                "GEMINI_API_KEY": "g-key",
                "FRED_API_KEY": "f-key",
                "TAVILY_API_KEY": "t-key",
            }
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with (
                patch.dict(os.environ, env_vars, clear=False),
                redirect_stdout(out_buf),
                redirect_stderr(err_buf),
            ):
                rc = cli_main(
                    ["run", "--profile", "agent-free"],
                    root=root,
                    lock_path=lock_path,
                    load_dotenv_file=False,
                    fred_factory=exploding_fred,
                    utc_now=lambda: self.now,
                    bot=fake_bot,  # type: ignore[arg-type]
                )
            self.assertEqual(rc, 1)
            self.assertEqual(fake_bot.asked_ids, [])
            self.assertFalse((root / "results.jsonl").exists())

    def test_money_alarm_daily_quota_and_lock_exit_codes(self) -> None:
        # 1. money_alarm -> exit 1 immediately
        with tempfile.TemporaryDirectory() as tmp:
            store = RoundStore(Path(tmp))
            fc_store = ForecastLogStore(store.root / "forecast_log")
            bot = _FakeBot(
                fc_store,
                lambda q, r, s: _write_fc(
                    s,
                    run_id=r,
                    qid=q.id_of_question,
                    status="ok",
                    prob=0.4,
                    events=[
                        _ev(
                            "agent_finished",
                            {"agent_run": "a1", "ok": True},
                            run_id=r,
                            question_id=q.id_of_question,
                        )
                    ],
                ),
            )
            bot.money_alarms = [{"model": "gemini/gemma-4-31b-it", "usd": 0.01}]
            fred = _ScriptedFred(default_series=self.series_map)
            rc = run_round(
                self.round1,
                book=self.book,
                profile=self.profile,
                store=store,
                limit=12,
                fred=fred,  # type: ignore[arg-type]
                environ={},
                print_line=lambda _: None,
                utc_now=lambda: self.now,
                bot=bot,  # type: ignore[arg-type]
            )
            self.assertEqual(rc, 1)
            self.assertEqual(len(bot.asked_ids), 1)

        # 2. daily_quota on a failed question -> exit 0
        with tempfile.TemporaryDirectory() as tmp:
            store = RoundStore(Path(tmp))
            fc_store = ForecastLogStore(store.root / "forecast_log")
            bot_q = _FakeBot(
                fc_store,
                lambda q, r, s: _write_fc(
                    s,
                    run_id=r,
                    qid=q.id_of_question,
                    status="failed",
                    error="daily quota",
                    llm_calls=[_call("daily_quota")],
                    events=[
                        _ev(
                            "agent_finished",
                            {"agent_run": "a1", "ok": False, "error": "daily quota"},
                            run_id=r,
                            question_id=q.id_of_question,
                        )
                    ],
                ),
            )
            fred = _ScriptedFred(default_series=self.series_map)
            rc_q = run_round(
                self.round1,
                book=self.book,
                profile=self.profile,
                store=store,
                limit=12,
                fred=fred,  # type: ignore[arg-type]
                environ={},
                print_line=lambda _: None,
                utc_now=lambda: self.now,
                bot=bot_q,  # type: ignore[arg-type]
            )
            self.assertEqual(rc_q, 0)
            self.assertEqual(len(bot_q.asked_ids), 1)

        # 3. Lock held -> exit 3
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mc"
            lock_path = Path(tmp) / "run_bot.lock"
            with open(lock_path, "a+", encoding="utf-8") as held:
                fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                env_vars = {
                    "GEMINI_API_KEY": "g-key",
                    "FRED_API_KEY": "f-key",
                    "TAVILY_API_KEY": "t-key",
                }
                err_buf = io.StringIO()
                with (
                    patch.dict(os.environ, env_vars, clear=False),
                    redirect_stderr(err_buf),
                ):
                    rc_lock = cli_main(
                        ["run", "--profile", "agent-free"],
                        root=root,
                        lock_path=lock_path,
                        load_dotenv_file=False,
                    )
            self.assertEqual(rc_lock, 3)


if __name__ == "__main__":
    unittest.main()
