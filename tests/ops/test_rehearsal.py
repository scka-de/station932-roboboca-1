"""Tests for `ops.rehearsal` (repeat_rank A1-A8, read_rounds B1-B6, describe_rounds D1-D8, S1)."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

from forecast_log.records import SCHEMA_VERSION, LogEvent
from forecast_log.releases import Postponed, ReleaseHistory
from ops.rehearsal import (
    RehearsalRound,
    VersionKey,
    describe_rounds,
    given_up,
    read_rounds,
    repeat_rank,
    repeats_done,
    verdict,
)

KEY = VersionKey(
    variant="agent-free-careful", config_hash="cfg111111111", source_hash="1a2b3c4d5e6f"
)


def _ev(
    event: str,
    *,
    run_id: str = "r1",
    at: datetime,
    question_id: int | None = None,
    data: dict[str, Any] | None = None,
) -> LogEvent:
    return LogEvent(
        schema_version=SCHEMA_VERSION,
        event=event,
        run_id=run_id,
        at=at.isoformat(),
        question_id=question_id,
        data={} if data is None else data,
    )


def _run_started(
    run_id: str,
    at: datetime,
    qids: list[Any],
    *,
    key: VersionKey = KEY,
    publish: bool = True,
) -> LogEvent:
    return _ev(
        "run_started",
        run_id=run_id,
        at=at,
        data={
            "publish": publish,
            "variant": key.variant,
            "config_hash": key.config_hash,
            "source_hash": key.source_hash,
            "question_ids": qids,
        },
    )


def _round(
    *,
    started_at: datetime | None = datetime(2026, 12, 28, 9, 7, tzinfo=UTC),
    tries: dict[int, tuple[datetime, ...]] | None = None,
    sent: dict[int, datetime] | None = None,
    first_failed: frozenset[int] = frozenset(),
    nothing_read: frozenset[int] = frozenset(),
    cut_short: frozenset[int] = frozenset(),
    with_price: frozenset[int] = frozenset(),
    postponed: dict[int, Postponed] | None = None,
    withheld: dict[int, datetime] | None = None,
) -> RehearsalRound:
    return RehearsalRound(
        key=KEY,
        started_at=started_at,
        tries={} if tries is None else tries,
        sent={} if sent is None else sent,
        first_failed=first_failed,
        nothing_read=nothing_read,
        cut_short=cut_short,
        with_price=with_price,
        history=ReleaseHistory(
            postponed={} if postponed is None else postponed,
            withheld={} if withheld is None else withheld,
        ),
    )


class TestRepeatRank(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)
        self.old_fc = self.now - timedelta(days=5)

    def test_a1_a2_a3_a4_a5_a6_a7_a8(self) -> None:
        # A1: never tried -> 1001
        self.assertEqual(repeat_rank(1, self.old_fc, _round(), now=self.now), 1001)

        # A2: 1 try at 11:40, failed -> 1000
        r_a2 = _round(tries={1: (datetime(2026, 12, 28, 11, 40, tzinfo=UTC),)})
        self.assertEqual(repeat_rank(1, self.old_fc, r_a2, now=self.now), 1000)

        # A3: 2 tries, second at 00:00 -> 1002; at 00:01 -> None
        r_a3_ok = _round(
            tries={
                1: (
                    datetime(2026, 12, 27, 23, 0, tzinfo=UTC),
                    datetime(2026, 12, 28, 0, 0, tzinfo=UTC),
                )
            }
        )
        self.assertEqual(repeat_rank(1, self.old_fc, r_a3_ok, now=self.now), 1002)

        r_a3_wait = _round(
            tries={
                1: (
                    datetime(2026, 12, 27, 23, 0, tzinfo=UTC),
                    datetime(2026, 12, 28, 0, 1, tzinfo=UTC),
                )
            }
        )
        self.assertIsNone(repeat_rank(1, self.old_fc, r_a3_wait, now=self.now))

        # A4: 3 tries, last one yesterday -> None
        r_a4 = _round(
            tries={
                1: (
                    datetime(2026, 12, 27, 8, 0, tzinfo=UTC),
                    datetime(2026, 12, 27, 9, 0, tzinfo=UTC),
                    datetime(2026, 12, 27, 22, 0, tzinfo=UTC),
                )
            }
        )
        self.assertIsNone(repeat_rank(1, self.old_fc, r_a4, now=self.now))

        # A5: sent at 06:00 -> None; withheld at 06:00 -> None
        t6 = datetime(2026, 12, 28, 6, 0, tzinfo=UTC)
        self.assertIsNone(repeat_rank(1, self.old_fc, _round(sent={1: t6}), now=self.now))
        self.assertIsNone(repeat_rank(1, self.old_fc, _round(withheld={1: t6}), now=self.now))

        # A6: postponed at 11:40 after run started 11:30 (1 try or 3 tries) -> 999
        r_a6_1 = _round(
            tries={1: (datetime(2026, 12, 28, 11, 30, tzinfo=UTC),)},
            postponed={1: Postponed(at=datetime(2026, 12, 28, 11, 40, tzinfo=UTC), price=0.4)},
        )
        self.assertEqual(repeat_rank(1, self.old_fc, r_a6_1, now=self.now), 999)

        r_a6_3 = _round(
            tries={
                1: (
                    datetime(2026, 12, 27, 20, 0, tzinfo=UTC),
                    datetime(2026, 12, 27, 21, 0, tzinfo=UTC),
                    datetime(2026, 12, 28, 11, 30, tzinfo=UTC),
                )
            },
            postponed={1: Postponed(at=datetime(2026, 12, 28, 11, 40, tzinfo=UTC), price=0.4)},
        )
        self.assertEqual(repeat_rank(1, self.old_fc, r_a6_3, now=self.now), 999)

        # A7: postponed 09:40, second run started 09:50 and failed, 2 tries -> None
        r_a7 = _round(
            tries={
                1: (
                    datetime(2026, 12, 28, 9, 30, tzinfo=UTC),
                    datetime(2026, 12, 28, 9, 50, tzinfo=UTC),
                )
            },
            postponed={1: Postponed(at=datetime(2026, 12, 28, 9, 40, tzinfo=UTC), price=0.4)},
        )
        self.assertIsNone(repeat_rank(1, self.old_fc, r_a7, now=self.now))

        # A8: last forecast at 00:01 -> None; at 00:00 -> 1001; unknown -> None
        self.assertIsNone(
            repeat_rank(1, datetime(2026, 12, 28, 0, 1, tzinfo=UTC), _round(), now=self.now)
        )
        self.assertEqual(
            repeat_rank(1, datetime(2026, 12, 28, 0, 0, tzinfo=UTC), _round(), now=self.now),
            1001,
        )
        self.assertIsNone(repeat_rank(1, None, _round(), now=self.now))


class TestReadRounds(unittest.TestCase):
    def test_b1_b2_b3_b4_b5_b6(self) -> None:
        t0 = datetime(2026, 12, 25, 9, 0, tzinfo=UTC)

        # B1 + B2: only matching publishing runs and their events enter the round
        other_src = VersionKey(KEY.variant, KEY.config_hash, "other0000000")
        other_cfg = VersionKey(KEY.variant, "othercfg0000", KEY.source_hash)
        other_var = VersionKey("other-var", KEY.config_hash, KEY.source_hash)
        events = [
            _run_started("r1", t0, [10]),
            _ev("submit_succeeded", run_id="r1", at=t0 + timedelta(minutes=5), question_id=10),
            _ev(
                "run_finished", run_id="r1", at=t0 + timedelta(minutes=6), data={"log_failures": 0}
            ),
            _run_started("r2", t0 + timedelta(minutes=20), [20]),
            _run_started("r_src", t0 + timedelta(minutes=30), [30], key=other_src),
            _ev(
                "submit_succeeded",
                run_id="r_src",
                at=t0 + timedelta(minutes=31),
                question_id=30,
            ),
            _ev(
                "release_decision",
                run_id="r_src",
                at=t0 + timedelta(minutes=32),
                question_id=30,
                data={"publish": True, "action": "withhold", "price": 0.4},
            ),
            _run_started("r_cfg", t0 + timedelta(minutes=40), [40], key=other_cfg),
            _run_started("r_var", t0 + timedelta(minutes=50), [50], key=other_var),
            _run_started("r_dry", t0 + timedelta(minutes=60), [60], publish=False),
        ]
        rounds = read_rounds(events, KEY, now=t0 + timedelta(hours=2))
        self.assertEqual(len(rounds), 1)
        cur = rounds[-1]
        self.assertEqual(set(cur.tries.keys()), {10, 20})
        self.assertEqual(set(cur.sent.keys()), {10})
        self.assertNotIn(30, cur.sent)
        self.assertNotIn(30, cur.history.withheld)

        # B3: bad question_ids, unreadable time, null/unknown key parts, empty question_ids
        bad_events = [
            _run_started("r_bad_q", t0, [None, True, "5", 77]),
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="run_started",
                run_id="r_bad_time",
                at="not-a-time",
                question_id=None,
                data={
                    "publish": True,
                    "variant": KEY.variant,
                    "config_hash": KEY.config_hash,
                    "source_hash": KEY.source_hash,
                    "question_ids": [88],
                },
            ),
            _run_started("r_empty", t0 + timedelta(minutes=1), []),
        ]
        r_b3 = read_rounds(bad_events, KEY, now=t0 + timedelta(hours=1))
        self.assertEqual(len(r_b3), 1)
        self.assertEqual(list(r_b3[0].tries.keys()), [77])

        # Empty question_ids alone starts no round
        r_empty = read_rounds([_run_started("r_e", t0, [])], KEY, now=t0 + timedelta(hours=1))
        self.assertEqual(len(r_empty), 1)
        self.assertIsNone(r_empty[0].started_at)

        # null source_hash or "unknown" config_hash on both sides never matches
        ev_null_src = _ev(
            "run_started",
            run_id="r_ns",
            at=t0,
            data={
                "publish": True,
                "variant": KEY.variant,
                "config_hash": KEY.config_hash,
                "source_hash": None,
                "question_ids": [1],
            },
        )
        self.assertIsNone(
            read_rounds([ev_null_src], VersionKey(KEY.variant, KEY.config_hash, ""), now=t0)[
                0
            ].started_at
        )
        ev_unk_cfg = _run_started(
            "r_uc", t0, [1], key=VersionKey(KEY.variant, "unknown", KEY.source_hash)
        )
        self.assertIsNone(
            read_rounds([ev_unk_cfg], VersionKey(KEY.variant, "unknown", KEY.source_hash), now=t0)[
                0
            ].started_at
        )

        # B4: the first round lasts 24 hours and every later one 72 hours
        start = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
        offsets = (
            timedelta(0),
            timedelta(hours=23, minutes=59),
            timedelta(hours=24),
            timedelta(hours=95, minutes=59),
            timedelta(hours=96),
        )
        r_b4 = read_rounds(
            [_run_started(f"run{i}", start + off, [1]) for i, off in enumerate(offsets)],
            KEY,
            now=start + timedelta(hours=96, minutes=5),
        )
        self.assertEqual([len(r.tries[1]) for r in r_b4], [2, 2, 1])
        self.assertEqual(
            [r.started_at for r in r_b4],
            [start, start + timedelta(hours=24), start + timedelta(hours=96)],
        )

        # B5: no run since the first round ended -> empty current round
        one = [_run_started("a", start, [1])]
        self.assertEqual(len(read_rounds(one, KEY, now=start + timedelta(hours=23, minutes=59))), 1)
        r_b5 = read_rounds(one, KEY, now=start + timedelta(hours=24))
        self.assertEqual(len(r_b5), 2)
        self.assertIsNone(r_b5[-1].started_at)

        # B6: the same for the second round, 72 hours after its own start
        two = [*one, _run_started("b", start + timedelta(hours=24), [1])]
        self.assertEqual(len(read_rounds(two, KEY, now=start + timedelta(hours=95, minutes=59))), 2)
        r_b6 = read_rounds(two, KEY, now=start + timedelta(hours=96))
        self.assertEqual(len(r_b6), 3)
        self.assertIsNone(r_b6[-1].started_at)


class TestRepeatsDone(unittest.TestCase):
    """When a paid version stops repeating questions."""

    def _closed(self, count: int, *, failed: int = 0, day: int = 1) -> RehearsalRound:
        t0 = datetime(2026, 12, day, 9, 0, tzinfo=UTC)
        qids = range(1, count + 1)
        return _round(
            started_at=t0,
            tries=dict.fromkeys(qids, (t0,)),
            sent=dict.fromkeys(qids, t0 + timedelta(minutes=5)),
            first_failed=frozenset(range(1, failed + 1)),
        )

    def test_passed_twice_small_rounds_and_three_rounds(self) -> None:
        current = _round(started_at=None)
        good, small, bad = self._closed(5), self._closed(4, day=2), self._closed(5, failed=4)
        self.assertEqual(repeats_done([good, self._closed(5, day=2), current]), "passed twice")
        self.assertIsNone(repeats_done([good, small, current]))
        self.assertIsNone(repeats_done([bad, bad, current]))
        self.assertEqual(repeats_done([bad, bad, bad, current]), "three rounds done")
        # The current round never counts, however good it is
        self.assertIsNone(repeats_done([good, self._closed(5, day=2)]))
        self.assertIsNone(repeats_done([]))

    def test_report_names_the_reason_in_both_forms(self) -> None:
        now = datetime(2026, 12, 9, 9, 0, tzinfo=UTC)
        line = "  repeats are off: passed twice"
        for rounds in ([self._closed(5)], [self._closed(5), _round(started_at=None)]):
            with_reason = describe_rounds([1], rounds, now=now, repeats_off="passed twice")
            self.assertEqual(with_reason[-1], line)
            self.assertEqual(describe_rounds([1], rounds, now=now), with_reason[:-1])

    def test_answer_forced_by_money_counts_as_cut_short(self) -> None:
        t0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
        events = [
            _run_started("r1", t0, [1]),
            _ev(
                "agent_finished",
                at=t0 + timedelta(minutes=5),
                question_id=1,
                data={"forced_by": "money"},
            ),
            _ev("submit_succeeded", at=t0 + timedelta(minutes=6), question_id=1),
        ]
        self.assertEqual(
            read_rounds(events, KEY, now=t0 + timedelta(hours=1))[0].cut_short, frozenset({1})
        )


class TestDescribeRounds(unittest.TestCase):
    def test_d1_exact_eight_lines_example(self) -> None:
        t_cur = datetime(2026, 12, 28, 9, 7, tzinfo=UTC)
        now = t_cur + timedelta(hours=4)

        # Earlier round 1: 2026-12-22 NOT PASSED (10) -> 2 late
        t_e1 = datetime(2026, 12, 22, 9, 0, tzinfo=UTC)
        e1 = _round(
            started_at=t_e1,
            tries=dict.fromkeys(range(1, 11), (t_e1,)),
            sent={
                **dict.fromkeys(range(1, 9), t_e1 + timedelta(minutes=10)),
                9: t_e1 + timedelta(hours=4),
                10: t_e1 + timedelta(hours=5),
            },
        )
        # Earlier round 2: 2026-12-25 PASSED (10)
        t_e2 = datetime(2026, 12, 25, 9, 0, tzinfo=UTC)
        e2 = _round(
            started_at=t_e2,
            tries=dict.fromkeys(range(1, 11), (t_e2,)),
            sent=dict.fromkeys(range(1, 11), t_e2 + timedelta(minutes=10)),
        )

        # Current round: 10 questions: 6 sent (incl 45708 cut short, 46451 first try failed),
        # 1 withheld, 1 given up (43326, late & first try failed), 2 to go, 1 with a price
        qids = [1, 2, 3, 4, 45708, 46451, 7, 43326, 9, 10]
        cur = _round(
            started_at=t_cur,
            tries={
                1: (t_cur,),
                2: (t_cur,),
                3: (t_cur,),
                4: (t_cur,),
                45708: (t_cur,),
                46451: (t_cur, t_cur + timedelta(minutes=30)),
                7: (t_cur,),
                43326: (t_cur, t_cur + timedelta(minutes=20), t_cur + timedelta(minutes=40)),
            },
            sent={
                1: t_cur + timedelta(minutes=5),
                2: t_cur + timedelta(minutes=10),
                3: t_cur + timedelta(minutes=15),
                4: t_cur + timedelta(minutes=20),
                45708: t_cur + timedelta(minutes=25),
                46451: t_cur + timedelta(minutes=45),
            },
            withheld={7: t_cur + timedelta(minutes=12)},
            first_failed=frozenset({43326, 46451}),
            nothing_read=frozenset(),
            cut_short=frozenset({45708}),
            with_price=frozenset({7}),
        )

        lines = describe_rounds(qids, [e1, e2, cur], now=now)
        expected = [
            "REHEARSAL agent-free-careful, version 1a2b3c4d5e6f, round since 2026-12-28 09:07 UTC",
            "  sent 6, withheld 1, given up 1 (43326), to go 2; with a price 1",
            "  late: 1 (43326), limit 1",
            "  first try failed: 2 (43326, 46451), limit 3",
            "  nothing read: 0, limit 1",
            "  cut short: 1 (45708), no limit",
            "  round: running",
            "  earlier rounds of this version: 2026-12-25 PASSED (10), 2026-12-22 NOT PASSED (10)",
        ]
        self.assertEqual(lines, expected)

    def test_d2_d3_d4_d5_d5b_d6_d7_d8(self) -> None:
        t0 = datetime(2026, 12, 28, 9, 0, tzinfo=UTC)

        # D2: sent 3h 0m -> not late; 3h 1m -> late
        r_d2 = _round(
            started_at=t0,
            tries={1: (t0,), 2: (t0,)},
            sent={1: t0 + timedelta(hours=3), 2: t0 + timedelta(hours=3, minutes=1)},
        )
        lines_d2 = describe_rounds([1, 2], [r_d2], now=t0 + timedelta(hours=4))
        self.assertIn("  late: 1 (2), limit 1", lines_d2)

        # D3: 4 first tries failed, 3 to go -> NOT PASSED
        r_d3 = _round(
            started_at=t0,
            tries=dict.fromkeys(range(1, 5), (t0,)),
            sent={1: t0 + timedelta(minutes=5)},
            first_failed=frozenset({1, 2, 3, 4}),
        )
        self.assertEqual(
            verdict([1, 2, 3, 4, 5, 6, 7], r_d3, now=t0 + timedelta(hours=1)), "NOT PASSED"
        )

        # D4: nothing to go, first try postponed and sent in second -> PASSED, not first_failed
        evs_d4 = [
            _run_started("r1", t0, [1]),
            _ev(
                "release_decision",
                run_id="r1",
                at=t0 + timedelta(minutes=5),
                question_id=1,
                data={"publish": True, "action": "postpone", "price": 0.4},
            ),
            _ev(
                "run_finished", run_id="r1", at=t0 + timedelta(minutes=6), data={"log_failures": 0}
            ),
            _run_started("r2", t0 + timedelta(minutes=20), [1]),
            _ev("submit_succeeded", run_id="r2", at=t0 + timedelta(minutes=25), question_id=1),
            _ev(
                "run_finished", run_id="r2", at=t0 + timedelta(minutes=26), data={"log_failures": 0}
            ),
        ]
        r_d4 = read_rounds(evs_d4, KEY, now=t0 + timedelta(hours=1))[-1]
        self.assertEqual(r_d4.first_failed, frozenset())
        self.assertEqual(r_d4.with_price, frozenset({1}))
        self.assertEqual(verdict([1], r_d4, now=t0 + timedelta(hours=1)), "PASSED")

        # D5 + D5b: evidence_by none vs auto; forced_by ask_timeout vs steps vs null
        evs_d5 = [
            _run_started("r1", t0, [1, 2, 3]),
            _ev("submit_succeeded", run_id="r1", at=t0 + timedelta(minutes=5), question_id=1),
            _ev(
                "agent_finished",
                run_id="r1",
                at=t0 + timedelta(minutes=4),
                question_id=1,
                data={"evidence_by": "none", "forced_by": "ask_timeout"},
            ),
            _ev("submit_succeeded", run_id="r1", at=t0 + timedelta(minutes=10), question_id=2),
            _ev(
                "agent_finished",
                run_id="r1",
                at=t0 + timedelta(minutes=9),
                question_id=2,
                data={"evidence_by": "auto", "forced_by": "steps"},
            ),
            _ev("submit_succeeded", run_id="r1", at=t0 + timedelta(minutes=15), question_id=3),
            _ev(
                "agent_finished",
                run_id="r1",
                at=t0 + timedelta(minutes=14),
                question_id=3,
                data={"evidence_by": "model", "forced_by": None},
            ),
        ]
        r_d5 = read_rounds(evs_d5, KEY, now=t0 + timedelta(hours=1))[-1]
        self.assertEqual(r_d5.nothing_read, frozenset({1}))
        self.assertEqual(r_d5.cut_short, frozenset({1}))

        # D6: earlier rounds: 2 late -> NOT PASSED; 9 sent + 1 failed once never retried -> NOT PASSED
        e_late = _round(
            started_at=t0 - timedelta(days=6),
            tries={1: (t0 - timedelta(days=6),), 2: (t0 - timedelta(days=6),)},
            sent={
                1: t0 - timedelta(days=6) + timedelta(hours=4),
                2: t0 - timedelta(days=6) + timedelta(hours=5),
            },
        )
        t_e2 = t0 - timedelta(days=3)
        e_incomplete = _round(
            started_at=t_e2,
            tries=dict.fromkeys(range(1, 11), (t_e2,)),
            sent=dict.fromkeys(range(1, 10), t_e2 + timedelta(minutes=10)),
            first_failed=frozenset({10}),
        )
        cur_empty = _round(started_at=None)
        lines_d6 = describe_rounds(
            list(range(1, 11)), [e_late, e_incomplete, cur_empty], unknown_time=[45708], now=t0
        )
        # D7: empty round text + unknown_time line + D6 earlier verdicts
        self.assertEqual(
            lines_d6,
            [
                "REHEARSAL agent-free-careful, version 1a2b3c4d5e6f, no round running",
                "  to go 10, waiting for questions whose last forecast is less than 12 hours old",
                "  earlier rounds of this version: 2026-12-25 NOT PASSED (10), 2026-12-22 NOT PASSED (2)",
                "  skipped, time of our last forecast unknown: 1 (45708)",
            ],
        )

        # D8: given_up: 3 tries with last postponed -> empty; then 4th try that failed -> the id
        r_d8a = _round(
            started_at=t0,
            tries={1: (t0, t0 + timedelta(minutes=20), t0 + timedelta(hours=13))},
            postponed={1: Postponed(at=t0 + timedelta(hours=13, minutes=5), price=0.4)},
        )
        self.assertEqual(given_up([1], r_d8a), ())

        r_d8b = _round(
            started_at=t0,
            tries={
                1: (
                    t0,
                    t0 + timedelta(minutes=20),
                    t0 + timedelta(hours=13),
                    t0 + timedelta(hours=13, minutes=20),
                )
            },
            postponed={1: Postponed(at=t0 + timedelta(hours=13, minutes=5), price=0.4)},
        )
        self.assertEqual(given_up([1], r_d8b), (1,))


class TestLogIdentityMatchesRunStarted(unittest.TestCase):
    def test_s1_log_identity_matches_run_started_for_agent_and_template(self) -> None:
        from dataclasses import replace

        from bot_runtime.agent_bot import build_agent_bot
        from bot_runtime.bot import build_bot
        from bot_runtime.profiles import load_profiles
        from forecast_log import ForecastLogStore

        repo_root = Path(__file__).resolve().parents[2]
        book = load_profiles(repo_root / "bot_profiles.toml")

        for profile_name in ("agent-free-careful", "baseline-noresearch"):
            with self.subTest(profile=profile_name), tempfile.TemporaryDirectory() as tmp:
                store = ForecastLogStore(Path(tmp))
                prof = book.profiles[profile_name]
                if prof.engine == "agent":
                    fast_prof = replace(
                        prof,
                        forecast=tuple(replace(lnk, min_interval_s=0.0) for lnk in prof.forecast),
                    )
                    bot = build_agent_bot(
                        profile=fast_prof,
                        run_metadata={"name": fast_prof.name},
                        publish=False,
                        reforecast=False,
                        max_questions=1,
                        store=store,
                        run_label="test_questions",
                        make_toolbox=lambda: None,  # type: ignore[arg-type, return-value]
                    )
                else:
                    bot = build_bot(
                        profile=prof,
                        run_metadata={"name": prof.name},
                        publish=False,
                        reforecast=False,
                        max_questions=1,
                        store=store,
                        run_label="test_questions",
                    )

                expected_cfg, expected_src = bot.log_identity()
                self.assertNotEqual(expected_cfg, "unknown")
                self.assertIsNotNone(expected_src)

                with patch.object(
                    bot, "_run_individual_question", side_effect=AssertionError("none")
                ):
                    asyncio.run(bot.forecast_questions([], return_exceptions=True))

                started = next(e for e in store.read_events().records if e.event == "run_started")
                self.assertEqual(started.data["config_hash"], expected_cfg)
                self.assertEqual(started.data["source_hash"], expected_src)
                self.assertEqual(started.data["variant"], prof.name)


class _FakeHttpResponse:
    def __init__(self, status_code: int = 200, payload: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._payload = {} if payload is None else payload
        self.text = ""
        self.ok = 200 <= status_code < 300
        self.reason = "OK" if self.ok else "ERR"

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if not self.ok:
            raise RuntimeError(f"HTTP {self.status_code}")


class TestRehearsalWholePath(unittest.TestCase):
    """Whole-path rehearsal tests W1-W13 with fake models, tools, client, and clock."""

    def setUp(self) -> None:
        import socket

        def _block(*_a: object, **_k: object) -> None:
            raise AssertionError("Network blocked in tests")

        for target in (
            patch.object(socket.socket, "connect", _block),
            patch.object(socket.socket, "connect_ex", _block),
            patch(
                "forecasting_tools.helpers.metaculus_client.MetaculusClient._sleep_between_requests",
                return_value=None,
            ),
        ):
            target.start()
            self.addCleanup(target.stop)

        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.tmp = Path(self._tmpdir.name)
        self.now = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)

        from tests.bot_runtime.test_profiles import write_profiles_with_default

        self.profiles_path = write_profiles_with_default(
            self.tmp / "careful_profiles.toml", "agent-free-careful", fast=True
        )
        self.testing_target = self.tmp / "testing_target.toml"
        self.testing_target.write_text(
            'tournaments = ["bot-testing-area"]\nminibench_allowed = false\n',
            encoding="utf-8",
        )
        self.gh_env = {
            "METACULUS_TOKEN": "tok-rehearsal-12345678",
            "GEMINI_API_KEY": "gem-rehearsal-12345678",
            "FRED_API_KEY": "fred-rehearsal-12345678",
            "TAVILY_API_KEY": "tav-rehearsal-12345678",
            "GITHUB_ACTIONS": "true",
        }

    def _make_q(
        self,
        qid: int,
        *,
        now: datetime | None = None,
        minutes_left: float = 240.0,
        answered_at: datetime | None = None,
        slugs: list[str] | None = None,
        projects: Any = "DEFAULT",
    ) -> Any:
        from forecasting_tools.data_models.questions import BinaryQuestion

        ref = self.now if now is None else now
        slug_list = ["bot-testing-area"] if slugs is None else list(slugs)
        if projects == "DEFAULT":
            proj_obj: Any = {"tournament": [{"slug": s} for s in slug_list]}
        else:
            proj_obj = projects

        if answered_at is not None:
            ts = answered_at.timestamp()
            my_fc: dict[str, Any] = {
                "history": [{"start_time": ts}],
                "latest": {"start_time": ts},
            }
            already = True
        else:
            my_fc = {"history": [], "latest": None}
            already = False

        return BinaryQuestion(
            question_text=f"Will event {qid} happen?",
            id_of_question=qid,
            id_of_post=qid + 10000,
            page_url=f"https://www.metaculus.com/questions/{qid + 10000}",
            open_time=ref - timedelta(days=5),
            close_time=ref + timedelta(minutes=minutes_left),
            tournament_slugs=slug_list,
            already_forecasted=already,
            api_json={
                "id": qid + 10000,
                "projects": proj_obj,
                "question": {"id": qid, "my_forecasts": my_fc},
            },
        )

    @staticmethod
    def _near_replies(prob: float = 0.50, *, day: str = "2027-01-10") -> list[str]:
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
                            "date": day,
                            "same_question": True,
                        },
                        "probability": prob,
                        "reasoning": reasoning,
                    },
                }
            ),
        ]

    @staticmethod
    def _far_replies(prob: float = 0.70, *, day: str = "2027-01-10") -> list[str]:
        import json

        reasoning = (
            "Polymarket currently prices this exact question at 40% based on the search result, "
            "and after reviewing the base rate and evidence I assign my probability."
        )
        fin = json.dumps(
            {
                "tool": "finish",
                "args": {
                    "class": "ELECT",
                    "start": {
                        "kind": "price",
                        "value": 0.40,
                        "source": "Polymarket",
                        "date": day,
                        "same_question": True,
                    },
                    "probability": prob,
                    "reasoning": reasoning,
                },
            }
        )
        return [
            json.dumps({"tool": "web_search", "args": {"query": "polymarket price"}}),
            fin,
            fin,
        ]

    def _run_cli(
        self,
        *,
        log_dir: Path,
        questions_by_slug: dict[str, list[Any]],
        replies: list[str],
        now: datetime,
        target_path: Path | None = None,
        argv: list[str] | None = None,
        env: dict[str, str] | None = None,
        source_hash: str | None = "aaaa11112222",
        fail_model: bool = False,
    ) -> tuple[int, str, str, list[tuple[str, str]], int]:
        import io
        import os
        from contextlib import redirect_stderr, redirect_stdout

        import run_bot
        from agent.search import SearchHit, TavilySearch
        from forecast_log.recorder import ForecastLogMixin
        from tests.bot_runtime.test_resilient_llm import _make_response

        it = iter(replies)
        llm_calls = {"n": 0}
        http_posts: list[tuple[str, str]] = []

        async def _fake_acompletion(*_a: object, **_k: object) -> object:
            llm_calls["n"] += 1
            if fail_model:
                raise RuntimeError("forced failure")
            return _make_response(next(it))

        def _fake_request(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            if method.upper() == "POST":
                http_posts.append((method.upper(), url))
                return _FakeHttpResponse(201, {})
            return _FakeHttpResponse(200, {"id": 99, "results": []})

        def _fake_search(
            _self: object, _query: str, *, recent_days: int | None = None
        ) -> list[SearchHit]:
            return [
                SearchHit(
                    title="Market",
                    url="https://example.org/m",
                    published=now.date().isoformat(),
                    snippet="Polymarket shows 40% for this question.",
                )
            ]

        def _fake_fetch(_self: object, slug: str) -> list[Any]:
            return list(questions_by_slug[slug])

        def _fake_code_id(
            _self: object, _run_id: str | None = None
        ) -> tuple[str | None, bool | None, str | None, dict[str, str]]:
            return ("deadbeef", False, source_hash, {})

        run_argv = (
            ["--mode", "tournament", "--publish", "--limit", "2", "--log-dir", str(log_dir)]
            if argv is None
            else [*argv, "--log-dir", str(log_dir)]
        )
        out, err = io.StringIO(), io.StringIO()
        from bot_runtime.bot import MemberGuardMixin

        with (
            patch.dict(os.environ, self.gh_env if env is None else env, clear=True),
            patch(
                "forecasting_tools.ai_models.general_llm.acompletion",
                side_effect=_fake_acompletion,
            ),
            patch.object(TavilySearch, "search", _fake_search),
            patch(
                "forecasting_tools.helpers.metaculus_client.MetaculusClient.get_all_open_questions_from_tournament",
                _fake_fetch,
            ),
            patch.object(ForecastLogMixin, "_compute_code_identity", _fake_code_id),
            patch.object(MemberGuardMixin, "_get_utc_now", lambda _self: now),
            patch("forecast_log.recorder._utc_now_iso", lambda: now.isoformat()),
            patch("requests.api.request", side_effect=_fake_request),
            patch("run_bot.datetime") as dt_run,
            patch("bot_runtime.agent_bot.datetime") as dt_ag,
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            for mock_dt in (dt_run, dt_ag):
                mock_dt.now.return_value = now
            code = run_bot.main(
                run_argv,
                profiles_path=self.profiles_path,
                target_path=self.testing_target if target_path is None else target_path,
                lock_path=self.tmp / "rehearsal.lock",
                load_dotenv_file=False,
                heartbeat_interval_s=3600.0,
            )
        return code, out.getvalue(), err.getvalue(), http_posts, llm_calls["n"]

    def test_w1_w2_w3_order_completion_and_new_version_repeat(self) -> None:
        from forecast_log import ForecastLogStore

        log_dir = self.tmp / "log_w123"
        old_fc = self.now - timedelta(days=2)

        # W1: 1 new (q1, closes in 5h) and 2 answered (q2 closes in 3h, q3 closes in 4h), limit 2
        q1 = self._make_q(101, minutes_left=300)
        q2 = self._make_q(102, minutes_left=180, answered_at=old_fc)
        q3 = self._make_q(103, minutes_left=240, answered_at=old_fc)
        rc1, out1, _, posts1, _ = self._run_cli(
            log_dir=log_dir,
            questions_by_slug={"bot-testing-area": [q3, q2, q1]},
            replies=self._near_replies() + self._near_replies(),
            now=self.now,
        )
        self.assertEqual(rc1, 0, out1)
        self.assertEqual(len(posts1), 4)
        self.assertIn("REHEARSAL agent-free-careful, version aaaa11112222", out1)

        store = ForecastLogStore(log_dir)
        started1 = [e for e in store.read_events().records if e.event == "run_started"][-1]
        self.assertEqual(started1.data["question_ids"], [101, 102])
        self.assertEqual(started1.data["deferred_question_ids"], [103])
        recs1 = {r.question_id: r for r in store.read_forecasts().records}
        self.assertIs(recs1[102].already_forecasted, True)
        self.assertIs(recs1[101].already_forecasted, False)

        # W2a: next cycle 20m later -> q3 sent
        t2 = self.now + timedelta(minutes=20)
        q1_a = self._make_q(101, now=t2, minutes_left=280, answered_at=self.now)
        q2_a = self._make_q(102, now=t2, minutes_left=160, answered_at=self.now)
        q3_a = self._make_q(103, now=t2, minutes_left=220, answered_at=old_fc)
        rc2, out2, _, posts2, _ = self._run_cli(
            log_dir=log_dir,
            questions_by_slug={"bot-testing-area": [q1_a, q2_a, q3_a]},
            replies=self._near_replies(),
            now=t2,
        )
        self.assertEqual(rc2, 0, out2)
        self.assertEqual(len(posts2), 2)
        started2 = [e for e in store.read_events().records if e.event == "run_started"][-1]
        self.assertEqual(started2.data["question_ids"], [103])

        # W2b: one more cycle -> nothing sent, zero model calls, exit 0
        t3 = self.now + timedelta(minutes=40)
        qs_done = [
            self._make_q(101, now=t3, minutes_left=260, answered_at=self.now),
            self._make_q(102, now=t3, minutes_left=140, answered_at=self.now),
            self._make_q(103, now=t3, minutes_left=200, answered_at=t2),
        ]
        rc3, out3, _, posts3, calls3 = self._run_cli(
            log_dir=log_dir,
            questions_by_slug={"bot-testing-area": qs_done},
            replies=[],
            now=t3,
        )
        self.assertEqual(rc3, 0, out3)
        self.assertEqual(posts3, [])
        self.assertEqual(calls3, 0)

        # W3: new source_hash 13 hours later -> all 3 repeated
        t4 = t2 + timedelta(hours=13)
        day4 = t4.date().isoformat()
        qs_new_ver = [
            self._make_q(101, now=t4, minutes_left=300, answered_at=self.now),
            self._make_q(102, now=t4, minutes_left=310, answered_at=self.now),
            self._make_q(103, now=t4, minutes_left=320, answered_at=t2),
        ]
        rc4, out4, _, posts4, _ = self._run_cli(
            log_dir=log_dir,
            questions_by_slug={"bot-testing-area": qs_new_ver},
            replies=self._near_replies(day=day4) * 3,
            now=t4,
            argv=["--mode", "tournament", "--publish", "--limit", "5"],
            source_hash="bbbb22223333",
        )
        self.assertEqual(rc4, 0, out4)
        self.assertEqual(len(posts4), 6)
        started4 = [e for e in store.read_events().records if e.event == "run_started"][-1]
        self.assertEqual(started4.data["question_ids"], [101, 102, 103])

    def test_w4_w5_w11_w13_guards_prevent_repetition(self) -> None:
        from forecasting_tools.data_models.questions import ConditionalQuestion

        old_fc = self.now - timedelta(days=2)

        # W4: target lists testing area + season -> neither touched, no REHEARSAL
        two_target = self.tmp / "two_target.toml"
        two_target.write_text(
            'tournaments = ["bot-testing-area", "spring-futureeval-2027"]\n'
            "minibench_allowed = false\n",
            encoding="utf-8",
        )
        rc4, out4, _, posts4, calls4 = self._run_cli(
            log_dir=self.tmp / "log_w4",
            questions_by_slug={
                "bot-testing-area": [self._make_q(201, answered_at=old_fc)],
                "spring-futureeval-2027": [
                    self._make_q(202, answered_at=old_fc, slugs=["spring-futureeval-2027"])
                ],
            },
            replies=[],
            now=self.now,
            target_path=two_target,
        )
        self.assertEqual(rc4, 0)
        self.assertEqual(posts4, [])
        self.assertEqual(calls4, 0)
        self.assertNotIn("REHEARSAL", out4)

        # W5: minibench label, unreadable projects, conditional -> none repeated
        q_mb = self._make_q(211, answered_at=old_fc, slugs=["bot-testing-area", "minibench"])
        q_unr = self._make_q(212, answered_at=old_fc, projects=None)
        q_p = self._make_q(213)
        q_c = self._make_q(214)
        q_y = self._make_q(215)
        q_n = self._make_q(216)
        q_cond = ConditionalQuestion(
            question_text="Cond?",
            id_of_question=217,
            id_of_post=10217,
            page_url="https://www.metaculus.com/questions/10217",
            parent=q_p,
            child=q_c,
            question_yes=q_y,
            question_no=q_n,
            tournament_slugs=["bot-testing-area"],
            already_forecasted=True,
            api_json={
                "id": 10217,
                "projects": {"tournament": [{"slug": "bot-testing-area"}]},
                "question": {
                    "id": 217,
                    "my_forecasts": {
                        "history": [{"start_time": old_fc.timestamp()}],
                        "latest": {"start_time": old_fc.timestamp()},
                    },
                },
            },
        )
        rc5, _, _, posts5, calls5 = self._run_cli(
            log_dir=self.tmp / "log_w5",
            questions_by_slug={"bot-testing-area": [q_mb, q_unr, q_cond]},
            replies=[],
            now=self.now,
        )
        self.assertEqual(rc5, 0)
        self.assertEqual(posts5, [])
        self.assertEqual(calls5, 0)

        # W11a: --mode test_questions --publish -> nothing repeated
        rc11a, out11a, _, posts11a, calls11a = self._run_cli(
            log_dir=self.tmp / "log_w11a",
            questions_by_slug={"bot-testing-area": [self._make_q(221, answered_at=old_fc)]},
            replies=[],
            now=self.now,
            argv=["--mode", "test_questions", "--publish", "--limit", "2"],
        )
        self.assertEqual(rc11a, 0)
        self.assertEqual(posts11a, [])
        self.assertEqual(calls11a, 0)
        self.assertNotIn("REHEARSAL", out11a)

        # W11b: --mode tournament --publish without GITHUB_ACTIONS -> nothing repeated
        no_gh = {k: v for k, v in self.gh_env.items() if k != "GITHUB_ACTIONS"}
        rc11b, out11b, _, posts11b, calls11b = self._run_cli(
            log_dir=self.tmp / "log_w11b",
            questions_by_slug={"bot-testing-area": [self._make_q(222, answered_at=old_fc)]},
            replies=[],
            now=self.now,
            env=no_gh,
        )
        self.assertEqual(rc11b, 0)
        self.assertEqual(posts11b, [])
        self.assertEqual(calls11b, 0)
        self.assertNotIn("REHEARSAL", out11b)

        # W13: lost log (no events), last forecast 20 min old -> not repeated
        rc13, _, _, posts13, calls13 = self._run_cli(
            log_dir=self.tmp / "log_w13",
            questions_by_slug={
                "bot-testing-area": [
                    self._make_q(231, answered_at=self.now - timedelta(minutes=20))
                ]
            },
            replies=[],
            now=self.now,
        )
        self.assertEqual(rc13, 0)
        self.assertEqual(posts13, [])
        self.assertEqual(calls13, 0)

    def test_w6_w7_w8_w9_w10_w12_retries_withholding_errors_and_second_lock(self) -> None:
        from bot_runtime.agent_bot import build_agent_bot
        from bot_runtime.posting import PendingComments
        from bot_runtime.profiles import load_profiles
        from forecast_log import ForecastLogStore
        from forecast_log.records import SCHEMA_VERSION, LogEvent

        old_fc = self.now - timedelta(days=2)

        # W6: fails cycle 1, cycle 2 (+20m), cycle 3 (+12h20m -> rehearsal_given_up), cycle 4 (not selected)
        log_w6 = self.tmp / "log_w6"
        store_w6 = ForecastLogStore(log_w6)
        t_c1 = self.now
        t_c2 = self.now + timedelta(minutes=20)
        t_c3 = t_c2 + timedelta(hours=12)
        t_c4 = t_c3 + timedelta(minutes=20)
        for t_cur, expect_give_up, expect_calls in (
            (t_c1, 0, True),
            (t_c2, 0, True),
            (t_c3, 1, True),
            (t_c4, 1, False),
        ):
            rc, _, _, _, calls = self._run_cli(
                log_dir=log_w6,
                questions_by_slug={
                    "bot-testing-area": [
                        self._make_q(301, now=t_cur, minutes_left=600, answered_at=old_fc)
                    ]
                },
                replies=[],
                now=t_cur,
                fail_model=True,
            )
            if expect_calls:
                self.assertEqual(rc, 1)
                self.assertGreater(calls, 0)
            else:
                self.assertEqual(rc, 0)
                self.assertEqual(calls, 0)
            gu_evs = [e for e in store_w6.read_events().records if e.event == "rehearsal_given_up"]
            self.assertEqual(len(gu_evs), expect_give_up)
            if expect_give_up:
                self.assertEqual(gu_evs[0].data["question_ids"], [301])

        # W7: withheld in older version; new version tries again as try 1
        log_w7 = self.tmp / "log_w7"
        store_w7 = ForecastLogStore(log_w7)
        store_w7.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="run_started",
                run_id="old-r1",
                at=(self.now - timedelta(hours=2)).isoformat(),
                question_id=None,
                data={
                    "publish": True,
                    "variant": "agent-free-careful",
                    "config_hash": "oldcfg111111",
                    "source_hash": "oldsrc111111",
                    "question_ids": [311],
                },
            )
        )
        store_w7.append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="release_decision",
                run_id="old-r1",
                at=(self.now - timedelta(hours=1, minutes=50)).isoformat(),
                question_id=311,
                data={"publish": True, "action": "withhold", "reason": "price_far", "price": 0.4},
            )
        )
        rc7, _, _, posts7, _ = self._run_cli(
            log_dir=log_w7,
            questions_by_slug={
                "bot-testing-area": [self._make_q(311, minutes_left=140, answered_at=old_fc)]
            },
            replies=self._far_replies(0.70),
            now=self.now,
            source_hash="newsrc222222",
        )
        self.assertEqual(rc7, 0)
        self.assertEqual(posts7, [])
        rel7 = [
            e
            for e in store_w7.read_events().records
            if e.event == "release_decision" and e.run_id != "old-r1"
        ]
        self.assertEqual(len(rel7), 1)
        self.assertEqual(rel7[0].data["try"], 1)
        self.assertEqual(rel7[0].data["action"], "postpone")

        # W8: postponed goes first among repeated ones, as try 2
        t_w8 = self.now + timedelta(minutes=20)
        q_post = self._make_q(311, now=t_w8, minutes_left=400, answered_at=old_fc)
        q_other = self._make_q(312, now=t_w8, minutes_left=180, answered_at=old_fc)
        rc8, _, _, posts8, _ = self._run_cli(
            log_dir=log_w7,
            questions_by_slug={"bot-testing-area": [q_other, q_post]},
            replies=self._far_replies(0.70),
            now=t_w8,
            argv=["--mode", "tournament", "--publish", "--limit", "1"],
            source_hash="newsrc222222",
        )
        self.assertEqual(rc8, 0)
        self.assertEqual(posts8, [])
        rel8 = [
            e
            for e in store_w7.read_events().records
            if e.event == "release_decision" and e.run_id != "old-r1"
        ]
        self.assertEqual(len(rel8), 2)
        self.assertEqual(rel8[-1].question_id, 311)
        self.assertEqual(rel8[-1].data["try"], 2)
        self.assertEqual(rel8[-1].data["action"], "withhold")

        # W9a: read_rounds raises -> warning, no repetition, whole history stays, new questions work
        log_w9a = self.tmp / "log_w9a"
        q_ans9 = self._make_q(321, answered_at=old_fc)
        q_new9 = self._make_q(322)
        with patch("ops.rehearsal.read_rounds", side_effect=RuntimeError("corrupt rounds")):
            rc9a, _, err9a, posts9a, _ = self._run_cli(
                log_dir=log_w9a,
                questions_by_slug={"bot-testing-area": [q_ans9, q_new9]},
                replies=self._near_replies(),
                now=self.now,
            )
        self.assertEqual(rc9a, 0)
        self.assertIn("Rehearsal is off for this run (RuntimeError)", err9a)
        self.assertEqual(len(posts9a), 2)
        recs9a = ForecastLogStore(log_w9a).read_forecasts().records
        self.assertEqual([r.question_id for r in recs9a], [322])

        # W9b: source_hash is None -> warning, no repetition, new questions work
        log_w9b = self.tmp / "log_w9b"
        rc9b, _, err9b, posts9b, _ = self._run_cli(
            log_dir=log_w9b,
            questions_by_slug={"bot-testing-area": [q_ans9, q_new9]},
            replies=self._near_replies(),
            now=self.now,
            source_hash=None,
        )
        self.assertEqual(rc9b, 0)
        self.assertIn("Rehearsal is off for this run", err9b)
        self.assertEqual(len(posts9b), 2)
        self.assertEqual(
            [r.question_id for r in ForecastLogStore(log_w9b).read_forecasts().records], [322]
        )

        # W10: second lock refuses answered season copy, allows answered testing-area copy
        from types import SimpleNamespace

        from agent.search import SearchHit
        from agent.tools import build_toolbox
        from agent.web import Page
        from tests.bot_runtime.test_resilient_llm import _make_response

        book = load_profiles(self.profiles_path)
        prof = book.profiles["agent-free-careful"]
        store_10 = ForecastLogStore(self.tmp / "log_w10")

        def _tb_factory() -> Any:
            assert prof.limits is not None
            return build_toolbox(
                prof.tools,
                prof.limits,
                read_page=lambda u: Page(
                    url=u, text="Polymarket 40%.", truncated=False, attempts=1
                ),
                search=lambda q, *, recent_days=None: [
                    SearchHit(
                        title="M",
                        url="https://example.org/m",
                        published="2027-01-10",
                        snippet="Polymarket 40%.",
                    )
                ],
                fred=SimpleNamespace(search=lambda _t: [], series=lambda _s: None),  # type: ignore[arg-type]
            )

        bot_10 = build_agent_bot(
            profile=prof,
            run_metadata={"name": prof.name},
            publish=True,
            reforecast=False,
            max_questions=None,
            store=store_10,
            run_label="tournament",
            make_toolbox=_tb_factory,
            utc_now=lambda: self.now,
        )
        bot_10.configure_publishing(
            tournaments=("spring-futureeval-2027", "bot-testing-area"),
            minibench_allowed=False,
            pending=PendingComments(self.tmp / "log_w10"),
        )
        q_season_copy = self._make_q(
            331, answered_at=old_fc, slugs=["spring-futureeval-2027"]
        ).model_copy(update={"already_forecasted": False})
        q_test_copy = self._make_q(332, answered_at=old_fc).model_copy(
            update={"already_forecasted": False}
        )
        posts10: list[str] = []
        replies10 = iter(self._near_replies())

        async def _fake10(*_a: object, **_k: object) -> object:
            return _make_response(next(replies10))

        def _req10(method: str, url: str, **_k: object) -> _FakeHttpResponse:
            posts10.append(url)
            return _FakeHttpResponse(201, {})

        with (
            patch("forecasting_tools.ai_models.general_llm.acompletion", side_effect=_fake10),
            patch("requests.api.request", side_effect=_req10),
        ):
            res_season = asyncio.run(
                bot_10.forecast_questions([q_season_copy], return_exceptions=True)
            )
            self.assertIsInstance(res_season[0], BaseException)
            self.assertIn("PublishNotAllowed", str(res_season[0]))
            self.assertIn("Question 331 already has our forecast", str(res_season[0]))
            self.assertEqual(posts10, [])

            res_test = asyncio.run(bot_10.forecast_questions([q_test_copy], return_exceptions=True))
            self.assertNotIsInstance(res_test[0], BaseException)
            self.assertEqual(len(posts10), 2)

        # W12: 2 withheld by another version 5h ago -> withheld on try 2; with 3 -> sent, limit_reached
        for n_prev, expect_action, expect_reason, expect_posts in (
            (2, "withhold", "price_far", 0),
            (3, "send", "limit_reached", 2),
        ):
            with self.subTest(w12_prev_withheld=n_prev):
                log_12 = self.tmp / f"log_w12_{n_prev}"
                st12 = ForecastLogStore(log_12)
                for idx in range(n_prev):
                    st12.append_event(
                        LogEvent(
                            schema_version=SCHEMA_VERSION,
                            event="release_decision",
                            run_id=f"other-ver-{idx}",
                            at=(self.now - timedelta(hours=5)).isoformat(),
                            question_id=9000 + idx,
                            data={
                                "publish": True,
                                "action": "withhold",
                                "reason": "price_far",
                                "price": 0.4,
                            },
                        )
                    )
                # Try 1 in current round -> postpone
                rc12a, _, _, posts12a, _ = self._run_cli(
                    log_dir=log_12,
                    questions_by_slug={
                        "bot-testing-area": [
                            self._make_q(341, minutes_left=180, answered_at=old_fc)
                        ]
                    },
                    replies=self._far_replies(0.70),
                    now=self.now,
                )
                self.assertEqual(rc12a, 0)
                self.assertEqual(posts12a, [])

                # Try 2 -> withheld when n_prev=2, sent (limit_reached) when n_prev=3
                t12b = self.now + timedelta(minutes=20)
                rc12b, _, _, posts12b, _ = self._run_cli(
                    log_dir=log_12,
                    questions_by_slug={
                        "bot-testing-area": [
                            self._make_q(341, now=t12b, minutes_left=160, answered_at=old_fc)
                        ]
                    },
                    replies=self._far_replies(0.70),
                    now=t12b,
                )
                self.assertEqual(rc12b, 0)
                self.assertEqual(len(posts12b), expect_posts)
                rel12 = [
                    e
                    for e in st12.read_events().records
                    if e.event == "release_decision" and e.question_id == 341
                ]
                self.assertEqual(rel12[-1].data["try"], 2)
                self.assertEqual(rel12[-1].data["action"], expect_action)
                self.assertEqual(rel12[-1].data["reason"], expect_reason)

    def test_paid_version_stops_repeating_but_still_answers_new_questions(self) -> None:
        from dataclasses import replace

        import run_bot
        from bot_runtime.spending import KeyStatus
        from forecast_log import ForecastLogStore
        from tests.bot_runtime.test_profiles import write_paid_profiles

        paid_path = write_paid_profiles(
            self.tmp / "paid.toml",
            fast=True,
            replacements=(("min_interval_s = 0.5", "min_interval_s = 0.0"),),
        )
        free_path = self.profiles_path
        paid_env = {**self.gh_env, "OPENROUTER_PERSONAL_API_KEY": "personal-rehearsal-12345678"}
        t0 = self.now
        t_end = t0 + timedelta(days=7)
        status = KeyStatus(limit_usd=10.0, remaining_usd=9.0, used_today_usd=0.0)

        for name, path, env, expected in (
            ("paid", paid_path, paid_env, [303]),
            ("free", free_path, self.gh_env, [303, 302]),
        ):
            with self.subTest(name), patch.object(run_bot, "read_key_status", lambda _key: status):
                self.profiles_path = path
                log_dir = self.tmp / f"log_done_{name}"
                rc, out, err, _, _ = self._run_cli(
                    log_dir=log_dir,
                    questions_by_slug={"bot-testing-area": [self._make_q(301)]},
                    replies=self._near_replies(),
                    now=t0,
                    env=env,
                )
                self.assertEqual(rc, 0, out + err)
                store = ForecastLogStore(log_dir)
                started = next(e for e in store.read_events().records if e.event == "run_started")
                for days in (1, 4):
                    store.append_event(
                        replace(
                            started,
                            run_id=f"later-{days}",
                            at=(t0 + timedelta(days=days)).isoformat(),
                        )
                    )
                rc, out, err, _, _ = self._run_cli(
                    log_dir=log_dir,
                    questions_by_slug={
                        "bot-testing-area": [
                            self._make_q(302, now=t_end, answered_at=t0),
                            self._make_q(303, now=t_end),
                        ]
                    },
                    replies=self._near_replies(day=t_end.date().isoformat()) * 2,
                    now=t_end,
                    env=env,
                )
                self.assertEqual(rc, 0, out + err)
                last = [e for e in store.read_events().records if e.event == "run_started"][-1]
                self.assertEqual(last.data["question_ids"], expected)
                self.assertEqual("  repeats are off: three rounds done" in out, name == "paid")
                self.assertEqual("SPENDING: run $" in out, name == "paid")


if __name__ == "__main__":
    unittest.main()
