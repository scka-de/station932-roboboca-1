from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ops.target import (
    DEFAULT_TARGET_PATH,
    Target,
    TargetError,
    check_target,
    load_target,
)


class _Resp:
    def __init__(self, status_code: int, payload: Any = None) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload


class TestLoadTarget(unittest.TestCase):
    def test_f1_delivered_file(self) -> None:
        target = load_target(DEFAULT_TARGET_PATH)
        self.assertEqual(target.tournaments, ("bot-testing-area",))
        self.assertFalse(target.minibench_allowed)

    def test_f2_minibench_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bot_target.toml"
            p.write_text(
                'tournaments = ["minibench"]\nminibench_allowed = false\n', encoding="utf-8"
            )
            with self.assertRaises(TargetError):
                load_target(p)

            p.write_text(
                'tournaments = ["minibench"]\nminibench_allowed = true\n', encoding="utf-8"
            )
            got = load_target(p)
            self.assertEqual(got.tournaments, ("minibench",))
            self.assertTrue(got.minibench_allowed)

    def test_f3_invalid_forms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Missing file
            with self.assertRaises(TargetError):
                load_target(root / "missing.toml")

            bad_contents = [
                "not valid toml = [",
                'tournaments = ["bot-testing-area"]\nminibench_allowed = false\nextra = 1\n',
                'tournaments = ["bot-testing-area"]\n',
                "minibench_allowed = false\n",
                "tournaments = []\nminibench_allowed = false\n",
                'tournaments = ["a", "a"]\nminibench_allowed = false\n',
                'tournaments = ["Bad_Slug"]\nminibench_allowed = false\n',
                'tournaments = ["bot-testing-area"]\nminibench_allowed = "false"\n',
                'tournaments = ["minibench-2027"]\nminibench_allowed = false\n',
            ]
            for idx, body in enumerate(bad_contents):
                p = root / f"bad_{idx}.toml"
                p.write_text(body, encoding="utf-8")
                with self.subTest(idx=idx):
                    with self.assertRaises(TargetError):
                        load_target(p)


class TestCheckTarget(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime(2026, 12, 25, 15, 0, 0, tzinfo=UTC)

    def test_t1_t2_t3_real_answers(self) -> None:
        # T1: fall-futureeval-2026 (11.4 days left -> nothing)
        res1 = check_target(
            Target(("fall-futureeval-2026",), False),
            token="tok",
            now=self.now,
            get=lambda *a, **kw: _Resp(
                200,
                {
                    "type": "tournament",
                    "start_date": "2026-09-28T00:00:00Z",
                    "forecasting_end_date": "2027-01-06T00:00:00Z",
                    "forecasts_count": 152472,
                },
            ),
            sleep=lambda _: None,
        )
        self.assertEqual((res1.problems, res1.notes, res1.not_started), ((), (), frozenset()))

        # T2: minibench (question_series, ended, is_ongoing True -> one note, no problem)
        res2 = check_target(
            Target(("minibench",), True),
            token="tok",
            now=self.now,
            get=lambda *a, **kw: _Resp(
                200,
                {
                    "type": "question_series",
                    "forecasting_end_date": "2026-12-16T23:11:45.000Z",
                    "is_ongoing": True,
                },
            ),
            sleep=lambda _: None,
        )
        self.assertEqual(res2.problems, ())
        self.assertEqual(len(res2.notes), 1)
        self.assertIn("between rounds", res2.notes[0])

        # T3: bot-testing-area (end in 2050 -> nothing)
        res3 = check_target(
            Target(("bot-testing-area",), False),
            token="tok",
            now=self.now,
            get=lambda *a, **kw: _Resp(
                200,
                {
                    "type": "question_series",
                    "forecasting_end_date": "2050-03-13T17:55:53Z",
                },
            ),
            sleep=lambda _: None,
        )
        self.assertEqual((res3.problems, res3.notes), ((), ()))

    def test_t4_and_t8_quiet_seven_days_boundary(self) -> None:
        fall_payload = {
            "type": "tournament",
            "start_date": "2026-09-28T00:00:00Z",
            "forecasting_end_date": "2027-01-06T00:00:00Z",
        }
        # T4: now = 2027-01-06T00:00:00Z -> note; 2027-01-12T23:59:59Z -> note; 2027-01-13T00:00:00Z -> problem
        for dt, is_problem in (
            (datetime(2027, 1, 6, 0, 0, 0, tzinfo=UTC), False),
            (datetime(2027, 1, 12, 23, 59, 59, tzinfo=UTC), False),
            (datetime(2027, 1, 13, 0, 0, 0, tzinfo=UTC), True),
        ):
            r = check_target(
                Target(("fall-futureeval-2026",), False),
                token="tok",
                now=dt,
                get=lambda *a, **kw: _Resp(200, fall_payload),
                sleep=lambda _: None,
            )
            if is_problem:
                self.assertEqual(len(r.problems), 1)
                self.assertEqual(r.notes, ())
            else:
                self.assertEqual(r.problems, ())
                self.assertEqual(len(r.notes), 1)

        # T8: spring-futureeval-2027
        spring_payload = {
            "type": "tournament",
            "start_date": "2027-01-25T00:00:00Z",
            "forecasting_end_date": "2027-01-25T05:59:00Z",
        }
        r_before = check_target(
            Target(("spring-futureeval-2027",), False),
            token="tok",
            now=datetime(2026, 12, 25, 15, 0, 0, tzinfo=UTC),
            get=lambda *a, **kw: _Resp(200, spring_payload),
            sleep=lambda _: None,
        )
        self.assertEqual((r_before.problems, r_before.notes), ((), ()))

        r_day2 = check_target(
            Target(("spring-futureeval-2027",), False),
            token="tok",
            now=datetime(2027, 1, 26, 0, 0, 0, tzinfo=UTC),
            get=lambda *a, **kw: _Resp(200, spring_payload),
            sleep=lambda _: None,
        )
        self.assertEqual(r_day2.problems, ())
        self.assertEqual(len(r_day2.notes), 1)

        r_week = check_target(
            Target(("spring-futureeval-2027",), False),
            token="tok",
            now=datetime(2027, 2, 1, 5, 59, 0, tzinfo=UTC),
            get=lambda *a, **kw: _Resp(200, spring_payload),
            sleep=lambda _: None,
        )
        self.assertEqual(len(r_week.problems), 1)
        self.assertEqual(r_week.notes, ())

        # start_date later than forecasting_end_date -> quiet_since uses start_date
        later_start_payload = {
            "type": "tournament",
            "start_date": "2027-01-25T00:00:00Z",
            "forecasting_end_date": "2027-01-10T00:00:00Z",
        }
        for dt, expect_problem in (
            (datetime(2027, 1, 20, 0, 0, 0, tzinfo=UTC), False),
            (datetime(2027, 1, 31, 23, 59, 59, tzinfo=UTC), False),
            (datetime(2027, 2, 1, 0, 0, 0, tzinfo=UTC), True),
        ):
            with self.subTest(now=dt.isoformat()):
                r_ls = check_target(
                    Target(("future-season",), False),
                    token="tok",
                    now=dt,
                    get=lambda *a, **kw: _Resp(200, later_start_payload),
                    sleep=lambda _: None,
                )
                if expect_problem:
                    self.assertEqual(len(r_ls.problems), 1)
                    self.assertEqual(r_ls.notes, ())
                else:
                    self.assertEqual(r_ls.problems, ())
                    self.assertEqual(len(r_ls.notes), 1)

    def test_t5_t6_t7_errors_retries_token_scrub_and_not_started(self) -> None:
        # T5: 404 -> problem after 1 call
        calls_404 = 0

        def get_404(*a: Any, **kw: Any) -> _Resp:
            nonlocal calls_404
            calls_404 += 1
            return _Resp(404)

        r404 = check_target(
            Target(("no-such",), False),
            token="tok",
            now=self.now,
            get=get_404,
            sleep=lambda _: None,
        )
        self.assertEqual(calls_404, 1)
        self.assertEqual(len(r404.problems), 1)

        # T5: 500 three times -> note after 3 calls
        calls_500 = 0

        def get_500(*a: Any, **kw: Any) -> _Resp:
            nonlocal calls_500
            calls_500 += 1
            return _Resp(500)

        r500 = check_target(
            Target(("flaky",), False), token="tok", now=self.now, get=get_500, sleep=lambda _: None
        )
        self.assertEqual(calls_500, 3)
        self.assertEqual(r500.problems, ())
        self.assertEqual(len(r500.notes), 1)

        # T5: end null -> nothing; end "soon" -> note
        r_null = check_target(
            Target(("a",), False),
            token="tok",
            now=self.now,
            get=lambda *a, **kw: _Resp(200, {"type": "tournament", "forecasting_end_date": None}),
            sleep=lambda _: None,
        )
        self.assertEqual((r_null.problems, r_null.notes), ((), ()))

        r_soon = check_target(
            Target(("a",), False),
            token="tok",
            now=self.now,
            get=lambda *a, **kw: _Resp(200, {"type": "tournament", "forecasting_end_date": "soon"}),
            sleep=lambda _: None,
        )
        self.assertEqual(r_soon.problems, ())
        self.assertEqual(len(r_soon.notes), 1)

        # T6: error text containing token never leaks token
        secret = "secret-metaculus-token-xyz"

        def get_leaky(*a: Any, **kw: Any) -> _Resp:
            raise RuntimeError(f"failed with header Token {secret}")

        r_leak = check_target(
            Target(("a",), False), token=secret, now=self.now, get=get_leaky, sleep=lambda _: None
        )
        combined = " ".join((*r_leak.problems, *r_leak.notes))
        self.assertNotIn(secret, combined)
        self.assertEqual(len(r_leak.notes), 1)

        # T7: forecasts_count 0 vs 152472 vs absent
        for payload, in_not_started in (
            ({"type": "tournament", "forecasts_count": 0}, True),
            ({"type": "tournament", "forecasts_count": 152472}, False),
            ({"type": "tournament"}, False),
        ):
            r_ns = check_target(
                Target(("s",), False),
                token="tok",
                now=self.now,
                get=lambda *a, _p=payload, **kw: _Resp(200, _p),
                sleep=lambda _: None,
            )
            self.assertEqual("s" in r_ns.not_started, in_not_started)


if __name__ == "__main__":
    unittest.main()
