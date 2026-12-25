from __future__ import annotations

import asyncio
import tempfile
import traceback
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from agent.fred import FredError, FredSeries
from agent.limits import AgentLimits
from agent.tools import build_toolbox
from market_check.questions import (
    CHANCES,
    SCHEMA_VERSION,
    SERIES,
    CheckError,
    CheckResult,
    RoundStore,
    _raw_limit,
    check_hash,
    make_round,
    read_series,
    to_question,
    yardstick,
)


def _weekdays_ending(end: date, count: int) -> tuple[date, ...]:
    days: list[date] = []
    cur = end
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur -= timedelta(days=1)
    days.reverse()
    return tuple(days)


def _series_s(*, series_id: str = "S", units: str = "Percent") -> FredSeries:
    dates = _weekdays_ending(date(2026, 12, 24), 300)
    values = tuple(round(50.0 + 0.05 * i + 0.01 * ((i * i) % 37), 2) for i in range(300))
    return FredSeries(
        series_id=series_id,
        title="Test Series S",
        units=units,
        frequency="Daily",
        seasonal_adjustment="Not Seasonally Adjusted",
        last_updated="2026-12-24",
        dates=dates,
        values=values,
    )


class _FakeFredClient:
    def __init__(
        self, series_map: dict[str, FredSeries] | None = None, *, error: Exception | None = None
    ) -> None:
        self._series_map = series_map or {}
        self._error = error

    def series(self, series_id: str) -> FredSeries:
        if self._error is not None:
            raise self._error
        return self._series_map[series_id]

    def search(self, text: str) -> list[dict[str, str]]:
        return []


class TestQuestions(unittest.TestCase):
    def test_q1_raw_limits_interpolation(self) -> None:
        s = _series_s()
        self.assertEqual(s.dates[0], date(2025, 10, 31))
        self.assertEqual(s.values[-1], 65.04)
        target = date(2027, 1, 1)
        expected = [
            (0.10, 65.27),
            (0.25, 65.1645),
            (0.40, 65.088),
            (0.60, 64.99),
            (0.75, 64.915),
            (0.90, 64.81),
        ]
        for chance, exp_lim in expected:
            got = _raw_limit(s, chance, target)
            self.assertAlmostEqual(got, exp_lim, delta=1e-6, msg=f"chance={chance}")

    def test_q2_yardstick_matches_calculator(self) -> None:
        s = _series_s()
        target = date(2027, 1, 1)
        expected = [
            (65.27, 0.086667),
            (65.16, 0.220000),
            (65.09, 0.376667),
            (64.99, 0.590000),
            (64.92, 0.750000),
            (64.81, 0.883333),
        ]
        for lim, exp_prob in expected:
            y = yardstick(s, lim, target)
            self.assertEqual(y.steps, 6)
            self.assertEqual(y.last_date, date(2026, 12, 24))
            self.assertAlmostEqual(y.chance, exp_prob, places=6, msg=f"limit={lim}")

    def test_q3_scale_and_trend_sensitive(self) -> None:
        target = date(2027, 1, 1)
        y_pct = yardstick(_series_s(units="Percent"), 65.09, target)
        y_idx = yardstick(_series_s(units="Index"), 65.09, target)
        self.assertAlmostEqual(y_pct.chance, 0.376667, places=6)
        self.assertAlmostEqual(y_idx.chance, 0.420000, places=6)
        self.assertNotAlmostEqual(y_pct.chance, 0.936667, places=4)
        self.assertNotAlmostEqual(y_idx.chance, 0.936667, places=4)

    def test_q4_real_fred_series_tool_matches_yardstick(self) -> None:
        s = _series_s(series_id="TESTSER")
        fake_fred = _FakeFredClient({"TESTSER": s})
        limits = AgentLimits(
            max_steps=5,
            max_searches=0,
            max_pages=0,
            max_result_chars=4000,
            max_context_chars=40000,
        )
        tb = build_toolbox(
            ("fred",),
            limits,
            read_page=None,
            search=None,
            fred=fake_fred,  # type: ignore[arg-type]
        )
        res = asyncio.run(
            tb.call(
                "fred_series",
                {"series_id": "TESTSER", "target_date": "2027-01-01", "threshold": 65.09},
                timeout_s=10.0,
            )
        )
        self.assertEqual(res.status, "ok")
        self.assertIn("prob_above=0.3767", res.text)
        self.assertEqual(res.log["steps"], 6)
        self.assertEqual(res.log["last_date"], "2026-12-24")

    def test_q5_weekly_steps_and_expired(self) -> None:
        def _weekly(last: date) -> FredSeries:
            dates = tuple(last - timedelta(days=7 * (99 - i)) for i in range(100))
            values = tuple(100.0 + 0.1 * i for i in range(100))
            return FredSeries(
                series_id="WK",
                title="Weekly",
                units="Index",
                frequency="Weekly",
                seasonal_adjustment="Not Seasonally Adjusted",
                last_updated=last.isoformat(),
                dates=dates,
                values=values,
            )

        y = yardstick(_weekly(date(2026, 12, 16)), 110.0, date(2027, 1, 1))
        self.assertEqual(y.steps, 2)
        with self.assertRaises(ValueError):
            yardstick(_weekly(date(2026, 12, 28)), 110.0, date(2027, 1, 1))

    def test_q6_chance_rotation_across_rounds(self) -> None:
        now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
        twelve = [_series_s(series_id=sid) for sid in SERIES]
        r1 = make_round(1, twelve, now=now)
        r2 = make_round(2, twelve, now=now)
        self.assertEqual([it.chance for it in r1.items], list(CHANCES) * 2)
        self.assertEqual(r2.items[0].chance, 0.40)
        self.assertEqual(r2.items[-1].chance, 0.10)
        self.assertEqual(r1.target_date, "2027-01-01")

    def test_q7_question_text_and_criteria_no_leak(self) -> None:
        now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
        s = _series_s(series_id="DGS10")
        rnd = make_round(1, [s], now=now)
        item = rnd.items[0]
        q = to_question(rnd, item)
        self.assertEqual(q.id_of_question, 900_000_100)
        self.assertEqual(q.id_of_post, 900_000_100)
        self.assertEqual(q.page_url, "https://market-check.example/1/DGS10")
        self.assertFalse(q.already_forecasted)
        self.assertEqual(q.tournament_slugs, [])
        combined = f"{q.question_text}\n{q.resolution_criteria}"
        self.assertIn("65.27", combined)
        self.assertIn("2027-01-01", combined)
        self.assertNotIn("0.10", combined)
        self.assertNotIn("10%", combined)
        self.assertNotIn("65.04", combined)

    def test_q8_limit_equal_to_last_value_is_nudged(self) -> None:
        dates = _weekdays_ending(date(2026, 12, 24), 200)
        values = tuple(4.18 for _ in range(200))
        flat = FredSeries(
            series_id="FLAT",
            title="Flat Rate",
            units="Percent",
            frequency="Daily",
            seasonal_adjustment="Not Seasonally Adjusted",
            last_updated="2026-12-24",
            dates=dates,
            values=values,
        )
        rnd = make_round(1, [flat], now=datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC))
        self.assertEqual(rnd.items[0].limit, 4.19)

    def test_q9_fred_error_hides_cause_with_api_key(self) -> None:
        def _raise_chained() -> FredSeries:
            try:
                raise RuntimeError("GET https://api.stlouisfed.org/fred?api_key=SECRET failed")
            except RuntimeError as inner:
                raise FredError("FRED request failed") from inner

        class _LeakyFred:
            def series(self, series_id: str) -> FredSeries:
                return _raise_chained()

        with self.assertRaises(CheckError) as ctx:
            read_series(_LeakyFred(), "DGS10")  # type: ignore[arg-type]
        formatted = "".join(traceback.format_exception(ctx.exception))
        self.assertNotIn("SECRET", formatted)
        self.assertIn("FRED request failed", formatted)

    def test_store_round_trip_and_check_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "questions.py").write_text("q = 1\n", encoding="utf-8")
            (root / "runner.py").write_text("r = 1\n", encoding="utf-8")
            h1 = check_hash(root)
            self.assertEqual(len(h1), 12)
            (root / "runner.py").write_text("r = 2\n", encoding="utf-8")
            self.assertNotEqual(h1, check_hash(root))

            store = RoundStore(root / "store")
            rnd = make_round(
                1, [_series_s(series_id="DGS2")], now=datetime(2026, 12, 25, 10, 0, tzinfo=UTC)
            )
            store.append_round(rnd)
            res = CheckResult(
                schema_version=SCHEMA_VERSION,
                round_number=1,
                series_id="DGS2",
                target_date=rnd.target_date,
                limit=rnd.items[0].limit,
                chance=rnd.items[0].chance,
                profile="agent-free",
                config_hash="cfg1",
                source_hash="src1",
                check_hash=h1,
                run_id="run1",
                at="2026-12-25T10:05:00+00:00",
                status="ok",
                error=None,
                yardstick=0.10,
                yardstick_steps=6,
                yardstick_last_date="2026-12-24",
                answer=0.12,
                use="asked",
                forced_by=None,
                models=["gemini/gemma-4-31b-it"],
                calls=3,
                seconds=12.5,
            )
            store.append_result(res)
            self.assertEqual(store.rounds().records, [rnd])
            self.assertEqual(store.results().records, [res])


if __name__ == "__main__":
    unittest.main()
