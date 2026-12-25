from __future__ import annotations

import unittest
from datetime import UTC, datetime, timedelta

from bench.truth import points_lost
from market_check.questions import SCHEMA_VERSION, SERIES, CheckResult
from market_check.report import check_report


def _res(
    idx: int,
    *,
    series_id: str | None = None,
    round_number: int = 1,
    profile: str = "agent-free",
    config_hash: str = "cfg-1",
    source_hash: str = "src-1",
    check_hash: str = "chk-1",
    status: str = "ok",
    yardstick: float | None = 0.40,
    answer: float | None = 0.40,
    use: str | None = "asked",
    at: datetime | None = None,
    error: str | None = None,
) -> CheckResult:
    sid = series_id or SERIES[idx % 8]
    t = at or (datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC) + timedelta(minutes=idx))
    return CheckResult(
        schema_version=SCHEMA_VERSION,
        round_number=round_number,
        series_id=sid,
        target_date="2027-01-01",
        limit=4.5,
        chance=0.40,
        profile=profile,
        config_hash=config_hash,
        source_hash=source_hash,
        check_hash=check_hash,
        run_id=f"run-{idx}",
        at=t.isoformat(),
        status=status,
        error=error,
        yardstick=yardstick,
        yardstick_steps=6 if yardstick is not None else None,
        yardstick_last_date="2026-12-24" if yardstick is not None else None,
        answer=answer if status in ("ok", "stale") else None,
        use=use,
        forced_by=None,
        models=["gemini/gemma-4-31b-it"],
        calls=4,
        seconds=120.0,
    )


class TestReport(unittest.TestCase):
    def test_r1_points_lost_values_and_mean(self) -> None:
        pairs = [(0.10, 0.10), (0.25, 0.35), (0.40, 0.50), (0.60, 0.50)]
        expected = [0.0, 2.3208, 2.0136, 2.0136]
        costs = [points_lost(y, a) for y, a in pairs]
        for got, exp in zip(costs, expected, strict=True):
            self.assertAlmostEqual(got, exp, places=4)
        self.assertAlmostEqual(sum(costs) / len(costs), 1.5870, places=4)

        results = [_res(i, yardstick=y, answer=a, use="asked") for i, (y, a) in enumerate(pairs)]
        text = check_report([], results, profile="agent-free")
        self.assertIn("mean cost=1.5870 points", text)
        self.assertIn("ranged: no answers", text)
        self.assertIn("Text read by profile: agent/playbook.md", text)

        text_methods = check_report(
            [],
            [_res(0, profile="agent-free-methods", yardstick=0.4, answer=0.4)],
            profile="agent-free-methods",
        )
        self.assertIn("Text read by profile: agent/methods.toml", text_methods)

    def test_r2_23_answers_shows_progress_no_conclusion(self) -> None:
        results = [_res(i) for i in range(23)]
        text = check_report([], results, profile="agent-free")
        self.assertIn("23 of 24 answers", text)
        self.assertNotIn("The agent uses its calculator.", text)
        self.assertNotIn("The agent does not use its calculator.", text)
        self.assertNotIn("Not clear whether it uses its calculator.", text)

    def test_r3_usage_decision_thresholds(self) -> None:
        cases = [
            (15, "The agent does not use its calculator."),
            (16, "Not clear whether it uses its calculator."),
            (19, "Not clear whether it uses its calculator."),
            (20, "The agent uses its calculator."),
        ]
        for used_cnt, expected_line in cases:
            with self.subTest(used_cnt=used_cnt):
                results = [_res(i, use="asked" if i < used_cnt else "none") for i in range(24)]
                text = check_report([], results, profile="agent-free")
                self.assertIn(f"  {expected_line}", text.splitlines())

    def test_r4_unused_answers_excluded_from_distance(self) -> None:
        # 20 used and exact; 4 'none' with huge cost (~30+ points each: y=0.90, a=0.35 -> ~59 pts)
        results = [_res(i, yardstick=0.40, answer=0.40, use="asked") for i in range(20)] + [
            _res(20 + i, yardstick=0.80, answer=0.30, use="none") for i in range(4)
        ]
        text = check_report([], results, profile="agent-free")
        lines = text.splitlines()
        self.assertIn("  The agent uses its calculator.", lines)
        self.assertIn("  It stays near the result.", lines)

    def test_r5_and_r6_one_outlier_on_core_vs_fresher_web_series(self) -> None:
        # Helper: y=0.90, a=0.45 gives points_lost ~= 45.4 (> 40)
        # R5: 24 answers total: 12 used on the 8 core series (11 exact + 1 costing >40),
        # plus 8 used on fresher-web series (exact), plus 4 none (exact) -> 20 used total.
        fresher = ["DCOILBRENTEU", "DEXCAUS", "DEXKOUS", "GASREGW"]
        r5_results = (
            [
                _res(i, series_id=SERIES[i % 8], yardstick=0.40, answer=0.40, use="asked")
                for i in range(11)
            ]
            + [_res(11, series_id=SERIES[0], yardstick=0.90, answer=0.45, use="asked")]
            + [
                _res(12 + i, series_id=fresher[i % 4], yardstick=0.40, answer=0.40, use="asked")
                for i in range(8)
            ]
            + [
                _res(20 + i, series_id=SERIES[i % 8], yardstick=0.40, answer=0.40, use="none")
                for i in range(4)
            ]
        )
        t5 = check_report([], r5_results, profile="agent-free")
        self.assertIn("  One answer decides the distance.", t5.splitlines())

        # R6: the same, but the far one is DEXCAUS (12 exact on core 8 + 1 far DEXCAUS + 7 exact fresher)
        r6_results = (
            [
                _res(i, series_id=SERIES[i % 8], yardstick=0.40, answer=0.40, use="asked")
                for i in range(12)
            ]
            + [_res(12, series_id="DEXCAUS", yardstick=0.90, answer=0.45, use="asked")]
            + [
                _res(13 + i, series_id=fresher[i % 4], yardstick=0.40, answer=0.40, use="asked")
                for i in range(7)
            ]
            + [
                _res(20 + i, series_id=SERIES[i % 8], yardstick=0.40, answer=0.40, use="none")
                for i in range(4)
            ]
        )
        t6 = check_report([], r6_results, profile="agent-free")
        self.assertIn("  It stays near the result.", t6.splitlines())

        # Two far answers on core series -> moves away from the result
        r_move = list(r5_results)
        r_move[0] = _res(0, series_id=SERIES[1], yardstick=0.90, answer=0.45, use="asked")
        t_move = check_report([], r_move, profile="agent-free")
        self.assertIn("  It moves away from the result.", t_move.splitlines())

    def test_r7_newest_version_only_including_check_hash_change(self) -> None:
        t_old = datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC)
        t_new = datetime(2026, 12, 26, 10, 0, 0, tzinfo=UTC)
        # Older version has 24 perfect 'asked' answers
        old_results = [
            _res(i, check_hash="chk-old", use="asked", at=t_old + timedelta(minutes=i))
            for i in range(24)
        ]
        # Newer version differs ONLY in check_hash and has 24 'none' answers
        new_results = [
            _res(100 + i, check_hash="chk-new", use="none", at=t_new + timedelta(minutes=i))
            for i in range(24)
        ]
        text = check_report([], old_results + new_results, profile="agent-free")
        self.assertIn("check=chk-new", text)
        self.assertIn("  The agent does not use its calculator.", text.splitlines())

    def test_missing_answers_warning_over_20_percent(self) -> None:
        results = [
            _res(0, series_id="DGS2", status="ok"),
            _res(1, series_id="DGS3", status="ok"),
            _res(2, series_id="DGS10", status="agent_failed", error="no finish"),
        ]
        text = check_report([], results, profile="agent-free")
        self.assertIn("Many answers are missing; they may be different ones.", text)


if __name__ == "__main__":
    unittest.main()
