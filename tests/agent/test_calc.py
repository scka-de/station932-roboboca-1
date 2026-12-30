from __future__ import annotations

import time
import unittest
from datetime import date

from agent.calc import (
    KINDS,
    LEVELS,
    count_range,
    range_from_last,
    range_from_totals,
    series_range,
    steps_between,
    summarize_values,
)


class TestSeriesRange(unittest.TestCase):
    def test_level_and_touch_below(self) -> None:
        values = [100.0 + (i % 5) for i in range(40)]
        res = series_range(values, 2, threshold=105.0, scale="level")
        self.assertEqual(res.scale, "level")
        self.assertEqual(res.windows, 38)
        self.assertEqual(res.independent_windows, 19)
        self.assertAlmostEqual(res.percentiles[0.05], 101.0, delta=1e-6)
        self.assertAlmostEqual(res.percentiles[0.20], 101.0, delta=1e-6)
        self.assertAlmostEqual(res.percentiles[0.40], 106.0, delta=1e-6)
        self.assertAlmostEqual(res.percentiles[0.50], 106.0, delta=1e-6)
        self.assertAlmostEqual(res.percentiles[0.95], 106.0, delta=1e-6)
        self.assertAlmostEqual(res.prob_above or 0.0, 0.625, delta=1e-6)
        self.assertAlmostEqual(res.prob_at_least or 0.0, 0.625, delta=1e-6)
        self.assertAlmostEqual(res.prob_touch or 0.0, 0.8, delta=1e-6)

        res_below = series_range(values, 2, threshold=102.5, scale="level")
        self.assertAlmostEqual(res_below.prob_touch or 0.0, 0.375, delta=1e-6)
        self.assertAlmostEqual(res_below.prob_above or 0.0, 0.625, delta=1e-6)

    def test_ratio_and_no_trend(self) -> None:
        values = [2.0 ** (i / 10.0) for i in range(40)]
        last = values[-1]
        res = series_range(values, 5, threshold=1.2 * last, scale="auto")
        self.assertEqual(res.scale, "ratio")
        self.assertEqual(res.windows, 35)
        self.assertEqual(res.independent_windows, 7)
        for lv in LEVELS:
            self.assertAlmostEqual(res.percentiles[lv], 21.1121266, delta=1e-6)
        self.assertAlmostEqual(res.prob_above or 0.0, 0.9375, delta=1e-6)
        self.assertAlmostEqual(res.prob_touch or 0.0, 0.9375, delta=1e-6)

        res_nt = series_range(values, 5, threshold=1.2 * last, scale="auto", keep_trend=False)
        for lv in LEVELS:
            self.assertAlmostEqual(res_nt.percentiles[lv], 14.9285279, delta=1e-6)
        self.assertAlmostEqual(res_nt.prob_above or 0.0, 0.0625, delta=1e-6)
        self.assertAlmostEqual(res_nt.prob_touch or 0.0, 0.0625, delta=1e-6)

    def test_trend_removed_level(self) -> None:
        values = [100.0 + i + (i % 3) for i in range(60)]
        with_t = series_range(values, 5, threshold=166.0, scale="level", keep_trend=True)
        self.assertAlmostEqual(with_t.percentiles[0.50], 165.0, delta=1e-6)
        self.assertAlmostEqual(with_t.percentiles[0.95], 168.0, delta=1e-6)
        self.assertAlmostEqual(with_t.prob_above or 0.0, 0.3583333, delta=1e-6)
        self.assertAlmostEqual(with_t.prob_touch or 0.0, 0.6583333, delta=1e-6)

        no_t = series_range(values, 5, threshold=166.0, scale="level", keep_trend=False)
        self.assertAlmostEqual(no_t.percentiles[0.50], 161.0, delta=1e-6)
        self.assertAlmostEqual(no_t.percentiles[0.95], 164.0, delta=1e-6)
        self.assertAlmostEqual(no_t.prob_above or 0.0, 0.0416667, delta=1e-6)
        self.assertAlmostEqual(no_t.prob_touch or 0.0, 0.0416667, delta=1e-6)

    def test_constant_rounding_tie_and_sign_change(self) -> None:
        res_const = series_range([4.25] * 60, 10, threshold=4.25)
        self.assertAlmostEqual(res_const.prob_above or 0.0, 0.0833333, delta=1e-6)
        self.assertAlmostEqual(res_const.prob_at_least or 0.0, 0.9166667, delta=1e-6)
        self.assertAlmostEqual(res_const.prob_touch or 0.0, 1.0, delta=1e-6)

        res_tie = series_range([3.07, 2.87] * 20 + [3.0], 1, threshold=2.8, scale="level")
        self.assertAlmostEqual(res_tie.prob_above or 0.0, 0.5, delta=1e-6)
        self.assertAlmostEqual(res_tie.prob_at_least or 0.0, 0.9878049, delta=1e-6)
        self.assertAlmostEqual(res_tie.prob_touch or 0.0, 0.5, delta=1e-6)

        res_sign = series_range([-1.0, 0.0, 1.0, 0.0] * 10, 1, threshold=0.5, scale="auto")
        self.assertEqual(res_sign.scale, "level")
        self.assertAlmostEqual(res_sign.percentiles[0.05], -1.0, delta=1e-6)
        self.assertAlmostEqual(res_sign.percentiles[0.40], -1.0, delta=1e-6)
        self.assertAlmostEqual(res_sign.percentiles[0.50], 1.0, delta=1e-6)
        self.assertAlmostEqual(res_sign.prob_above or 0.0, 0.5125, delta=1e-6)

    def test_series_errors(self) -> None:
        with self.assertRaises(ValueError):
            series_range([1.0] * 21, 2)
        with self.assertRaises(ValueError):
            series_range([1.0] * 270, 50)
        with self.assertRaises(ValueError):
            series_range([1.0] * 30, 0)
        with self.assertRaises(ValueError):
            series_range([1.0] * 25 + [float("nan")], 1)


class TestSummarizeCountAndSteps(unittest.TestCase):
    def test_summarize_values(self) -> None:
        res = summarize_values([30, 31, 31, 32, 33, 33, 34, 35, 36, 40], threshold=33)
        self.assertAlmostEqual(res.percentiles[0.05], 30.45, delta=1e-6)
        self.assertAlmostEqual(res.percentiles[0.20], 31.0, delta=1e-6)
        self.assertAlmostEqual(res.percentiles[0.50], 33.0, delta=1e-6)
        self.assertAlmostEqual(res.percentiles[0.80], 35.2, delta=1e-6)
        self.assertAlmostEqual(res.percentiles[0.95], 38.2, delta=1e-6)
        self.assertAlmostEqual(res.share_above or 0.0, 0.4090909, delta=1e-6)
        self.assertAlmostEqual(res.share_at_least or 0.0, 0.5909091, delta=1e-6)

    def test_count_range_cases_and_errors(self) -> None:
        c1 = count_range([2, 4, 3, 5, 6, 4, 3, 5], 10, 4, threshold=26)
        self.assertAlmostEqual(c1.mean, 26.0, delta=1e-6)
        self.assertAlmostEqual(c1.dispersion, 1.5, delta=1e-6)
        self.assertEqual(
            [c1.percentiles[lv] for lv in LEVELS],
            [19, 20, 22, 24, 26, 27, 30, 32, 35],
        )
        self.assertAlmostEqual(c1.prob_at_least or 0.0, 0.5136141, delta=1e-6)

        c0 = count_range([0, 0, 0, 0], 0, 2, threshold=1)
        self.assertAlmostEqual(c0.mean, 0.25, delta=1e-6)
        self.assertAlmostEqual(c0.prob_at_least or 0.0, 0.1835034, delta=1e-6)
        self.assertEqual(c0.percentiles[0.80], 0)
        self.assertEqual(c0.percentiles[0.90], 1)

        cb = count_range([1, 9, 2, 12, 0, 6], 5, 3, threshold=25)
        self.assertAlmostEqual(cb.mean, 20.0, delta=1e-6)
        self.assertAlmostEqual(cb.dispersion, 6.96, delta=1e-6)
        self.assertEqual(
            [cb.percentiles[lv] for lv in LEVELS],
            [8, 9, 11, 16, 18, 20, 27, 34, 40],
        )
        self.assertAlmostEqual(cb.prob_at_least or 0.0, 0.2698495, delta=1e-6)

        co7 = count_range([3, 3, 3, 3], 7, 0, threshold=7)
        self.assertEqual(list(co7.percentiles.values()), [7] * 9)
        self.assertAlmostEqual(co7.prob_at_least or 0.0, 1.0, delta=1e-6)
        co8 = count_range([3, 3, 3, 3], 7, 0, threshold=8)
        self.assertAlmostEqual(co8.prob_at_least or 0.0, 0.0, delta=1e-6)

        with self.assertRaises(ValueError):
            count_range([1, 2, 3, 4], 7.5, 2)
        with self.assertRaises(ValueError):
            count_range([-1, 2, 3, 4], 0, 2)
        with self.assertRaises(ValueError):
            count_range([1, 2, 3, 4], 0, 1e9)

    def test_steps_between(self) -> None:
        self.assertEqual(steps_between(date(2026, 12, 22), date(2027, 1, 8), "Daily"), 13)
        self.assertEqual(steps_between(date(2026, 12, 22), date(2027, 1, 8), "Daily, 7-Day"), 17)
        self.assertEqual(
            steps_between(date(2026, 12, 18), date(2027, 1, 8), "Weekly, Ending Friday"), 3
        )
        self.assertEqual(steps_between(date(2026, 11, 1), date(2027, 1, 31), "Monthly"), 2)
        self.assertEqual(steps_between(date(2026, 7, 1), date(2027, 1, 1), "Quarterly"), 2)
        self.assertEqual(steps_between(date(2026, 11, 1), date(2026, 12, 1), "Monthly"), 1)
        with self.assertRaises(ValueError):
            steps_between(date(2026, 12, 22), date(2026, 12, 22), "Daily")

    def test_huge_integer_in_count_range_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            count_range([1, 2, 3, 4], 10**400, 2)
        with self.assertRaises(ValueError):
            count_range([10**400, 2, 3, 4], 0, 2)


class TestRangeFromLastAndTotals(unittest.TestCase):
    def _assert_pct(self, got: float, want: float) -> None:
        self.assertAlmostEqual(got, want, delta=max(1e-4, 1e-6 * abs(want)))

    def test_range_from_last_values_and_chances(self) -> None:
        btc = range_from_last(
            90000, date(2027, 1, 11), date(2027, 1, 21), "coin_big", threshold=100000
        )
        self.assertEqual(btc.steps, 10)
        want_btc = [
            78925.2909,
            81656.0834,
            84657.0352,
            88403.9658,
            90000.0,
            91624.8488,
            95680.1756,
            99196.5285,
            102628.7,
        ]
        for lv, want in zip(LEVELS, want_btc, strict=True):
            self._assert_pct(btc.percentiles[lv], want)
        self.assertAlmostEqual(btc.prob_above or 0.0, 0.08498, delta=1e-4)
        self.assertAlmostEqual(btc.prob_touch or 0.0, 0.12454, delta=1e-4)

        btc_down = range_from_last(
            90000, date(2027, 1, 11), date(2027, 1, 21), "coin_big", threshold=80000
        )
        self.assertAlmostEqual(btc_down.prob_above or 0.0, 0.93402, delta=1e-4)
        self.assertAlmostEqual(btc_down.prob_touch or 0.0, 0.09653, delta=1e-4)

        stock = range_from_last(150, date(2027, 1, 8), date(2027, 1, 21), "share", threshold=150)
        self.assertEqual(stock.steps, 9)
        self._assert_pct(stock.percentiles[0.05], 135.3030)
        self._assert_pct(stock.percentiles[0.95], 166.2934)
        self.assertAlmostEqual(stock.prob_above or 0.0, 0.5, delta=1e-4)
        self.assertAlmostEqual(stock.prob_touch or 0.0, 1.0, delta=1e-6)

        yld = range_from_last(4.2, date(2027, 1, 8), date(2027, 1, 22), "yield", threshold=4.5)
        self.assertEqual(yld.steps, 10)
        self._assert_pct(yld.percentiles[0.05], 3.9205)
        self._assert_pct(yld.percentiles[0.10], 3.9929)
        self._assert_pct(yld.percentiles[0.90], 4.4071)
        self._assert_pct(yld.percentiles[0.95], 4.4795)
        self.assertAlmostEqual(yld.prob_above or 0.0, 0.04104, delta=1e-4)
        self.assertAlmostEqual(yld.prob_touch or 0.0, 0.06016, delta=1e-4)

        neg_yld = range_from_last(-0.1, date(2027, 1, 8), date(2027, 1, 22), "yield")
        self._assert_pct(neg_yld.percentiles[0.05], -0.3795)
        self._assert_pct(neg_yld.percentiles[0.50], -0.1)
        self._assert_pct(neg_yld.percentiles[0.95], 0.1795)
        self.assertIsNone(neg_yld.prob_above)
        self.assertIsNone(neg_yld.prob_touch)

        crude = range_from_last(70, date(2027, 1, 15), date(2027, 1, 18), "oil", threshold=71)
        self.assertEqual(crude.steps, 1)
        self._assert_pct(crude.percentiles[0.05], 67.3035)
        self._assert_pct(crude.percentiles[0.95], 72.8046)
        self.assertAlmostEqual(crude.prob_above or 0.0, 0.25459, delta=1e-4)
        self.assertAlmostEqual(crude.prob_touch or 0.0, 0.25459, delta=1e-4)

        crude_zero = range_from_last(70, date(2027, 1, 15), date(2027, 1, 18), "oil", threshold=0)
        self.assertEqual(crude_zero.prob_above, 1.0)
        self.assertEqual(crude_zero.prob_touch, 0.0)

    def test_range_from_last_errors(self) -> None:
        with self.assertRaises(ValueError) as bad_kind:
            range_from_last(100, date(2027, 1, 8), date(2027, 1, 15), "unknown_asset")
        for kind_name in KINDS:
            self.assertIn(kind_name, str(bad_kind.exception))
        with self.assertRaises(ValueError):
            range_from_last(0, date(2027, 1, 8), date(2027, 1, 15), "oil")
        with self.assertRaises(ValueError):
            range_from_last(70, date(2027, 1, 16), date(2027, 1, 17), "oil")
        with self.assertRaises(ValueError):
            range_from_last(float("nan"), date(2027, 1, 8), date(2027, 1, 15), "oil")
        with self.assertRaises(ValueError):
            range_from_last(70, date(2027, 1, 8), date(2027, 1, 15), "oil", threshold=float("nan"))
        with self.assertRaises(ValueError):
            range_from_last(70, date(2027, 1, 8), date(2029, 1, 8), "coin")

    def test_range_from_totals_cases(self) -> None:
        two_rep = range_from_totals(
            [(date(2027, 1, 8), 850), (date(2027, 1, 1), 800)],
            date(2027, 1, 18),
            threshold=950,
        )
        self.assertEqual(
            [two_rep.percentiles[lv] for lv in LEVELS],
            [879, 886, 897, 914, 923, 932, 957, 978, 997],
        )
        self.assertAlmostEqual(two_rep.prob_at_least or 0.0, 0.25040, delta=1e-4)
        self.assertAlmostEqual(two_rep.mean, 928.5714, delta=1e-4)
        self.assertAlmostEqual(two_rep.dispersion, 17.4286, delta=1e-4)

        four_rep = range_from_totals(
            [
                (date(2026, 12, 1), 500),
                (date(2026, 12, 25), 700),
                (date(2027, 1, 8), 850),
                (date(2027, 1, 12), 890),
            ],
            date(2027, 1, 22),
            threshold=1000,
        )
        self.assertEqual(
            [four_rep.percentiles[lv] for lv in LEVELS],
            [937, 948, 963, 987, 999, 1012, 1045, 1073, 1099],
        )
        self.assertAlmostEqual(four_rep.prob_at_least or 0.0, 0.49693, delta=1e-4)
        self.assertEqual(four_rep.start, (date(2026, 12, 25), 700))
        self.assertEqual(four_rep.end, (date(2027, 1, 12), 890))

        flat = range_from_totals(
            [(date(2027, 1, 1), 12), (date(2027, 1, 15), 12)],
            date(2027, 1, 25),
            threshold=13,
        )
        self.assertEqual([flat.percentiles[lv] for lv in LEVELS], [12] * 7 + [13, 14])
        self.assertAlmostEqual(flat.prob_at_least or 0.0, 0.17894, delta=1e-4)

        small = range_from_totals(
            [(date(2027, 1, 1), 12), (date(2027, 1, 15), 14)],
            date(2027, 1, 25),
            threshold=14,
        )
        self.assertEqual(
            [small.percentiles[lv] for lv in LEVELS],
            [14, 14, 14, 14, 15, 15, 17, 19, 20],
        )
        self.assertEqual(small.prob_at_least, 1.0)

        started = time.monotonic()
        large = range_from_totals(
            [(date(2027, 1, 1), 20000), (date(2027, 1, 15), 34000)],
            date(2027, 1, 25),
        )
        elapsed = time.monotonic() - started
        self.assertEqual(
            [large.percentiles[lv] for lv in LEVELS],
            [38885, 39866, 41230, 43375, 44418, 45537, 48434, 50886, 53101],
        )
        self.assertLess(elapsed, 2.0)

    def test_range_from_totals_errors(self) -> None:
        with self.assertRaises(ValueError):
            range_from_totals([(date(2027, 1, 1), 10)], date(2027, 1, 20))
        with self.assertRaises(ValueError):
            range_from_totals(
                [(date(2027, 1, 1), 10), (date(2027, 1, 15), 20)],
                date(2027, 1, 20),
                threshold=float("inf"),
            )
        with self.assertRaises(ValueError):
            range_from_totals(
                [(date(2027, 1, 1), 10.5), (date(2027, 1, 15), 20)], date(2027, 1, 20)
            )
        with self.assertRaises(ValueError):
            range_from_totals([(date(2027, 1, 1), -1), (date(2027, 1, 15), 20)], date(2027, 1, 20))
        with self.assertRaises(ValueError):
            range_from_totals([(date(2027, 1, 1), 10), (date(2027, 1, 1), 20)], date(2027, 1, 20))
        with self.assertRaises(ValueError) as short_span:
            range_from_totals([(date(2027, 1, 1), 10), (date(2027, 1, 4), 20)], date(2027, 1, 20))
        self.assertIn("give an older report too", str(short_span.exception))
        with self.assertRaises(ValueError) as fell:
            range_from_totals([(date(2027, 1, 1), 30), (date(2027, 1, 15), 20)], date(2027, 1, 20))
        self.assertIn("the total fell; use only totals after the revision", str(fell.exception))
        with self.assertRaises(ValueError):
            range_from_totals([(date(2027, 1, 1), 10), (date(2027, 1, 15), 20)], date(2027, 1, 15))
        with self.assertRaises(ValueError):
            range_from_totals([(date(2027, 1, 1), 10), (date(2027, 1, 15), 20)], date(2028, 2, 1))
        with self.assertRaises(ValueError):
            range_from_totals(
                [(date(2027, 1, 1), 0), (date(2027, 1, 6), 50000)],
                date(2027, 4, 1),
            )


if __name__ == "__main__":
    unittest.main()
