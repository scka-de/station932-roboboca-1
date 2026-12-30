from __future__ import annotations

import unittest

from agent.calc import CalcRange
from agent.number_check import (
    ASK_CLASSES,
    MIN_WIDTH_SHARE,
    NumberProblem,
    find_problem,
    inputs_found,
    problem_text,
)


def _nine(p10: float, p50: float, p90: float) -> tuple[float, ...]:
    return (p10 - 1.0, p10, (p10 + p50) / 2, p50, p50, p50, (p50 + p90) / 2, p90, p90 + 1.0)


class TestNumberCheck(unittest.TestCase):
    BASE_CALC = CalcRange(
        tool="range_from_last", p5=80.0, p10=85.0, p50=100.0, p90=115.0, p95=120.0
    )

    def test_no_calc_on_number_and_binary_and_texts(self) -> None:
        self.assertEqual(ASK_CLASSES, frozenset({"MARKET", "COUNT"}))
        self.assertEqual(MIN_WIDTH_SHARE, 0.7)

        pcts = _nine(85.0, 100.0, 115.0)
        prob_market = find_problem(pcts, [], class_name="MARKET")
        prob_macro = find_problem(pcts, [], class_name="MACRO")
        prob_none = find_problem(pcts, [], class_name=None)
        for prob in (prob_market, prob_macro, prob_none):
            self.assertEqual(prob, NumberProblem(kind="no_calc", ask=True))

        assert prob_market is not None and prob_macro is not None and prob_none is not None
        txt_market = problem_text(prob_market, is_number=True, class_name="MARKET", has_fred=True)
        txt_macro = problem_text(prob_macro, is_number=True, class_name="MACRO", has_fred=True)
        txt_none = problem_text(prob_none, is_number=True, class_name=None, has_fred=True)
        self.assertNotEqual(txt_market, txt_macro)
        self.assertEqual(txt_macro, txt_none)
        self.assertIn("this question turns on a number", txt_market)
        self.assertIn("fred_series with target_date, range_from_last", txt_market)
        self.assertIn("what its width rests on.", txt_market)
        self.assertIn("this answer is a number", txt_macro)
        self.assertIn("fred_series with target_date (official statistics), ", txt_macro)
        self.assertIn("summarize_values", txt_macro)

        txt_no_fred_mkt = problem_text(
            prob_market, is_number=True, class_name="MARKET", has_fred=False
        )
        txt_no_fred_mac = problem_text(
            prob_macro, is_number=True, class_name="MACRO", has_fred=False
        )
        self.assertNotIn("fred_series", txt_no_fred_mkt)
        self.assertNotIn("fred_series", txt_no_fred_mac)
        self.assertIn(": range_from_last", txt_no_fred_mkt)
        self.assertIn(": range_from_values", txt_no_fred_mac)

        bin_market = find_problem(None, [], class_name="MARKET")
        bin_count = find_problem(None, [], class_name="COUNT")
        self.assertEqual(bin_market, NumberProblem(kind="no_calc", ask=True))
        self.assertEqual(bin_count, NumberProblem(kind="no_calc", ask=True))
        self.assertIsNone(find_problem(None, [], class_name="LEGAL"))
        self.assertIsNone(find_problem(None, [], class_name=None))

        assert bin_market is not None
        txt_bin = problem_text(bin_market, is_number=False, class_name="MARKET", has_fred=True)
        self.assertTrue(txt_bin.endswith("what the chance rests on."))

        self.assertIsNone(find_problem(None, [self.BASE_CALC], class_name="MARKET"))

    def test_narrow_threshold_centre_latest_calc_and_bounds(self) -> None:
        narrow_mkt = find_problem(_nine(90.0, 100.0, 110.0), [self.BASE_CALC], class_name="MARKET")
        self.assertIsNotNone(narrow_mkt)
        assert narrow_mkt is not None
        self.assertEqual(narrow_mkt.kind, "narrow")
        self.assertTrue(narrow_mkt.ask)
        self.assertAlmostEqual(narrow_mkt.share or 0.0, 2.0 / 3.0, delta=1e-4)
        self.assertEqual(narrow_mkt.tool, "range_from_last")
        narrow_txt = problem_text(narrow_mkt, is_number=True, class_name="MARKET", has_fred=True)
        self.assertIn("only 67% as wide", narrow_txt)

        narrow_mac = find_problem(_nine(90.0, 100.0, 110.0), [self.BASE_CALC], class_name="MACRO")
        self.assertIsNotNone(narrow_mac)
        assert narrow_mac is not None
        self.assertEqual(narrow_mac.kind, "narrow")
        self.assertFalse(narrow_mac.ask)

        # Exactly 0.7 -> None
        self.assertIsNone(
            find_problem(_nine(89.5, 100.0, 110.5), [self.BASE_CALC], class_name="MARKET")
        )

        # P50 outside calculated P5..P95 -> None
        self.assertIsNone(
            find_problem(_nine(125.0, 126.0, 127.0), [self.BASE_CALC], class_name="MARKET")
        )

        # Two calculations: first wide, latest narrow -> fits latest -> None
        narrow_calc = CalcRange(
            tool="range_from_last", p5=88.0, p10=90.0, p50=100.0, p90=110.0, p95=112.0
        )
        self.assertIsNone(
            find_problem(
                _nine(92.0, 100.0, 108.0), [self.BASE_CALC, narrow_calc], class_name="MARKET"
            )
        )

        # Calculated p10 == p90 -> None; summarize_values -> None
        flat_calc = CalcRange(
            tool="count_from_totals", p5=100.0, p10=100.0, p50=100.0, p90=100.0, p95=102.0
        )
        self.assertIsNone(find_problem(_nine(100.0, 100.0, 100.0), [flat_calc], class_name="COUNT"))
        summary_calc = CalcRange(
            tool="summarize_values", p5=80.0, p10=85.0, p50=100.0, p90=115.0, p95=120.0
        )
        self.assertIsNone(
            find_problem(_nine(90.0, 100.0, 110.0), [summary_calc], class_name="MARKET")
        )

        # Discrete step 1: gap is 1 outcome -> None
        disc_calc = CalcRange(
            tool="count_from_totals", p5=12.0, p10=12.0, p50=12.0, p90=13.0, p95=14.0
        )
        self.assertIsNone(
            find_problem(
                (12.0,) * 9,
                [disc_calc],
                class_name="COUNT",
                outcome_step=1.0,
            )
        )

        # Closed upper bound 110 cuts calculated P90 from 115 to 110 -> 20 / 25 = 0.8 -> None
        self.assertIsNone(
            find_problem(
                _nine(90.0, 100.0, 110.0),
                [self.BASE_CALC],
                class_name="MARKET",
                closed_upper=110.0,
            )
        )

    def test_inputs_found(self) -> None:
        self.assertTrue(inputs_found([81250.5], ["at $81,250.50 today"]))
        self.assertTrue(inputs_found([850], ["850 cases"]))
        self.assertFalse(inputs_found([850], ["1,850 cases"]))
        self.assertFalse(inputs_found([850], ["8500"]))
        self.assertFalse(inputs_found([800, 850], ["report shows 850 cases only"]))
        self.assertTrue(inputs_found([800, 850], ["week 1: 800.", "week 2: 850."]))
        self.assertTrue(inputs_found([-0.1], ["Bund yield closed at -0.10%"]))


if __name__ == "__main__":
    unittest.main()
