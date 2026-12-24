from __future__ import annotations

import math
import unittest
from datetime import date

from agent.confidence import (
    Note,
    Start,
    check_price,
    price_level,
    read_class,
    read_start,
)


class TestConfidence(unittest.TestCase):
    def setUp(self) -> None:
        self.today = date(2026, 12, 24)
        self.base_start = Start(
            kind="price",
            value=0.62,
            source="Polymarket, quoted by news.example",
            day=date(2026, 12, 20),
            same_question=True,
        )

    def test_price_level_thresholds_and_rounding(self) -> None:
        self.assertEqual(price_level(0.30, 0.20), ("high", 0.1))
        self.assertEqual(price_level(0.40, 0.30), ("high", 0.1))
        self.assertEqual(price_level(0.50, 0.30), ("medium", 0.2))
        self.assertEqual(price_level(0.90, 0.70), ("medium", 0.2))
        self.assertEqual(price_level(0.501, 0.30), ("low", 0.201))
        self.assertEqual(price_level(0.62, 0.40), ("low", 0.22))

        # Mean of 0.45 and 0.38 is 0.415, high against 0.40
        mean_val = (0.45 + 0.38) / 2.0
        self.assertAlmostEqual(mean_val, 0.415, delta=1e-9)
        self.assertEqual(price_level(mean_val, 0.40), ("high", 0.015))

    def test_number_matching_usable_and_refused_in_sources(self) -> None:
        for snippet in ("Yes 62¢", "62 percent", "0.62", "0.624", "62.4%", "The price is 0.62."):
            with self.subTest(usable=snippet):
                note = Note(step=1, tool="open_page", text=f"Polymarket: {snippet}", sha256="abc")
                res = check_price(self.base_start, [note], self.today)
                self.assertIsNone(res.refused)
                self.assertEqual(res.price, 0.62)
                self.assertEqual(res.age_days, 4)

        for snippet in ("62 people", "162%", "10.62", "63%", "0.62%", ".62"):
            with self.subTest(refused=snippet):
                note = Note(step=1, tool="open_page", text=f"Polymarket: {snippet}", sha256="abc")
                res = check_price(self.base_start, [note], self.today)
                self.assertEqual(res.refused, "not_in_sources")
                self.assertIsNone(res.price)

        # Without market name in the note
        no_market = Note(step=1, tool="web_search", text="Yes 62¢ on the market", sha256=None)
        self.assertEqual(
            check_price(self.base_start, [no_market], self.today).refused, "not_in_sources"
        )

        # Metaculus within 200 characters of the number
        near_meta = Note(
            step=1,
            tool="open_page",
            text="Polymarket tracks the race. Metaculus: 62%.",
            sha256="abc",
        )
        self.assertEqual(
            check_price(self.base_start, [near_meta], self.today).refused, "not_in_sources"
        )

        # Calculation and FRED tools never confirm a price
        for tool in ("summarize_values", "fred_series"):
            note = Note(step=1, tool=tool, text="Polymarket Yes 62%", sha256=None)
            self.assertEqual(
                check_price(self.base_start, [note], self.today).refused, "not_in_sources"
            )

    def test_check_price_other_rules_and_boundary_14_days(self) -> None:
        good_note = Note(step=1, tool="open_page", text="Polymarket shows Yes 62%", sha256="abc")

        self.assertEqual(check_price(None, [good_note], self.today).refused, "no_start")
        self.assertEqual(
            check_price(
                Start("odds", 0.62, "Polymarket", date(2026, 12, 20), True),
                [good_note],
                self.today,
            ).refused,
            "kind",
        )
        self.assertEqual(
            check_price(
                Start("price", 0.62, "Polymarket", date(2026, 12, 20), False),
                [good_note],
                self.today,
            ).refused,
            "not_same",
        )
        for bad_val in (0.0, 62.0, math.nan, None):
            self.assertEqual(
                check_price(
                    Start("price", bad_val, "Polymarket", date(2026, 12, 20), True),
                    [good_note],
                    self.today,
                ).refused,
                "value",
            )
        for bad_day in (date(2026, 12, 9), date(2026, 12, 25), None):
            self.assertEqual(
                check_price(
                    Start("price", 0.62, "Polymarket", bad_day, True),
                    [good_note],
                    self.today,
                ).refused,
                "day",
            )
        for bad_src in ("a blog", "Metaculus"):
            self.assertEqual(
                check_price(
                    Start("price", 0.62, bad_src, date(2026, 12, 20), True),
                    [good_note],
                    self.today,
                ).refused,
                "market",
            )
        self.assertEqual(
            check_price(
                Start("price", 0.62, "Polymarket and Metaculus", date(2026, 12, 20), True),
                [good_note],
                self.today,
            ).refused,
            "metaculus",
        )

        # Exactly 14 days old is usable
        day_14 = date(2026, 12, 10)
        res_14 = check_price(
            Start("price", 0.62, "Polymarket", day_14, True), [good_note], self.today
        )
        self.assertIsNone(res_14.refused)
        self.assertEqual(res_14.age_days, 14)

    def test_read_class_and_read_start_edge_cases(self) -> None:
        names = ("ELECT", "LEGAL", "OTHER")
        self.assertEqual(read_class(" elect ", names), "ELECT")
        self.assertIsNone(read_class("Elections", names))
        self.assertIsNone(read_class(5, names))
        self.assertIsNone(read_class(None, names))

        self.assertIsNone(read_start("a string"))
        self.assertIsNone(read_start(["list"]))
        self.assertIsNone(read_start({"kind": "guess"}))

        s_bool = read_start({"kind": "price", "value": True, "same_question": "true"})
        self.assertIsNotNone(s_bool)
        assert s_bool is not None
        self.assertIsNone(s_bool.value)
        self.assertFalse(s_bool.same_question)

        s_str_num = read_start(
            {"kind": "price", "value": "0.40", "source": "Kalshi", "date": "bad-date"}
        )
        self.assertIsNotNone(s_str_num)
        assert s_str_num is not None
        self.assertAlmostEqual(s_str_num.value or 0.0, 0.40)
        self.assertIsNone(s_str_num.day)


if __name__ == "__main__":
    unittest.main()
