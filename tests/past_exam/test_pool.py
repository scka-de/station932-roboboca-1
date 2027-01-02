from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from agent.calc import KINDS, range_from_last
from past_exam.data import DATES, load
from past_exam.pool import _checksum, build_pool, form_checksum, load_pool, swing
from tests.past_exam.sample import REAL_FOLDER, make_exam, moment


class PoolTests(unittest.TestCase):
    """Questions, results and accepted calculations on invented data."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.folder = Path(cls._tmp.name)
        cls.data, cls.pool = make_exam(cls.folder)
        cls.by_id = {q.item_id: q for q in cls.pool.questions}

    def test_forms_have_no_question_twice_and_are_balanced(self) -> None:
        self.assertEqual(len(self.pool.questions), 304)
        everything = [q.item_id for items in self.pool.forms.values() for q in items]
        self.assertEqual((len(everything), len(set(everything))), (192, 192))
        for items in self.pool.forms.values():
            self.assertEqual(Counter(q.what for q in items), {"number": 16, "chance": 16})
            self.assertEqual(Counter(q.asked_on for q in items), dict.fromkeys(DATES, 4))

    def test_counts_use_the_last_twelve_and_the_last_six_windows(self) -> None:
        history = (8, 4, 4, 1, 4, 4, 6, 9, 6, 2, 6, 4)
        first = DATES[0] + timedelta(days=1)
        quakes = [
            (moment(first - timedelta(days=14 * k), hour), 6.0)
            for k, n in zip(range(12, 0, -1), history, strict=True)
            for hour in range(n)
        ]
        found = build_pool(replace(self.data, quakes=tuple(quakes)))
        q = next(q for q in found if q.item_id == "2026-09-01|quakes|M6|number")
        self.assertEqual(q.accepted[0], (1, 2, 3, 4, 5, 5, 7, 8, 9))
        self.assertEqual(q.accepted[1], (2, 2, 3, 5, 5, 6, 8, 9, 10))
        self.assertEqual(q.truth, 0)

    def test_any_day_questions_compare_the_extreme_day(self) -> None:
        def with_path(item_id: str, change: float) -> object:
            q = self.by_id[item_id]
            self.assertTrue(q.touch)
            series = dict(self.data.ecb[q.name])
            inside = [d for d in series if q.asked_on < d <= q.ends_on]
            series |= dict.fromkeys(inside, q.last)
            series[inside[2]] = q.limit + change
            pool = build_pool(replace(self.data, ecb=self.data.ecb | {q.name: series}))
            return next(x for x in pool if x.item_id == item_id).truth

        above = next(q for q in self.pool.questions if q.touch and q.limit > q.last)
        below = next(q for q in self.pool.questions if q.touch and q.limit < q.last)
        self.assertEqual((above.group, below.group), ("ecb", "ecb"))
        self.assertIn("at or above", above.title)
        self.assertIn("at or below", below.title)
        step = 1e-6
        self.assertIs(with_path(above.item_id, 0.0), True)
        self.assertIs(with_path(above.item_id, -step), False)
        self.assertIs(with_path(below.item_id, 0.0), True)
        self.assertIs(with_path(below.item_id, step), False)

    def test_factor_one_is_the_bots_own_calculation_and_its_table_stays(self) -> None:
        before = dict(KINDS)
        build_pool(self.data)
        self.assertEqual(before, dict(KINDS))
        start, end = date(2026, 8, 31), date(2026, 9, 11)
        for kind, last, limit in (("currency", 1.16, 1.18), ("yield", 4.1, 3.9)):
            bot = range_from_last(last, start, end, kind, threshold=limit)
            for mine, theirs in zip(
                swing(last, 9, kind, 1.0), bot.percentiles.values(), strict=True
            ):
                self.assertAlmostEqual(mine, theirs, delta=1e-9)
            self.assertAlmostEqual(
                swing(last, 9, kind, 1.0, limit=limit)[0], bot.prob_above, delta=1e-9
            )
            self.assertAlmostEqual(
                swing(last, 9, kind, 1.0, limit=limit, touch=True)[0], bot.prob_touch, delta=1e-9
            )

    def test_saved_questions_do_not_follow_later_changes_of_the_bot(self) -> None:
        changed = {k: replace(v, yearly=v.yearly * 3) for k, v in KINDS.items()}
        with patch.dict(KINDS, changed):
            self.assertEqual(load_pool(self.folder / "pool.json"), self.pool)

    def test_a_changed_question_is_refused(self) -> None:
        body = json.loads((self.folder / "pool.json").read_text())
        body["questions"][0]["truth"] += 1
        path = self.folder / "changed.json"
        path.write_text(json.dumps(body))
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_pool(path)

    def test_every_question_builds_the_object_of_the_bot(self) -> None:
        for q in self.pool.questions:
            built = q.question()
            self.assertEqual(built.id_of_question, 920_000_000 + q.number)
            self.assertIn("https://", built.resolution_criteria)
            if q.what == "number" and not q.is_price:
                self.assertEqual(built.cdf_size, int(q.bounds[1]) + 2)


@unittest.skipUnless((REAL_FOLDER / "pool.json").exists(), "the public data is not on this machine")
class RealDataTests(unittest.TestCase):
    """The saved exam still has the values that were checked before its first use."""

    def test_forms_and_first_question(self) -> None:
        pool = load_pool(REAL_FOLDER / "pool.json")
        self.assertEqual(
            [form_checksum(items) for items in pool.forms.values()],
            [
                "1daced3f754c50d8",
                "e73014eb2b04dd2e",
                "ac6328b6a9cd2701",
                "f48d948c84877996",
                "23ea1f2b795ccdb0",
                "08e877972b2bdb08",
            ],
        )
        by_id = {q.item_id: q for q in pool.questions}
        number = by_id["2026-09-01|ecb|USD|number"]
        chance = by_id["2026-09-01|ecb|USD|chance"]
        self.assertEqual((number.last, number.bounds), (1.1596, (1.08, 1.27)))
        ends = [(v[0], v[-1]) for v in number.accepted]
        wanted = [(1.13259, 1.18726), (1.14043, 1.17909), (1.13684, 1.18281), (1.14118, 1.18847)]
        for (low, high), (low_wanted, high_wanted) in zip(ends, wanted, strict=True):
            self.assertAlmostEqual(low, low_wanted, delta=1e-5)
            self.assertAlmostEqual(high, high_wanted, delta=1e-5)
        self.assertEqual(chance.limit, 1.126)
        for found, value in zip(chance.accepted, (0.9742, 0.9930, 0.9860, 0.9894), strict=True):
            self.assertAlmostEqual(found[0], value, delta=1e-4)
        self.assertEqual(load(REAL_FOLDER / "data").sha256, pool.data_sha256)
        self.assertTrue(all(_checksum(q) == q.sha for q in pool.questions))


if __name__ == "__main__":
    unittest.main()
