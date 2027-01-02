from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from past_exam.score import (
    Reference,
    build_references,
    calculation_payload,
    expected_points,
    load_references,
    probabilities,
    quantile,
    real_points,
    save_references,
    score,
)
from tests.past_exam.sample import make_exam


class ScoreTests(unittest.TestCase):
    """Points worked out by hand."""

    def near(self, found: float, wanted: float) -> None:
        self.assertAlmostEqual(found, wanted, delta=1e-4)

    def test_yes_no_points(self) -> None:
        mine, accepted = [0.4, 0.6], [[0.5, 0.5]]
        self.near(real_points("chance", mine, accepted, 1), 18.2322)
        self.near(real_points("chance", mine, accepted, 0), -22.3144)
        self.near(expected_points("chance", mine, accepted), -2.0411)

    def test_number_points(self) -> None:
        mine, accepted = [0.2, 0.6, 0.2], [[0.25, 0.5, 0.25]]
        self.near(real_points("number", mine, accepted, 1), 9.1161)
        self.near(expected_points("number", mine, accepted), -1.0205)

    def test_the_nearest_calculation_counts_and_reality_uses_their_mean(self) -> None:
        mine, accepted = [0.4, 0.6], [[0.5, 0.5], [0.4, 0.6]]
        self.assertEqual(expected_points("chance", mine, accepted), 0.0)
        self.near(real_points("chance", mine, accepted, 1), 8.7011)

    def test_an_impossible_bucket_is_left_out_and_a_missing_chance_is_an_error(self) -> None:
        self.near(expected_points("number", [0.2, 0.4, 0.4], [[0.0, 0.5, 0.5]]), -11.1572)
        with self.assertRaises(ValueError):
            expected_points("number", [0.0, 0.5, 0.5], [[0.2, 0.4, 0.4]])

    def test_no_chance_for_what_happened_is_an_error_with_words(self) -> None:
        for mine, theirs in (([0.0, 1.0], [0.5, 0.5]), ([0.5, 0.5], [0.0, 1.0])):
            with self.assertRaisesRegex(ValueError, "gives (no|a) chance"):
                real_points("number", mine, [theirs], 0)

    def test_a_distribution_with_a_value_that_is_no_chance_is_refused(self) -> None:
        question = SimpleNamespace(cdf_size=4)
        for bad in (float("nan"), float("inf"), 1.2, -0.1):
            with self.subTest(bad), self.assertRaises(ValueError):
                probabilities(question, {"continuous_cdf": [0.0, bad, 0.9, 1.0]})
        with self.assertRaises(ValueError):
            probabilities(question, {"continuous_cdf": [0.0, 0.5, 0.4, 1.0]})

    def test_quantiles_of_prices_and_counts(self) -> None:
        price = SimpleNamespace(lower_bound=0.0, upper_bound=10.0)
        payload = {"continuous_cdf": [0.1, 0.3, 0.9]}
        self.near(quantile(price, payload, 0.6), 7.5)
        self.near(quantile(price, payload, 0.05), 0.0)
        self.near(quantile(price, payload, 0.95), 10.0)
        count = SimpleNamespace(lower_bound=-0.5, upper_bound=2.5, nominal_lower_bound=0.0)
        payload = {"continuous_cdf": [0.0, 0.2, 0.6, 0.9]}
        self.near(quantile(count, payload, 0.1), 0)
        self.near(quantile(count, payload, 0.5), 1)
        self.near(quantile(count, payload, 0.9), 2)


class ReferenceTests(unittest.TestCase):
    """The saved side of the comparison."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.folder = Path(cls._tmp.name)
        cls.items = make_exam(cls.folder)[1].forms[1]

    def test_every_accepted_calculation_is_checked_not_only_the_first(self) -> None:
        item = next(q for q in self.items if q.what == "number")
        payload = calculation_payload(item, item.accepted[0])
        mine = tuple(probabilities(item.question(), payload))
        edge = (0.0, *mine[1:-1], 0.0)
        wide = Reference(accepted=(edge, mine), plain=mine)
        cdf = [0.0]
        for p in edge[1:-1]:
            cdf.append(cdf[-1] + p / sum(edge))
        self.assertEqual(score(item, payload, wide).expected, 0.0)
        with self.assertRaisesRegex(ValueError, "no chance"):
            score(item, {"continuous_cdf": cdf}, wide)

    def test_a_later_reader_of_answers_does_not_move_the_references(self) -> None:
        path = self.folder / "references.json"
        before = load_references(path, self.items)
        with patch("past_exam.score.read_answer", side_effect=AssertionError("not read again")):
            self.assertEqual(load_references(path, self.items), before)
        item = self.items[0]
        self.assertEqual(build_references([item])[item.item_id], before.by_id[item.item_id])
        with self.assertRaises(FileExistsError):
            save_references(path, self.items, before.by_id)
        with self.assertRaisesRegex(ValueError, "does not belong"):
            load_references(path, [replace(item, title="Another question?", sha="other")])
        changed = self.folder / "changed.json"
        body = json.loads(path.read_text())
        body[item.item_id]["plain"][0] += 0.001
        changed.write_text(json.dumps(body))
        self.assertNotEqual(load_references(changed, self.items).sha, before.sha)


if __name__ == "__main__":
    unittest.main()
