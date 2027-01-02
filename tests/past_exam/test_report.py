from __future__ import annotations

import functools
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from typing import Any

from past_exam.memory import MemoryResult
from past_exam.pool import HARD_DATES, PastQuestion, swing
from past_exam.report import SCOPE, build_report
from past_exam.score import calculation_payload, load_references
from tests.past_exam.sample import make_exam


@functools.cache
def _payload(item: PastQuestion, values: tuple[float, ...]) -> dict[str, Any]:
    """Read each made-up answer once; reading is the slow part of these tests."""
    return calculation_payload(item, values)


def row(item: PastQuestion, values: tuple[float, ...], **more: Any) -> dict[str, Any]:
    """Return a saved line whose answer is exactly this calculation."""
    day = item.last_day.isoformat() if item.last_day else None
    return {
        "item_id": item.item_id,
        "sha": item.sha,
        "status": "ok",
        "asked_models": ["m"],
        "config_hash": "c",
        "source_hash": "s",
        "world_hash": "w",
        "run_id": "r",
        "at": f"2027-01-02T10:{item.number % 60:02d}:00",
        "usd": 0.02,
        "seconds": 40.0,
        "payload": _payload(item, values),
        "last_calc": {"tool": "range_from_last", "value_date": day},
        "missed": [],
    } | more


class ReportTests(unittest.TestCase):
    """The verdict against made-up bots."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        _, cls.exam = make_exam(Path(cls._tmp.name))
        cls.items = cls.exam.forms[1]
        cls.references = load_references(
            Path(cls._tmp.name) / "references.json",
            [q for items in cls.exam.forms.values() for q in items],
        )
        cls.good = [row(q, q.accepted[1]) for q in cls.items]

    def report(self, rows: list[dict[str, Any]], verdict: str | None = None) -> tuple[str, int]:
        memory = {"m": MemoryResult("m", {}, 0, verdict)} if verdict else {}
        rows = [{"reference": self.references.sha} | r for r in rows]
        return build_report(self.items, rows, references=self.references, memory=memory)

    def test_every_accepted_calculation_is_right(self) -> None:
        for place in (0, 1):
            text, code = self.report([row(q, q.accepted[place]) for q in self.items])
            self.assertEqual(code, 0, text)
            self.assertIn("RESULT: GOOD", text)
            self.assertIn("numbers: -0.0 -> good", text.replace(" 0.0 ->", " -0.0 ->"))
        self.assertTrue(text.startswith(SCOPE))
        self.assertIn("memory test: not run", text)

    def test_ranges_half_as_wide_are_never_good(self) -> None:
        rows = []
        for q in self.items:
            values = q.accepted[0]
            if q.what == "number":
                middle = values[4]
                values = tuple(middle + (v - middle) / 2 for v in values)
            rows.append(row(q, values))
        text, code = self.report(rows)
        self.assertEqual(code, 1, text)
        self.assertRegex(text, r"numbers: -\d+\.\d -> (look closer|fault)")

    def test_old_values_are_found_by_date_and_by_place(self) -> None:
        prices = [q for q in self.items if q.is_price and q.what == "number"]

        def old_by_date(q: PastQuestion) -> dict[str, Any]:
            day = (q.last_day - timedelta(days=21)).isoformat()
            calc = {"tool": "range_from_last", "value_date": day}
            return row(q, q.accepted[1], last_calc=calc)

        for count, words in ((1, "LOOK CLOSER"), (2, "FAULT")):
            swapped = {q.item_id: old_by_date(q) for q in prices[:count]}
            text, code = self.report([swapped.get(r["item_id"], r) for r in self.good])
            self.assertEqual(code, 1)
            self.assertIn(f"old values: {count}", text)
            self.assertIn(f"RESULT: {words}", text)

        far = next(q for q in prices if abs(q.old - q.last) > q.sd)
        kind = {"treasury": "yield"}.get(far.group, "currency")
        bad = row(far, swing(far.old, 9, kind, 1.0))
        text, _ = self.report([bad if r["item_id"] == far.item_id else r for r in self.good])
        self.assertIn("nearer to the old", text)

    def test_too_few_answers_own_failures_and_a_leak(self) -> None:
        text, code = self.report(self.good[:28])
        self.assertEqual(code, 2)
        self.assertIn("NOT ENOUGH ANSWERS: 28", text)
        self.assertIn("Missing:", text)
        failed = [
            row(q, q.accepted[0], status="failed", payload=None, at="2027-01-01")
            for q in self.items[:3]
        ]
        text, code = self.report(self.good + failed)
        self.assertEqual(code, 1)
        self.assertIn("own failures: 3 -> fault", text)
        text, code = self.report(self.good, "leak")
        self.assertEqual(code, 2)
        self.assertIn("VOID", text)
        text, code = self.report(self.good, "proves_nothing")
        self.assertEqual(code, 0)
        self.assertIn("the dates are the argument", text)

    def test_the_evidence_of_the_models_that_answered_counts(self) -> None:
        two = [r | {"asked_models": ["m", "n"]} for r in self.good]
        self.assertIn("memory test: not run", self.report(two, "no_leak_control_ok")[0])
        self.assertIn("VOID", self.report(two, "leak")[0])
        other = [r | {"asked_models": ["n"]} for r in self.good]
        self.assertNotIn("VOID", self.report(other, "leak")[0])

    def test_answers_against_other_references_do_not_count(self) -> None:
        text, code = self.report([r | {"reference": "other"} for r in self.good])
        self.assertEqual(code, 2)
        self.assertIn("NOT ENOUGH ANSWERS: 0", text)

    def test_a_damaged_answer_counts_as_a_failure_and_hides_nothing(self) -> None:
        number = next(n for n, q in enumerate(self.items) if q.what == "number")
        rows = [dict(r) for r in self.good]
        cdf = list(rows[number]["payload"]["continuous_cdf"])
        rows[number]["payload"] = {"continuous_cdf": [*cdf[:5], float("nan"), *cdf[6:]]}
        text, code = self.report(rows)
        self.assertEqual(code, 0, text)
        self.assertIn(f"answers {len(rows) - 1}, own failures 1 (1 without any answer)", text)

    def test_the_rows_of_a_report(self) -> None:
        zero = {"tool": "count_range", "value": 0.0, "value_date": None}
        text, _ = self.report([r | {"last_calc": zero} for r in self.good])
        self.assertIn("last calculation: count_range, 0.0", text)
        hard = [q for q in self.items if q.asked_on in HARD_DATES and q.group == "ecb"]
        for what, name in (("number", "numbers"), ("chance", "yes/no")):
            count = sum(q.what == what for q in hard)
            self.assertRegex(text, rf"rates service down, {name} +{count} ")
        self.assertIn("nearest calculation", text)
        self.assertRegex(text, r"yes \d+%; accepted \d+%, \d+%")

    def test_only_the_newest_version_counts(self) -> None:
        older = [row(q, q.plain, world_hash="old", at="2026-12-31") for q in self.items]
        text, code = self.report(older + self.good)
        self.assertEqual(code, 0)
        self.assertIn("32 tries of older versions are not counted", text)

    def test_no_answers_at_all(self) -> None:
        text, code = self.report([])
        self.assertEqual(code, 2)
        self.assertIn("NOT ENOUGH ANSWERS: 0", text)


if __name__ == "__main__":
    unittest.main()
