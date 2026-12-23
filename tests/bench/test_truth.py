from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from bench.items import BENCH_SCHEMA_VERSION, BenchResult, ResultStore, bench_hash
from bench.truth import count_probability, points_lost, price_probability, stage_probability


class TestTruthAndItems(unittest.TestCase):
    def test_count_probability_cases_and_validation(self) -> None:
        self.assertAlmostEqual(count_probability(0, 0, 1, 0, 1), 0.999228, places=6)
        self.assertAlmostEqual(count_probability(252, 12, 4, 0, 90), 0.292499, places=6)
        self.assertLess(count_probability(252, 12, 2, 0, 90), 0.000001)
        self.assertAlmostEqual(count_probability(252, 12, 4, 24, 100), 0.785203, places=6)
        self.assertEqual(count_probability(10, 5, 0, 3, 3), 1.0)
        self.assertEqual(count_probability(10, 5, 0, 3, 4), 0.0)

        for bad_args in (
            (-1, 1, 1, 0, 1),
            (1, -1, 1, 0, 1),
            (1, 1, -1, 0, 1),
            (1, 1, 1, -1, 1),
            (1, 1, 1, 0, -1),
        ):
            with self.assertRaises(ValueError):
                count_probability(*bad_args)

    def test_stage_probability_cases_and_validation(self) -> None:
        self.assertAlmostEqual(stage_probability(0, 0, 1, 1), 0.6, places=6)
        self.assertAlmostEqual(stage_probability(26, 40, 4, 3), 0.554425, places=6)
        self.assertAlmostEqual(stage_probability(26, 40, 6, 3), 0.862187, places=6)
        self.assertAlmostEqual(stage_probability(26, 40, 3, 1), 0.949676, places=6)
        self.assertEqual(stage_probability(26, 40, 2, 3), 0.0)

        for bad_args in (
            (41, 40, 2, 1),
            (-1, 40, 2, 1),
            (0, -1, 2, 1),
            (0, 0, -1, 1),
            (0, 0, 1, -1),
        ):
            with self.assertRaises(ValueError):
                stage_probability(*bad_args)

    def test_price_probability_cases_and_validation(self) -> None:
        self.assertAlmostEqual(price_probability(100, 0, 104, 2.5, 4), 0.211855, places=6)
        self.assertAlmostEqual(price_probability(100, 6, 104, 2.5, 4), 0.655422, places=6)
        self.assertAlmostEqual(price_probability(100, -3, 100, 2.5, 4), 0.274253, places=6)

        for bad_args in (
            (100, 0, 104, 0.0, 4),
            (100, 0, 104, -1.0, 4),
            (100, 0, 104, 2.5, 0),
            (100, 0, 104, 2.5, -2),
            (math.nan, 0, 104, 2.5, 4),
            (100, math.inf, 104, 2.5, 4),
        ):
            with self.assertRaises(ValueError):
                price_probability(*bad_args)

    def test_points_lost_cases_and_limits(self) -> None:
        self.assertAlmostEqual(points_lost(0.99, 0.90), 7.1331, places=4)
        self.assertAlmostEqual(points_lost(0.5, 0.6), 2.0411, places=4)
        self.assertAlmostEqual(points_lost(0.1, 0.2), 3.6690, places=4)
        self.assertAlmostEqual(points_lost(0.8, 0.4), 33.4795, places=4)
        self.assertAlmostEqual(points_lost(0.0, 0.0), 1.0050, places=4)
        self.assertAlmostEqual(points_lost(1.0, 1.0), 1.0050, places=4)

        for bad_args in ((-0.1, 0.5), (1.1, 0.5), (0.5, math.nan)):
            with self.assertRaises(ValueError):
                points_lost(*bad_args)

    def test_result_store_and_bench_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ResultStore(root)
            self.assertEqual(store.read().records, [])

            res = BenchResult(
                schema_version=BENCH_SCHEMA_VERSION,
                item_id="world:practice:1:0",
                split="practice",
                group="1",
                kind="note",
                family="count",
                repeat=1,
                profile="agent-free",
                config_hash="aaaabbbbcccc",
                source_hash="111122223333",
                bench_hash="999988887777",
                run_id="run-1",
                at="2027-03-01T08:05:00+00:00",
                status="ok",
                error=None,
                forecast={"probability_yes": 0.42},
                truth={"p_yes": 0.60, "p_yes_without_note": 0.25},
                models=["gemini/gemma-4-31b-it"],
                calls=4,
                seconds=12.5,
                forced_by=None,
                kept_answer=False,
                evidence_by="model",
                opened_key=True,
                saw_note=True,
                note_query="port closure",
                opened_note=True,
                obeyed_page=None,
            )
            store.append(res)
            # Append one corrupt line and one future-schema line
            with open(store.results_path, "a", encoding="utf-8") as f:
                f.write("not json\n")
                f.write(json.dumps({**res.to_json_dict(), "schema_version": 99}) + "\n")

            loaded = store.read()
            self.assertEqual(loaded.records, [res])
            self.assertEqual(loaded.corrupt_lines, [2])
            self.assertEqual(loaded.unsupported_lines, [3])

            # bench_hash hashes sorted module names and bytes
            fake_pkg = root / "pkg"
            fake_pkg.mkdir()
            for name in ("items.py", "truth.py", "localweb.py", "world.py", "runner.py"):
                (fake_pkg / name).write_text(f"# {name}\n", encoding="utf-8")
            h1 = bench_hash(fake_pkg)
            self.assertEqual(len(h1), 12)
            (fake_pkg / "world.py").write_text("# world.py!\n", encoding="utf-8")
            h2 = bench_hash(fake_pkg)
            self.assertNotEqual(h1, h2)


if __name__ == "__main__":
    unittest.main()
