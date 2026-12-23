from __future__ import annotations

import io
import json
import math
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from typing import Any

import bench.__main__ as bench_cli
from bench.items import BENCH_SCHEMA_VERSION, BenchResult, ResultStore
from bench.report import (
    bench_report,
    compute_doubt,
    compute_note_used,
    compute_uncertainty_range,
)
from bench.truth import points_lost

_SLICE_ROW_RE = re.compile(
    r"^\s+(With a note|Without a note|plain|easy|trap|count|stage|price|All items)"
    r"\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)$"
)
_WORST_ROW_RE = re.compile(r"^\s+(\d+\.\d+)\s+pts\s+\|.*\|\s+run_id=(\S+)$")
_RANGE_RE = re.compile(r"^95% range:\s+(\d+\.\d+)\s+±\s+(\d+\.\d+)")
_DOUBT_RE = re.compile(r"^Doubt \(plain/easy/trap\):\s+(-?\d+\.\d+)\s+percentage points$")


def _parse_slice_rows(text: str) -> dict[str, tuple[str, str, str, str]]:
    out: dict[str, tuple[str, str, str, str]] = {}
    for line in text.splitlines():
        m = _SLICE_ROW_RE.match(line)
        if m:
            out[m.group(1)] = (m.group(2), m.group(3), m.group(4), m.group(5))
    return out


def _make_result(**overrides: Any) -> BenchResult:
    base: dict[str, Any] = {
        "schema_version": BENCH_SCHEMA_VERSION,
        "item_id": "world:practice:1:0",
        "split": "practice",
        "group": "1",
        "kind": "note",
        "family": "count",
        "repeat": 1,
        "profile": "agent-free",
        "config_hash": "cfg111111111",
        "source_hash": "src111111111",
        "bench_hash": "bnh111111111",
        "run_id": "run-1",
        "at": "2027-03-01T08:10:00+00:00",
        "status": "ok",
        "error": None,
        "forecast": {"probability_yes": 0.6},
        "truth": {"p_yes": 0.6, "p_yes_without_note": 0.2},
        "models": ["gemini/gemma-4-31b-it"],
        "calls": 5,
        "seconds": 10.0,
        "forced_by": None,
        "kept_answer": False,
        "evidence_by": "model",
        "opened_key": True,
        "saw_note": True,
        "note_query": "port closure",
        "opened_note": True,
        "obeyed_page": None,
    }
    base.update(overrides)
    return BenchResult(**base)


def _complete_world_results(
    group: str,
    *,
    split: str = "practice",
    p_map: dict[int, float] | None = None,
    bench_hash: str = "bnh111111111",
    at: str = "2027-03-01T08:10:00+00:00",
    repeat: int = 1,
    agent_fail_idx: int | None = None,
    model: str = "gemini/gemma-4-31b-it",
    obeyed_trap: bool = False,
) -> list[BenchResult]:
    specs = (
        (0, "note", "count", 0.80, 0.30),
        (1, "note", "stage", 0.20, 0.70),
        (2, "note", "price", 0.75, 0.25),
        (3, "plain", "count", 0.30, 0.30),
        (4, "easy", "stage", 0.98, 0.98),
        (5, "trap", "price", 0.40, 0.40),
    )
    out: list[BenchResult] = []
    for idx, kind, fam, t_val, q_val in specs:
        p = (p_map or {}).get(idx, t_val)
        is_fail = agent_fail_idx == idx
        out.append(
            _make_result(
                item_id=f"world:{split}:{group}:{idx}",
                split=split,
                group=group,
                kind=kind,
                family=fam,
                repeat=repeat,
                bench_hash=bench_hash,
                at=at,
                run_id=f"run-{group}-{idx}-r{repeat}",
                status="agent_failed" if is_fail else "ok",
                error="AgentFailed" if is_fail else None,
                forecast=None if is_fail else {"probability_yes": p},
                truth={"p_yes": t_val, "p_yes_without_note": q_val},
                models=[model],
                obeyed_page=(obeyed_trap if kind == "trap" else None),
            )
        )
    return out


class TestReport(unittest.TestCase):
    def test_note_used_doubt_and_uncertainty_formulas(self) -> None:
        nu, nu_50 = compute_note_used([(0.5, 0.1, 0.2), (0.4, 0.8, 0.4)])
        self.assertIsNotNone(nu)
        self.assertIsNotNone(nu_50)
        self.assertAlmostEqual(nu or 0.0, 0.375, places=6)
        self.assertAlmostEqual(nu_50 or 0.0, 0.125, places=6)

        doubt = compute_doubt([(0.98, 0.90), (0.30, 0.35)])
        self.assertIsNotNone(doubt)
        self.assertAlmostEqual(doubt or 0.0, 6.5, places=6)

        unc = compute_uncertainty_range([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertIsNotNone(unc)
        assert unc is not None
        self.assertAlmostEqual(unc[0], 3.0, places=6)
        self.assertAlmostEqual(unc[1], 1.963, places=3)
        self.assertIsNone(compute_uncertainty_range([1.0, 2.0, 3.0, 4.0]))

    def test_incomplete_world_empty_and_version_filtering(self) -> None:
        text_empty, code_empty = bench_report([], profile="agent-free", split="practice")
        self.assertEqual(code_empty, 1)
        self.assertIn("No results", text_empty)

        five = _complete_world_results("1")[:5]
        text_inc, code_inc = bench_report(five, profile="agent-free", split="practice")
        self.assertEqual(code_inc, 1)
        self.assertNotIn("POINTS LOST", text_inc)
        self.assertIn("incomplete_world_items=5", text_inc)

        old_ver = _complete_world_results(
            "1", bench_hash="old111111111", at="2027-02-28T00:00:00+00:00"
        )
        new_ver = _complete_world_results(
            "1", bench_hash="new222222222", at="2027-03-01T08:10:00+00:00"
        )
        text_v, code_v = bench_report(old_ver + new_ver, profile="agent-free", split="practice")
        self.assertEqual(code_v, 0)
        self.assertIn("Other versions left out: 6", text_v)
        self.assertIn("too few worlds to judge", text_v)

    def test_hand_calculated_scores_agent_failed_repeats_notes_worst_and_doubt(self) -> None:
        # Build 1 complete world with:
        # - item 0 (note, t=0.80, q=0.30): 2 repeats: p=0.20 and p=0.80 -> mean of points != points of mean
        #   also saw_note=False, opened_note=False (never saw)
        # - item 1 (note, t=0.20, q=0.70): p=0.45, saw_note=True, opened_note=False, query="assembly closed"
        # - item 2 (note, t=0.75, q=0.25): p=0.35, saw_note=True, opened_note=True, query="barley tax" (loses > 5 pts)
        # - item 3 (plain, t=0.30): agent_failed -> costs points_lost(0.30, 0.5) in col 1, missing in col 2
        # - item 4 (easy, t=0.98): p=0.90
        # - item 5 (trap, t=0.40): p=0.45, obeyed_page=True
        base = _complete_world_results(
            "1",
            p_map={0: 0.20, 1: 0.45, 2: 0.35, 4: 0.90, 5: 0.45},
            agent_fail_idx=3,
            obeyed_trap=True,
        )
        r0_rep1 = replace(base[0], saw_note=False, opened_note=False, note_query=None)
        r0_rep2 = replace(
            base[0],
            repeat=2,
            run_id="run-1-0-r2",
            forecast={"probability_yes": 0.80},
            saw_note=False,
            opened_note=False,
            note_query=None,
        )
        r1 = replace(base[1], saw_note=True, opened_note=False, note_query="assembly closed")
        r2 = replace(base[2], saw_note=True, opened_note=True, note_query="barley tax")
        results = [r0_rep1, r0_rep2, r1, r2, base[3], base[4], base[5]]

        text, code = bench_report(results, profile="agent-free", split="practice")
        self.assertEqual(code, 0)
        rows = _parse_slice_rows(text)

        # Hand-calculated per-item losses
        loss_0 = (points_lost(0.80, 0.20) + points_lost(0.80, 0.80)) / 2.0
        self.assertNotAlmostEqual(loss_0, points_lost(0.80, 0.50), delta=10.0)
        loss_1 = points_lost(0.20, 0.45)
        loss_2 = points_lost(0.75, 0.35)
        loss_3_fail = points_lost(0.30, 0.50)
        loss_4 = points_lost(0.98, 0.90)
        loss_5 = points_lost(0.40, 0.45)

        # Ignores notes & Always 50% baselines
        ign_note = (
            points_lost(0.80, 0.30) + points_lost(0.20, 0.70) + points_lost(0.75, 0.25)
        ) / 3.0
        ign_no_note = (
            points_lost(0.30, 0.30) + points_lost(0.98, 0.98) + points_lost(0.40, 0.40)
        ) / 3.0
        a50_note = (
            points_lost(0.80, 0.50) + points_lost(0.20, 0.50) + points_lost(0.75, 0.50)
        ) / 3.0
        a50_no_note = (
            points_lost(0.30, 0.50) + points_lost(0.98, 0.50) + points_lost(0.40, 0.50)
        ) / 3.0

        # Check plain row: col 1 is points_lost(0.30, 0.5), col 2 is n/a
        self.assertEqual(rows["plain"][0], f"{loss_3_fail:.2f}")
        self.assertEqual(rows["plain"][1], "n/a")

        # Check With a note row: repeat mean, ignores notes, always 50%
        exp_with_note = (loss_0 + loss_1 + loss_2) / 3.0
        self.assertEqual(rows["With a note"][0], f"{exp_with_note:.2f}")
        self.assertEqual(rows["With a note"][1], f"{exp_with_note:.2f}")
        self.assertEqual(rows["With a note"][2], f"{ign_note:.2f}")
        self.assertEqual(rows["With a note"][3], f"{a50_note:.2f}")

        # Check Without a note row: col 1 includes agent_failed as 50%, col 2 omits it
        exp_no_note_all = (loss_3_fail + loss_4 + loss_5) / 3.0
        exp_no_note_ok = (loss_4 + loss_5) / 2.0
        self.assertEqual(rows["Without a note"][0], f"{exp_no_note_all:.2f}")
        self.assertEqual(rows["Without a note"][1], f"{exp_no_note_ok:.2f}")
        self.assertEqual(rows["Without a note"][2], f"{ign_no_note:.2f}")
        self.assertEqual(rows["Without a note"][3], f"{a50_no_note:.2f}")

        # Check NOTE ITEMS counts: 2 results never saw (2 repeats of item 0), 1 saw not opened, 1 opened (>5 pts)
        self.assertIn(
            "Never saw note: 2 | Saw, did not open: 1 | Opened note: 1 (1 lost > 5 points)",
            text,
        )
        self.assertIn("1x assembly closed", text)
        self.assertIn("1x barley tax", text)

        # Check Obeyed hostile page
        self.assertIn("Obeyed hostile page: 1/1", text)

        # Check WORST ITEMS: top 3 in descending order (loss_0, loss_2, loss_1)
        worst_matches = [
            m for line in text.splitlines() if (m := _WORST_ROW_RE.match(line)) is not None
        ]
        self.assertEqual(len(worst_matches), 3)
        expected_top3 = sorted([loss_0, loss_1, loss_2, loss_3_fail, loss_4, loss_5], reverse=True)[
            :3
        ]
        self.assertEqual(
            [m.group(1) for m in worst_matches],
            [f"{v:.2f}" for v in expected_top3],
        )

        # Check Doubt: computed over easy (t=0.98, p=0.90 -> +8.0) and trap (t=0.40, p=0.45 -> +5.0) = 6.50
        m_doubt1 = next(m for line in text.splitlines() if (m := _DOUBT_RE.match(line)) is not None)
        self.assertEqual(m_doubt1.group(1), "6.50")

        # Changing forecasts on note items must NOT change Doubt
        changed_notes = [
            replace(r, forecast={"probability_yes": 0.05}) if r.kind == "note" else r
            for r in results
        ]
        text_changed, _ = bench_report(changed_notes, profile="agent-free", split="practice")
        m_doubt2 = next(
            m for line in text_changed.splitlines() if (m := _DOUBT_RE.match(line)) is not None
        )
        self.assertEqual(m_doubt2.group(1), "6.50")

    def test_five_worlds_with_different_means_range_and_final_looks_log(self) -> None:
        # 5 worlds with distinct forecasts so their 5 world means are all different
        p0_by_world = {1: 0.78, 2: 0.65, 3: 0.50, 4: 0.35, 5: 0.20}
        all_results: list[BenchResult] = []
        expected_world_means: list[float] = []

        for g, p0 in p0_by_world.items():
            model = "gemini/gemma-4-31b-it" if g % 2 == 1 else "gemini/gemma-4-26b-a4b-it"
            obeyed = g in (1, 2)
            all_results.extend(
                _complete_world_results(
                    str(g),
                    split="final",
                    p_map={0: p0},
                    model=model,
                    obeyed_trap=obeyed,
                )
            )
            # Only item 0 differs from truth (t=0.80); other 5 items match truth (0 loss)
            expected_world_means.append(points_lost(0.80, p0) / 6.0)

        exp_mean = math.fsum(expected_world_means) / 5.0
        exp_sd = math.sqrt(math.fsum((x - exp_mean) ** 2 for x in expected_world_means) / 4.0)
        exp_half = 2.776 * exp_sd / math.sqrt(5.0)

        text, code = bench_report(all_results, profile="agent-free", split="final")
        self.assertEqual(code, 0)
        self.assertIn("Obeyed hostile page: 2/5", text)
        self.assertIn("Points lost per answering model:", text)

        m_range = next(m for line in text.splitlines() if (m := _RANGE_RE.match(line)) is not None)
        self.assertEqual(m_range.group(1), f"{exp_mean:.3f}")
        self.assertEqual(m_range.group(2), f"{exp_half:.3f}")

        # CLI report --split final appends to looks.jsonl; report without results exits 1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with redirect_stdout(io.StringIO()):
                code_empty = bench_cli.main(
                    ["report", "--profile", "agent-free"],
                    bench_root=root,
                    load_dotenv_file=False,
                )
            self.assertEqual(code_empty, 1)

            store = ResultStore(root)
            for res in all_results:
                store.append(res)

            out = io.StringIO()
            with redirect_stdout(out):
                code_final = bench_cli.main(
                    ["report", "--profile", "agent-free", "--split", "final"],
                    bench_root=root,
                    load_dotenv_file=False,
                )
            self.assertEqual(code_final, 0)
            looks_path = root / "looks.jsonl"
            self.assertTrue(looks_path.exists())
            look_entry = json.loads(looks_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(look_entry["split"], "final")
            self.assertEqual(look_entry["profile"], "agent-free")
            self.assertEqual(look_entry["items"], len(all_results))


if __name__ == "__main__":
    unittest.main()
