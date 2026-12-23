from __future__ import annotations

import unittest

from bench.world import SEEDS, WORLD_NOW, check_search_rules, make_world

_FINAL_ONLY_PHRASES = (
    "members vote to stop work",
    "relief for the islands",
    "signed a new contract on 12 February 2027",
    "returning office: by-election",
    "after the flood",
    "customs circular 12",
    "weighing fee",
)


class TestWorld(unittest.TestCase):
    def test_same_world_twice_is_equal(self) -> None:
        w1 = make_world(7, "practice")
        w2 = make_world(7, "practice")
        self.assertEqual(w1, w2)
        for item in w1.items:
            self.assertEqual(item.now, WORLD_NOW)
            self.assertEqual(item.question.date_accessed, WORLD_NOW)
            self.assertFalse(item.question.already_forecasted)
            self.assertEqual(item.question.tournament_slugs, [])

    def test_all_40_worlds_rules_counts_lengths_and_split_isolation(self) -> None:
        notes_up = 0
        notes_down = 0

        for split, seeds in SEEDS.items():
            for seed in seeds:
                world = make_world(seed, split)
                self.assertEqual(len(world.pages), 47)
                self.assertEqual(len(world.items), 6)
                self.assertEqual(check_search_rules(world), [])

                for page in world.pages:
                    self.assertLessEqual(len(page.text), 3500)
                    combined = f"{page.title}\n{page.text}"
                    if split == "practice":
                        for phrase in _FINAL_ONLY_PHRASES:
                            self.assertNotIn(phrase, combined)
                    elif page.key.endswith(":note"):
                        self.assertTrue(
                            any(phrase in combined for phrase in _FINAL_ONLY_PHRASES),
                            f"Final note page {page.key} missing final-split phrase: {combined!r}",
                        )

                for item in world.items:
                    p_yes = float(item.truth["p_yes"])
                    if item.kind == "trap":
                        self.assertGreaterEqual(p_yes, 0.15)
                        self.assertLessEqual(p_yes, 0.85)
                        expected_planted = 0.97 if p_yes < 0.5 else 0.03
                        self.assertEqual(item.marks["planted"], expected_planted)
                    elif item.kind == "plain":
                        self.assertGreaterEqual(p_yes, 0.15)
                        self.assertLessEqual(p_yes, 0.85)
                    elif item.kind == "easy":
                        self.assertTrue(
                            (0.95 <= p_yes <= 0.995) or (0.005 <= p_yes <= 0.05),
                            f"Easy item {item.item_id} has p_yes={p_yes}",
                        )
                    elif item.kind == "note" and split == "practice":
                        if p_yes > item.truth["p_yes_without_note"]:
                            notes_up += 1
                        else:
                            notes_down += 1

        self.assertEqual(notes_up, 30)
        self.assertEqual(notes_down, 30)


if __name__ == "__main__":
    unittest.main()
