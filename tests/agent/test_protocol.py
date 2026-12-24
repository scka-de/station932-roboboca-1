from __future__ import annotations

import unittest

from agent.protocol import Action, BadAction, cut_after_first_action, parse_action


class TestProtocol(unittest.TestCase):
    def test_fenced_json(self) -> None:
        reply = '```json\n{"tool":"finish","args":{"probability":0.1}}\n```'
        action = parse_action(reply)
        self.assertEqual(action, Action(thought="", tool="finish", args={"probability": 0.1}))

    def test_text_around_json(self) -> None:
        reply = 'I think {x} so {"thought":"a","tool":"fred_search","args":{"text":"oil"}} ok'
        action = parse_action(reply)
        self.assertEqual(
            action,
            Action(thought="a", tool="fred_search", args={"text": "oil"}),
        )

    def test_two_objects_non_finish_and_finish(self) -> None:
        two_tools = '{"tool":"web_search","args":{"query":"a"}}\n{"tool":"open_page","args":{"url":"https://x.org"}}'
        action = parse_action(two_tools)
        self.assertEqual(action.tool, "web_search")

        with_finish = '{"tool":"web_search","args":{"query":"a"}}\n{"tool":"finish","args":{"probability":0.5}}'
        action_sf = parse_action(with_finish)
        self.assertEqual(action_sf.tool, "web_search")
        self.assertEqual(action_sf.args, {"query": "a"})

        finish_first = '{"tool":"finish","args":{"probability":0.5}} {"tool":"web_search","args":{"query":"a"}}'
        with self.assertRaises(BadAction) as ctx:
            parse_action(finish_first)
        self.assertIn("exactly one JSON object", str(ctx.exception))

    def test_cut_after_first_action_and_parse_action_cases(self) -> None:
        s = '{"tool":"web_search","args":{"query":"a"}}'
        f = '{"tool":"finish","args":{"probability":0.5}}'
        b = '{"tool":"web_search","args":[]}'

        # S\nF and S\nS -> cut to S, 1; parse_action returns web_search
        for raw in (f"{s}\n{f}", f"{s}\n{s}"):
            with self.subTest(raw=raw):
                self.assertEqual(cut_after_first_action(raw), (s, 1))
                self.assertEqual(parse_action(raw).tool, "web_search")

        # Single action with trailing junk or text -> unchanged, 0; web_search
        for raw in (s, f"{s}]}}", f"{s} Search returned nothing."):
            with self.subTest(raw=raw):
                self.assertEqual(cut_after_first_action(raw), (raw, 0))
                self.assertEqual(parse_action(raw).tool, "web_search")

        # F S and FF -> cut to F, 1; BadAction
        for raw in (f"{f} {s}", f"{f}{f}"):
            with self.subTest(raw=raw):
                self.assertEqual(cut_after_first_action(raw), (f, 1))
                with self.assertRaises(BadAction) as ctx:
                    parse_action(raw)
                self.assertIn("exactly one JSON object", str(ctx.exception))

        # BF -> cut to B, 1; BadAction about args
        self.assertEqual(cut_after_first_action(f"{b}{f}"), (b, 1))
        with self.assertRaises(BadAction) as ctx_b:
            parse_action(f"{b}{f}")
        self.assertIn("args", str(ctx_b.exception))

        # Two code fences, S in the first and F in the second -> first fence up to end of S, 1
        two_fences = f"```json\n{s}\n```\n\n```json\n{f}\n```"
        self.assertEqual(cut_after_first_action(two_fences), (f"```json\n{s}", 1))
        self.assertEqual(parse_action(two_fences).tool, "web_search")

        # One code fence with S\nF -> same cut, 1
        one_fence = f"```json\n{s}\n{f}\n```"
        self.assertEqual(cut_after_first_action(one_fence), (f"```json\n{s}", 1))
        self.assertEqual(parse_action(one_fence).tool, "web_search")

        # Empty text and non-JSON -> unchanged, 0; BadAction
        for raw in ("", "not json"):
            with self.subTest(raw=raw):
                self.assertEqual(cut_after_first_action(raw), (raw, 0))
                with self.assertRaises(BadAction):
                    parse_action(raw)

    def test_missing_args_defaults_to_empty_dict(self) -> None:
        action = parse_action('{"tool":"web_search"}')
        self.assertEqual(action, Action(thought="", tool="web_search", args={}))

    def test_bad_inputs_raise_bad_action(self) -> None:
        bad_cases = [
            "",
            "   ",
            "[1]",
            '{"tool":3}',
            '{"tool":"a","args":[]}',
            '{"tool":"finish","args":{"probability":NaN}}',
            '{"tool":"finish","args":{"probability":Infinity}}',
            '{"tool":"finish","args":{"probability":-Infinity}}',
            '{"thought": 123, "tool": "a", "args": {}}',
        ]
        for raw in bad_cases:
            with self.subTest(raw=raw), self.assertRaises(BadAction):
                parse_action(raw)

    def test_literal_newline_inside_json_string_accepted(self) -> None:
        reply = (
            '{"thought": "done", "tool": "finish", '
            '"args": {"reasoning": "Line one of reasoning.\nLine two of reasoning with details.", '
            '"probability": 0.42}}'
        )
        action = parse_action(reply)
        self.assertEqual(action.tool, "finish")
        self.assertIn("\n", action.args["reasoning"])
        self.assertEqual(action.args["probability"], 0.42)
        self.assertIsNone(action.estimate)

    def test_action_carries_raw_estimate_without_validating_it(self) -> None:
        raw_obj = '{"thought":"t","estimate":{"probability":0.12,"why":"ok"},"tool":"web_search","args":{"query":"a"}}'
        act = parse_action(raw_obj)
        self.assertEqual(act.estimate, {"probability": 0.12, "why": "ok"})

        raw_bad_est = '{"tool":"open_page","estimate":"12%","args":{"url":"https://e.org"}}'
        act_str = parse_action(raw_bad_est)
        self.assertEqual(act_str.estimate, "12%")

        raw_list_est = '{"tool":"open_page","estimate":[1,2],"args":{"url":"https://e.org"}}'
        act_list = parse_action(raw_list_est)
        self.assertEqual(act_list.estimate, [1, 2])


if __name__ == "__main__":
    unittest.main()
