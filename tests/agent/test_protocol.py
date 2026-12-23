from __future__ import annotations

import unittest

from agent.protocol import Action, BadAction, parse_action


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
        with self.assertRaises(BadAction) as ctx:
            parse_action(with_finish)
        self.assertIn("exactly one JSON object", str(ctx.exception))

        finish_first = '{"tool":"finish","args":{"probability":0.5}} {"tool":"web_search","args":{"query":"a"}}'
        with self.assertRaises(BadAction):
            parse_action(finish_first)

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


if __name__ == "__main__":
    unittest.main()
