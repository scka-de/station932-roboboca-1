from __future__ import annotations

import json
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

    def test_one_missing_last_brace_is_forgiven(self) -> None:
        finish = (
            '{"thought": "t", "tool": "finish", "args": {"reasoning": "r", "probability": 0.38}}'
        )
        self.assertEqual(parse_action(finish[:-1]), parse_action(finish))
        self.assertEqual(parse_action(f"```json\n{finish[:-1]}\n```"), parse_action(finish))

        # Two missing braces may hide a number that was cut short, and the others are not whole.
        for bad in (
            finish[:-2],
            finish[:-3],
            f"Here it is: {finish[:-1]}",
            '{"tool": "finish", "probability": 0.38',
            '{"reasoning": "r", "probability": 0.3',
        ):
            with self.subTest(bad=bad), self.assertRaises(BadAction):
                parse_action(bad)

    def test_final_answer_without_the_name_finish_is_read_as_finish(self) -> None:
        answer = {"class": "COUNT", "reasoning": "r", "percentiles": {"5": 1}}
        flat = parse_action(json.dumps({"thought": "t", "estimate": 0.2, **answer}))
        self.assertEqual(flat, Action(thought="t", tool="finish", args=answer, estimate=0.2))
        nested = parse_action(json.dumps({"thought": "t", "args": answer}))
        self.assertEqual(nested, Action(thought="t", tool="finish", args=answer))

        for bad in (
            {"thought": "t", "probability": 0.4},
            {"reasoning": " ", "probability": 0.4},
            {"reasoning": "r", "estimate": {"probability": 0.4}},
            {"reasoning": "r", "probability": 0.4, "percentiles": {"5": 1}},
            {"tool": "", "reasoning": "r", "probability": 0.4},
            {"tool": None, "reasoning": "r", "probability": 0.4},
            {"args": "x", "reasoning": "r", "probability": 0.4},
            {"args": {"reasoning": "r", "probability": 0.4}, "probability": 0.9},
            {"action": "web_search", "query": "q", "reasoning": "r", "probability": 0.4},
            {"name": "web_search", "args": {"reasoning": "r", "probability": 0.4}},
            {"args": {"query": "q", "reasoning": "r", "probability": 0.4}},
        ):
            with self.subTest(bad=bad), self.assertRaises(BadAction):
                parse_action(json.dumps(bad))
        # Inside other text it may be a draft, so it stays refused.
        with self.assertRaises(BadAction):
            parse_action("My draft: " + json.dumps(answer))

    def test_invalid_backslashes_are_read_instead_of_refused(self) -> None:
        cases = (
            (r"about \$10.4 billion", "about $10.4 billion"),
            (r"$\ge 4$", r"$\ge 4$"),
            (r"it\'s 5\%", "it's 5%"),
            (r"\usd", r"\usd"),
            # Valid escapes stay as they are, also right before a dollar sign.
            (r"a \"b\" \\$ \u20ac \/ c\nd", 'a "b" \\$ € / c\nd'),
        )
        for written, read in cases:
            with self.subTest(written=written):
                body = (
                    f'{{"thought":"{written}","tool":"web_search","args":{{"query":"{written}"}}}}'
                )
                expected = Action(thought=read, tool="web_search", args={"query": read})
                self.assertEqual(parse_action(body), expected)
                self.assertEqual(parse_action(f"```json\n{body}\n```"), expected)
                self.assertEqual(parse_action(f"Next step: {body} done"), expected)
                self.assertEqual(cut_after_first_action(body), (body, 0))

    def test_invalid_backslash_does_not_hide_the_first_of_two_actions(self) -> None:
        first = r'{"thought":"\$5","tool":"web_search","args":{"query":"a"}}'
        reply = first + '\n{"tool":"finish","args":{"probability":0.5}}'
        shown, cut = cut_after_first_action(reply)
        self.assertEqual(shown, first.replace("\\$", "$"))
        self.assertEqual(cut, 1)
        self.assertEqual(parse_action(reply), parse_action(shown))

        draft = r'{"tool":"finish","args":{"reasoning":"\$5","probability":0.5}}'
        with self.assertRaises(BadAction):
            parse_action(draft + "\n" + first)


if __name__ == "__main__":
    unittest.main()
