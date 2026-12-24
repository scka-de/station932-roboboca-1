from __future__ import annotations

import json
import unittest
from datetime import UTC, datetime
from typing import Any

from forecasting_tools.data_models.multiple_choice_report import PredictedOptionList
from forecasting_tools.data_models.numeric_report import NumericDistribution
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    ConditionalQuestion,
    DateQuestion,
    DiscreteQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)

from agent.answer import AnswerError, answer_format, early_format, read_answer, read_early

VALID_REASONING = (
    "Starting from the recent base rate of 30 percent over the past five years, "
    "current indicators point slightly lower because little time remains."
)


class TestAnswer(unittest.TestCase):
    def _binary(self) -> BinaryQuestion:
        return BinaryQuestion(question_text="Will X happen?", id_of_question=1, id_of_post=10)

    def _mc(self, options: list[str]) -> MultipleChoiceQuestion:
        return MultipleChoiceQuestion(
            question_text="Pick one", id_of_question=2, id_of_post=20, options=options
        )

    def _numeric(
        self,
        *,
        open_lower: bool = False,
        open_upper: bool = True,
        lower: float = 0.0,
        upper: float = 100.0,
    ) -> NumericQuestion:
        return NumericQuestion(
            question_text="What number?",
            id_of_question=3,
            id_of_post=30,
            lower_bound=lower,
            upper_bound=upper,
            open_lower_bound=open_lower,
            open_upper_bound=open_upper,
            cdf_size=201,
        )

    def _discrete(self) -> DiscreteQuestion:
        return DiscreteQuestion(
            question_text="How many?",
            id_of_question=4,
            id_of_post=40,
            lower_bound=-0.5,
            upper_bound=10.5,
            open_lower_bound=False,
            open_upper_bound=False,
            cdf_size=12,
        )

    def _date(self, *, open_lower: bool = True, open_upper: bool = True) -> DateQuestion:
        return DateQuestion(
            question_text="When?",
            id_of_question=5,
            id_of_post=50,
            lower_bound=datetime(2027, 1, 1, tzinfo=UTC),
            upper_bound=datetime(2027, 12, 31, tzinfo=UTC),
            open_lower_bound=open_lower,
            open_upper_bound=open_upper,
            cdf_size=201,
        )

    def test_binary_values_and_errors(self) -> None:
        q = self._binary()
        self.assertAlmostEqual(
            read_answer({"reasoning": VALID_REASONING, "probability": 0.07}, q).prediction,  # type: ignore[arg-type]
            0.07,
            delta=1e-6,
        )
        self.assertAlmostEqual(
            read_answer({"reasoning": VALID_REASONING, "probability": 0.003}, q).prediction,  # type: ignore[arg-type]
            0.01,
            delta=1e-6,
        )
        self.assertAlmostEqual(
            read_answer({"reasoning": VALID_REASONING, "probability": 0.999}, q).prediction,  # type: ignore[arg-type]
            0.99,
            delta=1e-6,
        )
        self.assertAlmostEqual(
            read_answer({"reasoning": VALID_REASONING, "probability": "0.1"}, q).prediction,  # type: ignore[arg-type]
            0.1,
            delta=1e-6,
        )
        for bad in (0, 1, 7, True):
            with self.subTest(bad=bad), self.assertRaises(AnswerError):
                read_answer({"reasoning": VALID_REASONING, "probability": bad}, q)

    def test_multiple_choice_validation_and_floor(self) -> None:
        q3 = self._mc(["A", "B", "C"])
        with self.assertRaises(AnswerError) as ctx:
            read_answer({"reasoning": VALID_REASONING, "probabilities": {"A": 0.7, "B": 0.3}}, q3)
        self.assertIn("C", str(ctx.exception))

        ans3 = read_answer(
            {"reasoning": VALID_REASONING, "probabilities": {" a ": 0.7, "B": 0.3, "c": 0.0}},
            q3,
        )
        assert isinstance(ans3.prediction, PredictedOptionList)
        by_name3 = {o.option_name: o.probability for o in ans3.prediction.predicted_options}
        self.assertAlmostEqual(by_name3["A"], 0.6965, delta=1e-6)
        self.assertAlmostEqual(by_name3["B"], 0.2985, delta=1e-6)
        self.assertAlmostEqual(by_name3["C"], 0.005, delta=1e-6)

        q2 = self._mc(["A", "B"])
        with self.assertRaises(AnswerError):
            read_answer(
                {"reasoning": VALID_REASONING, "probabilities": {"A": 1.003, "B": -0.003}}, q2
            )

        q4 = self._mc(["A", "B", "C", "D"])
        ans4 = read_answer(
            {
                "reasoning": VALID_REASONING,
                "probabilities": {"A": 0.9, "B": 0.096, "C": 0.004, "D": 0.0},
            },
            q4,
        )
        assert isinstance(ans4.prediction, PredictedOptionList)
        by_name4 = {o.option_name: o.probability for o in ans4.prediction.predicted_options}
        self.assertAlmostEqual(by_name4["A"], 0.8945783, delta=1e-6)
        self.assertAlmostEqual(by_name4["B"], 0.0954217, delta=1e-6)
        self.assertAlmostEqual(by_name4["C"], 0.005, delta=1e-6)
        self.assertAlmostEqual(by_name4["D"], 0.005, delta=1e-6)

    def test_numeric_discrete_and_date(self) -> None:
        q_num = self._numeric(open_lower=False, open_upper=True)
        pcts = {
            "5": 10,
            "10": 20,
            "20": 30,
            "40": 40,
            "50": 50,
            "60": 60,
            "80": 70,
            "90": 80,
            "95": 90,
        }
        ans = read_answer({"reasoning": VALID_REASONING, "percentiles": pcts}, q_num)
        assert isinstance(ans.prediction, NumericDistribution)
        self.assertEqual(len(ans.prediction.get_cdf()), 201)

        # Closed upper bound violated
        q_closed = self._numeric(open_lower=False, open_upper=False)
        bad_hi = dict(pcts, **{"95": 120})
        with self.assertRaises(AnswerError):
            read_answer({"reasoning": VALID_REASONING, "percentiles": bad_hi}, q_closed)

        # Decreasing, missing key, all near 500
        bad_dec = dict(pcts, **{"40": 65})
        with self.assertRaises(AnswerError):
            read_answer({"reasoning": VALID_REASONING, "percentiles": bad_dec}, q_num)
        bad_miss = {k: v for k, v in pcts.items() if k != "5"}
        with self.assertRaises(AnswerError):
            read_answer({"reasoning": VALID_REASONING, "percentiles": bad_miss}, q_num)
        all_500 = {k: 500 + i * 0.01 for i, k in enumerate(pcts)}
        with self.assertRaises(AnswerError):
            read_answer({"reasoning": VALID_REASONING, "percentiles": all_500}, q_num)

        # Date edge case: p5 = p10 = lower_bound on open lower -> AnswerError, not ZeroDivisionError
        q_date = self._date(open_lower=True, open_upper=True)
        date_pcts = {
            "5": "2027-01-01",
            "10": "2027-01-01",
            "20": "2027-02-01",
            "40": "2027-03-01",
            "50": "2027-04-01",
            "60": "2027-05-01",
            "80": "2027-06-01",
            "90": "2027-07-01",
            "95": "2027-08-01",
        }
        with self.assertRaises(AnswerError):
            read_answer({"reasoning": VALID_REASONING, "percentiles": date_pcts}, q_date)

        # Discrete: 12 points, -0.5 to 10.5 closed
        q_disc = self._discrete()
        disc_1 = {
            "5": 1,
            "10": 1,
            "20": 2,
            "40": 2,
            "50": 3,
            "60": 3,
            "80": 4,
            "90": 5,
            "95": 6,
        }
        ans_d1 = read_answer({"reasoning": VALID_REASONING, "percentiles": disc_1}, q_disc)
        assert isinstance(ans_d1.prediction, NumericDistribution)
        self.assertEqual(len(ans_d1.prediction.get_cdf()), 12)

        disc_2 = dict.fromkeys(disc_1, 2)
        ans_d2 = read_answer({"reasoning": VALID_REASONING, "percentiles": disc_2}, q_disc)
        assert isinstance(ans_d2.prediction, NumericDistribution)
        self.assertEqual(len(ans_d2.prediction.get_cdf()), 12)

    def test_copied_example_rejected_for_every_type_and_unsupported_raises_type_error(self) -> None:
        for q in (
            self._binary(),
            self._mc(["A", "B"]),
            self._numeric(),
            self._discrete(),
            self._date(),
        ):
            fmt = answer_format(q)
            self.assertIn('"reasoning"', fmt)
            idx = fmt.index("Example: ") + len("Example: ")
            example_obj = json.loads(fmt[idx:])
            args = example_obj["args"]
            # Even if reasoning is padded to >= 50 chars, placeholder numbers/dates still fail
            args["reasoning"] = VALID_REASONING
            with self.subTest(qtype=type(q).__name__), self.assertRaises(AnswerError):
                read_answer(args, q)

        cq = ConditionalQuestion(
            question_text="Cond?",
            id_of_question=99,
            id_of_post=990,
            parent=self._binary(),
            child=self._binary(),
            question_yes=self._binary(),
            question_no=self._binary(),
        )
        with self.assertRaises(TypeError):
            read_answer({"reasoning": VALID_REASONING}, cq)

    def test_overflow_values_and_dates_raise_answer_error(self) -> None:
        with self.assertRaises(AnswerError):
            read_answer({"reasoning": VALID_REASONING, "probability": 10**400}, self._binary())

        q_date = self._date(open_lower=True, open_upper=True)
        bad_date_pcts = {
            "5": "0001-01-01T00:00:00+05:00",
            "10": "2027-02-01",
            "20": "2027-03-01",
            "40": "2027-04-01",
            "50": "2027-05-01",
            "60": "2027-06-01",
            "80": "2027-07-01",
            "90": "2027-08-01",
            "95": "2027-09-01",
        }
        with self.assertRaises(AnswerError):
            read_answer({"reasoning": VALID_REASONING, "percentiles": bad_date_pcts}, q_date)

    def test_discrete_answer_format_uses_nominal_bounds(self) -> None:
        q_disc = DiscreteQuestion(
            question_text="Count?",
            id_of_question=55,
            id_of_post=550,
            lower_bound=-0.5,
            upper_bound=10.5,
            nominal_lower_bound=0.0,
            nominal_upper_bound=10.0,
            open_lower_bound=False,
            open_upper_bound=False,
            cdf_size=12,
        )
        fmt = answer_format(q_disc)
        self.assertIn("lower=0.0 (closed)", fmt)
        self.assertIn("upper=10.0 (closed)", fmt)
        self.assertNotIn("-0.5", fmt)
        self.assertNotIn("10.5", fmt)

    def test_reasoning_length_boundary_49_refused_and_50_accepted(self) -> None:
        q = self._binary()
        with self.assertRaises(AnswerError):
            read_answer({"reasoning": "x" * 49, "probability": 0.4}, q)
        ans = read_answer({"reasoning": "x" * 50, "probability": 0.4}, q)
        self.assertEqual(len(ans.reasoning), 50)
        self.assertAlmostEqual(float(ans.prediction), 0.4, places=9)

    def test_percentile_key_spellings_bad_keys_and_duplicates(self) -> None:
        q_num = self._numeric(open_lower=False, open_upper=True, lower=0.0, upper=100.0)
        base_num = {
            "5": 10.0,
            "10": 20.0,
            "20": 30.0,
            "40": 40.0,
            "50": 50.0,
            "60": 60.0,
            "80": 70.0,
            "90": 80.0,
            "95": 90.0,
        }
        ref_num = read_answer({"reasoning": VALID_REASONING, "percentiles": base_num}, q_num)
        assert isinstance(ref_num.prediction, NumericDistribution)
        ref_num_cdf = [p.percentile for p in ref_num.prediction.get_cdf()]

        q_date = self._date(open_lower=True, open_upper=True)
        base_date = {
            "5": "2027-02-01",
            "10": "2027-03-01",
            "20": "2027-04-01",
            "40": "2027-05-01",
            "50": "2027-06-01",
            "60": "2027-07-01",
            "80": "2027-08-01",
            "90": "2027-09-01",
            "95": "2027-10-01",
        }
        ref_date = read_answer({"reasoning": VALID_REASONING, "percentiles": base_date}, q_date)
        assert isinstance(ref_date.prediction, NumericDistribution)
        ref_date_cdf = [p.percentile for p in ref_date.prediction.get_cdf()]

        def _transform_keys(mapping: dict[str, Any], style: str) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for k, v in mapping.items():
                if style == "ordinal":
                    out[f"{k}th"] = v
                elif style == "p_lower":
                    out[f"p{k}"] = v
                elif style == "p_upper":
                    out[f"P{k}"] = v
                elif style == "spaces":
                    out[f" {k} "] = v
                elif style == "percent":
                    out[f"{k}%"] = v
                elif style == "float":
                    out[f"{k}.0"] = v
                elif style == "zero_pad":
                    out[k.zfill(2)] = v
            return out

        for style in ("ordinal", "p_lower", "p_upper", "spaces", "percent", "float", "zero_pad"):
            with self.subTest(style=style):
                ans_n = read_answer(
                    {"reasoning": VALID_REASONING, "percentiles": _transform_keys(base_num, style)},
                    q_num,
                )
                assert isinstance(ans_n.prediction, NumericDistribution)
                self.assertEqual([p.percentile for p in ans_n.prediction.get_cdf()], ref_num_cdf)

                ans_d = read_answer(
                    {
                        "reasoning": VALID_REASONING,
                        "percentiles": _transform_keys(base_date, style),
                    },
                    q_date,
                )
                assert isinstance(ans_d.prediction, NumericDistribution)
                self.assertEqual([p.percentile for p in ans_d.prediction.get_cdf()], ref_date_cdf)

        for bad_key in ("0.05", "five", "105", "5thh"):
            with self.subTest(bad_key=bad_key):
                bad_map = {bad_key if k == "5" else k: v for k, v in base_num.items()}
                with self.assertRaises(AnswerError):
                    read_answer({"reasoning": VALID_REASONING, "percentiles": bad_map}, q_num)

        dup_map = {**base_num, "5th": 10.0}
        with self.assertRaises(AnswerError) as ctx_dup:
            read_answer({"reasoning": VALID_REASONING, "percentiles": dup_map}, q_num)
        self.assertIn("given twice", str(ctx_dup.exception))

    def test_numbers_written_as_text_accepted_and_ambiguous_strings_refused(self) -> None:
        q_bin = self._binary()
        for text_prob in ("0.04", " 0.04 "):
            ans_b = read_answer({"reasoning": VALID_REASONING, "probability": text_prob}, q_bin)
            self.assertAlmostEqual(float(ans_b.prediction), 0.04, delta=1e-6)  # type: ignore[arg-type]

        q_mc = self._mc(["A", "B"])
        ans_mc = read_answer(
            {"reasoning": VALID_REASONING, "probabilities": {"A": "0.7", "B": 0.3}}, q_mc
        )
        assert isinstance(ans_mc.prediction, PredictedOptionList)
        by_name = {o.option_name: o.probability for o in ans_mc.prediction.predicted_options}
        self.assertAlmostEqual(by_name["A"], 0.7, delta=1e-6)
        self.assertAlmostEqual(by_name["B"], 0.3, delta=1e-6)

        q_num = self._numeric(open_lower=False, open_upper=True, lower=0.0, upper=100.0)
        pcts_str = {
            "5": "12.5",
            "10": 20.0,
            "20": 30.0,
            "40": 40.0,
            "50": 50.0,
            "60": 60.0,
            "80": 70.0,
            "90": 80.0,
            "95": 90.0,
        }
        ans_num = read_answer({"reasoning": VALID_REASONING, "percentiles": pcts_str}, q_num)
        assert isinstance(ans_num.prediction, NumericDistribution)
        self.assertAlmostEqual(ans_num.prediction.declared_percentiles[0].value, 12.5, delta=1e-6)

        for bad in ("4%", "1,000", "1e3", ".5", "nan", "", True, "4"):
            with self.subTest(bad=bad), self.assertRaises(AnswerError):
                read_answer({"reasoning": VALID_REASONING, "probability": bad}, q_bin)

    def test_answer_format_by_class_placeholders_and_non_binary_omits_value(self) -> None:
        q_bin = self._binary()
        plain_bin = answer_format(q_bin)
        self.assertNotIn('"class"', plain_bin)
        self.assertNotIn('"start"', plain_bin)

        cls_bin = answer_format(q_bin, by_class=True)
        self.assertIn('"class"', cls_bin)
        self.assertIn('"start"', cls_bin)
        self.assertIn('"value"', cls_bin)
        self.assertLess(cls_bin.index('"class"'), cls_bin.index('"reasoning"'))
        self.assertLess(cls_bin.index('"start"'), cls_bin.index('"reasoning"'))
        self.assertIn('Also give "class" and "start", before "reasoning":', cls_bin)

        for non_bin in (self._mc(["A", "B"]), self._numeric(), self._discrete(), self._date()):
            with self.subTest(qtype=type(non_bin).__name__):
                cls_other = answer_format(non_bin, by_class=True)
                self.assertIn('"class"', cls_other)
                self.assertIn('"start"', cls_other)
                self.assertNotIn('"value"', cls_other)

    def test_early_format_and_read_early_all_types_and_why_handling(self) -> None:
        import re

        forbidden = re.compile(r"\b(new|news|schedule)\b", re.IGNORECASE)
        for q in (
            self._binary(),
            self._mc(["Alpha", "Beta"]),
            self._numeric(),
            self._discrete(),
            self._date(),
        ):
            with self.subTest(qtype=type(q).__name__):
                text = early_format(q)
                self.assertIsNone(forbidden.search(text), text)
                self.assertNotIn('"class"', text)
                self.assertNotIn('"start"', text)
                idx = text.index("Example: ") + len("Example: ")
                ex = json.loads(text[idx:])
                self.assertIn("estimate", ex)
                with self.assertRaises(AnswerError):
                    read_early(ex["estimate"], q, clean=lambda s: s)

        # Binary: 0.12 -> 0.12, 0.999 -> 0.99, reasoning two lines, why cut at 400, secret cleaned, non-str why -> 1 line
        q_bin = self._binary()
        a1 = read_early(
            {"probability": 0.12, "why": "  Polls   show\n12%  "}, q_bin, clean=lambda s: s
        )
        self.assertAlmostEqual(float(a1.prediction), 0.12, places=6)  # type: ignore[arg-type]
        self.assertEqual(
            a1.reasoning,
            "Early forecast: the run stopped before the final answer. This is the last valid "
            "estimate the model gave, after at least one search or page had returned a result.\n"
            "Main reason at that point: Polls show 12%",
        )
        self.assertIsNone(forbidden.search(a1.reasoning))

        a_hi = read_early({"probability": 0.999}, q_bin, clean=lambda s: s)
        self.assertAlmostEqual(float(a_hi.prediction), 0.99, places=6)  # type: ignore[arg-type]
        self.assertEqual(len(a_hi.reasoning.splitlines()), 1)

        a_long = read_early({"probability": 0.25, "why": "w" * 1000}, q_bin, clean=lambda s: s)
        why_line = a_long.reasoning.splitlines()[1]
        self.assertEqual(len(why_line.removeprefix("Main reason at that point: ")), 400)

        a_int_why = read_early({"probability": 0.25, "why": 5}, q_bin, clean=lambda s: s)
        self.assertEqual(len(a_int_why.reasoning.splitlines()), 1)

        a_secret = read_early(
            {"probability": 0.25, "why": "secret=TOPSECRET99"},
            q_bin,
            clean=lambda s: s.replace("TOPSECRET99", "[REDACTED]"),
        )
        self.assertNotIn("TOPSECRET99", a_secret.reasoning)
        self.assertIn("[REDACTED]", a_secret.reasoning)

        # Non-dict rejected
        for bad in ("12%", [0.5], None, 0.5):
            with self.assertRaises(AnswerError):
                read_early(bad, q_bin, clean=lambda s: s)

        # Multiple choice: 0.3 and 0.7
        q_mc = self._mc(["A", "B"])
        a_mc = read_early({"probabilities": {"A": 0.3, "B": 0.7}}, q_mc, clean=lambda s: s)
        assert isinstance(a_mc.prediction, PredictedOptionList)
        by_name = {o.option_name: o.probability for o in a_mc.prediction.predicted_options}
        self.assertAlmostEqual(by_name["A"], 0.3, places=6)
        self.assertAlmostEqual(by_name["B"], 0.7, places=6)

        # Numeric: 9 percentiles valid, 8 -> AnswerError
        q_num = self._numeric()
        pcts9 = {
            "5": 10,
            "10": 20,
            "20": 30,
            "40": 40,
            "50": 50,
            "60": 60,
            "80": 70,
            "90": 80,
            "95": 90,
        }
        a_num = read_early({"percentiles": pcts9}, q_num, clean=lambda s: s)
        assert isinstance(a_num.prediction, NumericDistribution)
        pcts8 = {k: v for k, v in pcts9.items() if k != "95"}
        with self.assertRaises(AnswerError):
            read_early({"percentiles": pcts8}, q_num, clean=lambda s: s)

        # Date: 9 dates valid
        q_date = self._date()
        dates9 = {
            "5": "2027-02-01",
            "10": "2027-03-01",
            "20": "2027-04-01",
            "40": "2027-05-01",
            "50": "2027-06-01",
            "60": "2027-07-01",
            "80": "2027-08-01",
            "90": "2027-09-01",
            "95": "2027-10-01",
        }
        a_date = read_early({"percentiles": dates9}, q_date, clean=lambda s: s)
        assert isinstance(a_date.prediction, NumericDistribution)


if __name__ == "__main__":
    unittest.main()
