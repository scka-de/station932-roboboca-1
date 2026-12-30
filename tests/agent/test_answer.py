from __future__ import annotations

import asyncio
import json
import random
import unittest
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

from forecasting_tools.data_models.multiple_choice_report import PredictedOptionList
from forecasting_tools.data_models.numeric_report import NumericDistribution, NumericReport
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    ConditionalQuestion,
    DateQuestion,
    DiscreteQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)

from agent.answer import (
    AnswerError,
    FadedDistribution,
    answer_format,
    early_format,
    read_answer,
    read_early,
)
from agent.tails import tail_points
from forecast_log.records import (
    member_value,
    payload_problems,
    prediction_to_payload,
    question_snapshot,
)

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

    def _long_date(self, *, open_upper: bool = True) -> DateQuestion:
        """A date range of five years whose lower part is already in the past."""
        return DateQuestion(
            question_text="When will it end?",
            id_of_question=6,
            id_of_post=60,
            lower_bound=datetime(2022, 5, 29, tzinfo=UTC),
            upper_bound=datetime(2027, 5, 28, tzinfo=UTC),
            open_lower_bound=False,
            open_upper_bound=open_upper,
            cdf_size=201,
        )

    @staticmethod
    def _pcts(*values: Any) -> dict[str, Any]:
        keys = ("5", "10", "20", "40", "50", "60", "80", "90", "95")
        return dict(zip(keys, values, strict=True))

    def _read(self, question: Any, *values: Any) -> NumericDistribution:
        args = {"reasoning": VALID_REASONING, "percentiles": self._pcts(*values)}
        prediction = read_answer(args, question).prediction
        assert isinstance(prediction, NumericDistribution)
        return prediction

    def test_dates_stacked_on_an_open_bound_are_refused_and_dates_beyond_it_work(self) -> None:
        # A real answer: "15% before the close", yet p20 to p95 on the last day inside
        q = self._long_date()
        last = "2027-05-27"
        with self.assertRaises(AnswerError) as ctx:
            self._read(q, "2027-02-28", "2027-04-15", *[last] * 7)
        message = str(ctx.exception)
        self.assertIn("p20 to p95 are stacked on the open upper bound 2027-05-28", message)
        self.assertLessEqual(len(message), 300)

        beyond = ["2027-06-15", "2027-10-01", "2028-01-01", "2028-04-01", "2029-01-01"]
        cdf = self._read(
            q, "2027-02-28", "2027-04-15", *beyond, "2030-01-01", "2031-01-01"
        ).get_cdf()
        self.assertGreater(1 - cdf[-1].percentile, 0.75)
        self.assertLess(cdf[180].percentile, 0.07)

        # All on one day beyond the bound is a clear answer too
        cdf_far = self._read(q, "2027-02-28", "2027-04-15", *["2030-01-01"] * 7).get_cdf()
        self.assertGreater(1 - cdf_far[-1].percentile, 0.75)

        # A closed bound may hold a pile: nothing can lie beyond it
        self._read(self._long_date(open_upper=False), "2027-01-01", "2027-03-01", *[last] * 7)

        # Short range: the last day is wider than one step of the grid (0.15 days)
        q_short = DateQuestion(
            question_text="When?",
            id_of_question=7,
            id_of_post=70,
            lower_bound=datetime(2027, 1, 1, tzinfo=UTC),
            upper_bound=datetime(2027, 1, 31, tzinfo=UTC),
            open_lower_bound=False,
            open_upper_bound=True,
            cdf_size=201,
        )
        days = ["2027-01-10", "2027-01-15", "2027-01-20", "2027-01-25", "2027-01-28", "2027-01-29"]
        with self.assertRaises(AnswerError):
            self._read(q_short, *days, *["2027-01-30"] * 3)

    def test_numbers_stacked_on_an_open_bound_are_refused(self) -> None:
        q = self._numeric(open_lower=True, open_upper=True)
        rising = (10, 20, 30, 40, 50, 60)
        with self.assertRaises(AnswerError) as ctx:
            self._read(q, *rising, 99.6, 99.8, 100)
        self.assertIn("p80 to p95 are stacked on the open upper bound 100.0", str(ctx.exception))
        with self.assertRaises(AnswerError) as ctx_low:
            self._read(q, 0, 0.1, 0.4, 40, 50, 60, 70, 80, 90)
        self.assertIn("p5 to p20 are stacked on the open lower bound 0.0", str(ctx_low.exception))

        # Two at the edge, or values just outside it, are normal answers
        self._read(q, *rising, 80, 99.8, 100)
        self._read(q, *rising, 99, 99.2, 99.4)
        self._read(q, *rising, 101, 105, 110)

        # Discrete: one step is one real outcome, so a pile there is a normal answer
        q_disc = self._discrete().model_copy(update={"open_upper_bound": True})
        self._read(q_disc, 8, 9, 10, 10, 10, 10, 10, 10, 10)

    def test_edge_of_a_log_scaled_range_matches_the_library(self) -> None:
        q = self._numeric(open_lower=True, open_upper=True, lower=1.0, upper=1000.0)
        q = q.model_copy(update={"zero_point": 0.0})
        cdf = self._read(q, 2, 4, 8, 20, 40, 80, 200, 400, 600).get_cdf()
        # Last step: 1000 / 1000 ** (1 / 200) = 966.05
        self.assertAlmostEqual(cdf[-2].value, 966.05, places=2)
        with self.assertRaises(AnswerError):
            self._read(q, 2, 4, 8, 20, 40, 80, 967, 980, 990)
        self._read(q, 2, 4, 8, 20, 40, 80, 940, 950, 960)

    def test_format_explains_open_bounds_only_where_there_are_any(self) -> None:
        note = "An open bound is not a limit"
        fmt_date = answer_format(self._long_date())
        self.assertIn(note, fmt_date)
        self.assertIn("p50 and all higher percentiles must be later than 2027-05-28", fmt_date)
        self.assertIn("does not happen in time", fmt_date)
        self.assertNotIn("earlier than", fmt_date)

        fmt_num = answer_format(self._numeric(open_lower=True, open_upper=False))
        self.assertIn("p50 and all lower percentiles must be below 0.0", fmt_num)
        self.assertNotIn("does not happen in time", fmt_num)

        for q in (self._long_date(open_upper=False), self._discrete(), self._binary()):
            self.assertNotIn(note, answer_format(q))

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


class TestFadingEnds(unittest.TestCase):
    """Cases A1 to A4, A6 and A7: fading ends through `read_answer`."""

    NOW = datetime(2026, 12, 29, tzinfo=UTC)
    B = (30, 34, 40, 47, 50, 53, 60, 66, 70)
    DATES = (
        "2027-03-15",
        "2027-05-20",
        "2027-08-01",
        "2027-12-01",
        "2028-03-01",
        "2028-07-01",
        "2029-04-01",
        "2030-06-01",
        "2032-01-01",
    )

    def _numeric(self, **kwargs: Any) -> NumericQuestion:
        spec: dict[str, Any] = {
            "question_text": "What number?",
            "id_of_question": 3,
            "id_of_post": 30,
            "lower_bound": 0.0,
            "upper_bound": 100.0,
            "open_lower_bound": True,
            "open_upper_bound": True,
            "cdf_size": 201,
        }
        spec.update(kwargs)
        return NumericQuestion(**spec)

    def _past_question(self) -> DateQuestion:
        return DateQuestion(
            question_text="When?",
            id_of_question=5,
            id_of_post=50,
            lower_bound=datetime(2022, 5, 29, tzinfo=UTC),
            upper_bound=datetime(2027, 5, 27, tzinfo=UTC),
            open_lower_bound=False,
            open_upper_bound=True,
            cdf_size=201,
        )

    def _answer(self, values: Sequence[Any], question: Any, **kwargs: Any) -> Any:
        percentiles = dict(
            zip(("5", "10", "20", "40", "50", "60", "80", "90", "95"), values, strict=True)
        )
        return read_answer(
            {"reasoning": VALID_REASONING, "percentiles": percentiles}, question, **kwargs
        )

    def _sent(self, prediction: Any, question: Any) -> list[float]:
        from forecasting_tools.data_models.numeric_report import NumericReport

        final = asyncio.run(NumericReport.aggregate_predictions([prediction], question))
        return [p.percentile for p in final.get_cdf()]

    def _past_share(self, cdf: list[float], question: DateQuestion) -> float:
        lower, upper = question.lower_bound.timestamp(), question.upper_bound.timestamp()
        place = (self.NOW.timestamp() - lower) / (upper - lower) * 200
        index = int(place)
        return cdf[index] * (1 - (place - index)) + cdf[index + 1] * (place - index)

    def test_a1_numbers_fade(self) -> None:
        q = self._numeric()
        ans = self._answer(self.B, q)
        self.assertEqual(ans.tails, "added")
        cdf = [p.percentile for p in ans.prediction.get_cdf()]
        picks = [0, 20, 40, 60, 100, 160, 200]
        want = [0.01088, 0.01624, 0.0216, 0.0534, 0.5, 0.9784, 0.98912]
        for i, w in zip(picks, want, strict=True):
            self.assertAlmostEqual(cdf[i], w, delta=5e-4)
        sent = self._sent(ans.prediction, q)
        want_sent = [0.01175, 0.01804, 0.02434, 0.05676, 0.5, 0.97566, 0.98825]
        for i, w in zip(picks, want_sent, strict=True):
            self.assertAlmostEqual(sent[i], w, delta=5e-4)
        with patch("agent.answer.tail_points", return_value=([], [])):
            plain = self._answer(self.B, q)
        self.assertEqual(plain.tails, "none")
        plain_cdf = [p.percentile for p in plain.prediction.get_cdf()]
        self.assertAlmostEqual(plain_cdf[0], 0.0257, delta=5e-4)
        self.assertAlmostEqual(plain_cdf[20], 0.03493, delta=5e-4)

    def test_a2_the_past_of_a_date_shrinks(self) -> None:
        q = self._past_question()
        ans = self._answer(self.DATES, q, now=self.NOW)
        self.assertEqual(ans.tails, "added")
        cdf = [p.percentile for p in ans.prediction.get_cdf()]
        self.assertAlmostEqual(self._past_share(cdf, q), 0.0153, delta=5e-4)
        self.assertAlmostEqual(
            self._past_share(self._sent(ans.prediction, q), q), 0.0243, delta=5e-4
        )
        self.assertAlmostEqual(cdf[200], 0.11838, delta=5e-4)
        plain = self._answer(self.DATES, q)
        plain_cdf = [p.percentile for p in plain.prediction.get_cdf()]
        self.assertAlmostEqual(self._past_share(plain_cdf, q), 0.0565, delta=5e-4)
        self.assertAlmostEqual(plain_cdf[200], 0.11838, delta=5e-4)

    def test_a3_failures_send_the_plain_curve(self) -> None:
        q = self._numeric()
        with patch("agent.answer.tail_points", side_effect=ValueError("boom")):
            with self.assertLogs("agent.answer", level="WARNING") as logs:
                failed = self._answer(self.B, q)
        self.assertEqual(failed.tails, "failed")
        self.assertEqual(len(logs.records), 1)
        self.assertNotIn("boom", logs.output[0])
        wrong_order = ([(0.02, 20.0), (0.01, 22.0)], [])
        with patch("agent.answer.tail_points", return_value=wrong_order):
            with self.assertLogs("agent.answer", level="WARNING"):
                failed = self._answer(self.B, q)
        self.assertEqual(failed.tails, "failed")
        self.assertNotIsInstance(failed.prediction, FadedDistribution)
        with patch("agent.answer.tail_points", return_value=([], [])):
            plain = self._answer(self.B, q)
        self.assertEqual(
            [p.percentile for p in failed.prediction.get_cdf()],
            [p.percentile for p in plain.prediction.get_cdf()],
        )

    def test_a_bad_payload_sends_the_plain_curve(self) -> None:
        """The first check is the plain curve's, the second the faded one's: only that one fails."""
        with patch("agent.answer.payload_problems", side_effect=[[], ["too steep"]]) as check:
            with self.assertLogs("agent.answer", level="WARNING"):
                ans = self._answer(self.B, self._numeric())
        self.assertEqual(check.call_count, 2)
        self.assertEqual(ans.tails, "failed")
        self.assertNotIsInstance(ans.prediction, FadedDistribution)

    def test_counted_outcomes_reach_two_outcomes_far(self) -> None:
        """Repeated percentiles must not starve the outcome next to them."""
        q = DiscreteQuestion(
            question_text="How many?",
            id_of_question=4,
            id_of_post=40,
            lower_bound=-0.5,
            upper_bound=10.5,
            open_lower_bound=False,
            open_upper_bound=True,
            cdf_size=12,
        )
        with patch("agent.answer.tail_points", wraps=tail_points) as points:
            ans = self._answer((2, 2, 2, 3, 3, 4, 5, 6, 7), q)
        self.assertEqual(ans.tails, "added")
        self.assertEqual(points.call_args.kwargs["outcomes"], 11)
        cdf = [p.percentile for p in ans.prediction.get_cdf()]
        self.assertAlmostEqual(cdf[2] - cdf[1], 0.0209, delta=5e-4)

    def test_a4_random_answers_never_fail(self) -> None:
        rng = random.Random(4)
        accepted = 0
        for _ in range(100):
            kind = rng.choice(("linear", "log", "discrete", "date"))
            open_lower, open_upper = rng.random() < 0.5, rng.random() < 0.5
            kwargs = {"open_lower_bound": open_lower, "open_upper_bound": open_upper}
            if kind == "discrete":
                size = rng.randint(4, 101)
                q: Any = DiscreteQuestion(
                    question_text="How many?",
                    id_of_question=4,
                    id_of_post=40,
                    lower_bound=-0.5,
                    upper_bound=size - 1.5,
                    cdf_size=size,
                    **kwargs,
                )
                lo, hi = -0.5, size - 1.5
            elif kind == "date":
                q = DateQuestion(
                    question_text="When?",
                    id_of_question=5,
                    id_of_post=50,
                    lower_bound=datetime(2025, 1, 1, tzinfo=UTC),
                    upper_bound=datetime(2030, 1, 1, tzinfo=UTC),
                    cdf_size=201,
                    **kwargs,
                )
                lo, hi = q.lower_bound.timestamp(), q.upper_bound.timestamp()
            else:
                lo, hi = (1.0, 1000.0) if kind == "log" else (0.0, 100.0)
                q = self._numeric(
                    lower_bound=lo,
                    upper_bound=hi,
                    zero_point=0.0 if kind == "log" else None,
                    **kwargs,
                )
            span = hi - lo
            low_edge = lo - 0.3 * span if open_lower else lo
            high_edge = hi + 0.3 * span if open_upper else hi
            raw = sorted(rng.uniform(low_edge, high_edge) for _ in range(9))
            if kind == "discrete" or rng.random() < 0.2:
                raw = [float(round(v)) for v in raw]
            if kind == "date":
                values: list[Any] = [datetime.fromtimestamp(v, UTC).isoformat() for v in raw]
            else:
                values = raw
            now = self.NOW if kind == "date" else None
            try:
                ans = self._answer(values, q, now=now)
            except AnswerError:
                with patch("agent.answer.tail_points", return_value=([], [])):
                    with self.assertRaises(AnswerError):
                        self._answer(values, q, now=now)
                continue
            accepted += 1
            self.assertNotEqual(ans.tails, "failed", (kind, values))
            with patch("agent.answer.tail_points", return_value=([], [])):
                today = self._answer(values, q, now=now)
            self.assertEqual(
                ans.prediction.declared_percentiles, today.prediction.declared_percentiles
            )
            snapshot = question_snapshot(q)
            self.assertEqual(
                payload_problems(prediction_to_payload(ans.prediction, q), snapshot), []
            )
            sent = asyncio.run(NumericReport.aggregate_predictions([ans.prediction], q))
            self.assertEqual(payload_problems(prediction_to_payload(sent, q), snapshot), [])
        self.assertGreater(accepted, 60)

    def test_a6_percentiles_stay_the_models_through_the_report(self) -> None:
        q = self._numeric()
        faded = self._answer(self.B, q)
        with patch("agent.answer.tail_points", return_value=([], [])):
            plain = self._answer(self.B, q)
        self.assertIsInstance(faded.prediction, FadedDistribution)
        member = member_value(faded.prediction)
        self.assertEqual(len(member["percentiles"]), 9)  # type: ignore[index]
        readable = NumericReport.make_readable_prediction(faded.prediction)
        self.assertEqual(readable.count("chance of value below"), 9)
        final = asyncio.run(
            NumericReport.aggregate_predictions([faded.prediction, plain.prediction], q)
        )
        self.assertEqual(len(final.get_cdf()), 201)

    def test_a7_a_date_without_now_stays_as_today(self) -> None:
        q = self._past_question()
        ans = self._answer(self.DATES, q)
        self.assertEqual(ans.tails, "none")
        self.assertNotIsInstance(ans.prediction, FadedDistribution)
        naive_now = self.NOW.replace(tzinfo=None)
        with_naive = self._answer(self.DATES, q, now=naive_now)
        self.assertEqual(with_naive.tails, "added")
        early = read_early(
            {
                "percentiles": dict(
                    zip(
                        ("5", "10", "20", "40", "50", "60", "80", "90", "95"),
                        self.DATES,
                        strict=True,
                    )
                ),
                "why": "Official schedule.",
            },
            q,
            clean=lambda s: s,
            now=self.NOW,
        )
        self.assertEqual(early.tails, "added")

    def test_faded_distribution_copy_and_fallback(self) -> None:
        q = self._numeric()
        faded = self._answer(self.B, q)
        assert isinstance(faded.prediction, FadedDistribution)
        first = faded.prediction.get_cdf()
        first[0].percentile = 0.9
        self.assertAlmostEqual(faded.prediction.get_cdf()[0].percentile, 0.01088, delta=5e-4)
        without_curve = FadedDistribution(
            **{name: getattr(faded.prediction, name) for name in NumericDistribution.model_fields}
        )
        self.assertEqual(len(without_curve.get_cdf()), 201)
        self.assertAlmostEqual(without_curve.get_cdf()[0].percentile, 0.0257, delta=5e-4)

    def test_yes_no_has_no_tails(self) -> None:
        q = BinaryQuestion(question_text="Will X happen?", id_of_question=1, id_of_post=10)
        ans = read_answer({"reasoning": VALID_REASONING, "probability": 0.3}, q)
        self.assertIsNone(ans.tails)

    def test_raw_percentiles_kept_only_for_numeric_and_discrete(self) -> None:
        q_num = self._numeric(open_lower=True, open_upper=True)
        beyond_repeats = (30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 95.0, 120.0, 120.0)
        ans_num = self._answer(beyond_repeats, q_num)
        self.assertEqual(ans_num.percentiles, beyond_repeats)
        # Library shifts repeated values beyond open bound onto the bound, proving percentiles kept raw values.
        assert isinstance(ans_num.prediction, NumericDistribution)
        self.assertNotEqual(
            tuple(p.value for p in ans_num.prediction.declared_percentiles),
            beyond_repeats,
        )

        q_date = self._past_question()
        ans_date = self._answer(self.DATES, q_date, now=self.NOW)
        self.assertIsNone(ans_date.percentiles)

        q_bin = BinaryQuestion(question_text="Will X happen?", id_of_question=1, id_of_post=10)
        ans_bin = read_answer({"reasoning": VALID_REASONING, "probability": 0.4}, q_bin)
        self.assertIsNone(ans_bin.percentiles)


if __name__ == "__main__":
    unittest.main()
