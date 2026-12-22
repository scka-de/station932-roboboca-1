from __future__ import annotations

import math
import unittest
from typing import Any, ClassVar

import numpy as np

from evaluation.records import SCHEMA_VERSION, ResolutionRecord
from evaluation.scores import (
    OutcomeProbability,
    Unscorable,
    baseline_score,
    brier,
    calibration_table,
    outcome_probability,
    paired_difference,
    resolution_to_bucket,
)
from forecast_log.records import UnsupportedSchemaError


def _make_resolution(
    resolution: str | None = "yes",
    *,
    status: str = "resolved",
    range_lower: float | None = None,
    range_upper: float | None = None,
) -> ResolutionRecord:
    return ResolutionRecord(
        schema_version=SCHEMA_VERSION,
        question_id=100,
        post_id=200,
        account="main",
        status=status,
        resolution=resolution,
        range_lower=range_lower,
        range_upper=range_upper,
        actual_close_time="2027-01-01T12:00:00+00:00",
        spot_scoring_time="2027-01-01T12:00:00+00:00",
        cp_reveal_time="2027-01-01T12:00:00+00:00",
        resolved_at="2027-01-02T00:00:00+00:00",
        score_data={},
        pulled_at="2027-01-02T01:00:00+00:00",
    )


class TestResolutionRecord(unittest.TestCase):
    def test_round_trip_and_validation(self) -> None:
        rec = _make_resolution("yes")
        data = rec.to_json_dict()
        data["future_field"] = 123
        self.assertEqual(ResolutionRecord.from_json_dict(data), rec)

        v2 = dict(rec.to_json_dict(), schema_version=2)
        with self.assertRaises(UnsupportedSchemaError):
            ResolutionRecord.from_json_dict(v2)

        missing = dict(rec.to_json_dict())
        del missing["question_id"]
        with self.assertRaises(KeyError):
            ResolutionRecord.from_json_dict(missing)


class TestBinaryAndMultipleChoiceScores(unittest.TestCase):
    def test_binary_official_values(self) -> None:
        out_80 = outcome_probability(
            "binary", {}, {"probability_yes": 0.8}, _make_resolution("yes")
        )
        self.assertAlmostEqual(baseline_score("binary", out_80), 67.8072, delta=1e-4)

        out_90 = outcome_probability(
            "binary", {}, {"probability_yes": 0.9}, _make_resolution("yes")
        )
        self.assertAlmostEqual(baseline_score("binary", out_90), 84.7997, delta=1e-4)

        out_no = outcome_probability("binary", {}, {"probability_yes": 0.9}, _make_resolution("no"))
        self.assertAlmostEqual(out_no.p, 0.1, delta=1e-9)
        self.assertAlmostEqual(baseline_score("binary", out_no), -232.1928, delta=1e-4)

    def test_multiple_choice_values(self) -> None:
        snap4 = {"options": ["A", "B", "C", "D"]}
        payload4 = {"probability_yes_per_category": {"A": 0.5, "B": 0.2, "C": 0.2, "D": 0.1}}
        out4 = outcome_probability("multiple_choice", snap4, payload4, _make_resolution("A"))
        self.assertAlmostEqual(out4.p, 0.5, delta=1e-9)
        self.assertAlmostEqual(baseline_score("multiple_choice", out4), 50.0, delta=1e-4)

        snap3 = {"options": ["A", "B", "C"]}
        payload3 = {"probability_yes_per_category": {"A": 0.1, "B": 0.4, "C": 0.5}}
        out3 = outcome_probability("multiple_choice", snap3, payload3, _make_resolution("A"))
        self.assertAlmostEqual(baseline_score("multiple_choice", out3), -109.5903, delta=1e-4)

    def test_multiple_choice_other_fallback(self) -> None:
        snap = {"options": ["A", "Other"]}
        payload = {"probability_yes_per_category": {"A": 0.6, "Other": 0.4}}
        out = outcome_probability("multiple_choice", snap, payload, _make_resolution("C"))
        self.assertAlmostEqual(out.p, 0.4, delta=1e-9)
        self.assertAlmostEqual(out.baseline_p, 0.5, delta=1e-9)
        self.assertAlmostEqual(
            baseline_score("multiple_choice", out),
            100.0 * math.log(0.4 * 2) / math.log(2),
            delta=1e-6,
        )


class TestContinuousScores(unittest.TestCase):
    C5: ClassVar[list[float]] = [0.05, 0.15, 0.40, 0.80, 0.95]
    C5_SNAP: ClassVar[dict[str, Any]] = {
        "lower_bound": 0.0,
        "upper_bound": 100.0,
        "open_lower_bound": True,
        "open_upper_bound": True,
        "zero_point": None,
        "cdf_size": 5,
    }

    def test_c5_all_buckets(self) -> None:
        cases = [
            ("0", 1, 0.10, -40.5465),
            ("25", 1, 0.10, -40.5465),
            ("26", 2, 0.25, 5.2680),
            ("60", 3, 0.40, 28.7682),
            ("100", 4, 0.15, -20.2733),
            ("-1", 0, 0.05, 0.0),
            ("below_lower_bound", 0, 0.05, 0.0),
            ("101", 5, 0.05, 0.0),
            ("above_upper_bound", 5, 0.05, 0.0),
        ]
        for res_str, expected_bucket, expected_p, expected_score in cases:
            with self.subTest(res=res_str):
                bucket = resolution_to_bucket(
                    res_str,
                    lower=0.0,
                    upper=100.0,
                    zero_point=None,
                    n_inbound=4,
                    is_date=False,
                )
                self.assertEqual(bucket, expected_bucket)
                out = outcome_probability(
                    "numeric",
                    self.C5_SNAP,
                    {"continuous_cdf": self.C5},
                    _make_resolution(res_str),
                )
                self.assertAlmostEqual(out.p, expected_p, delta=1e-9)
                self.assertAlmostEqual(baseline_score("numeric", out), expected_score, delta=1e-4)

    def test_log_scale_and_edge(self) -> None:
        self.assertEqual(
            resolution_to_bucket(
                "10.5", lower=1.0, upper=1000.0, zero_point=0.0, n_inbound=3, is_date=False
            ),
            2,
        )
        self.assertEqual(
            resolution_to_bucket(
                "100", lower=1.0, upper=1000.0, zero_point=0.0, n_inbound=3, is_date=False
            ),
            2,
        )
        self.assertEqual(
            resolution_to_bucket(
                "500", lower=1.0, upper=1000.0, zero_point=0.0, n_inbound=3, is_date=False
            ),
            3,
        )
        # Edge rounding: raw x == upper must map to N, not N + 1
        self.assertEqual(
            resolution_to_bucket(
                "1000000",
                lower=10.0,
                upper=1e6,
                zero_point=0.0,
                n_inbound=200,
                is_date=False,
            ),
            200,
        )

    def test_official_continuous_and_pmf_arithmetic(self) -> None:
        snap = {
            "lower_bound": 0.0,
            "upper_bound": 10.0,
            "open_lower_bound": False,
            "open_upper_bound": False,
            "zero_point": None,
            "cdf_size": 3,
        }
        cdf = [0.0, 1.0 / (2.0 * math.e), 1.0]
        out = outcome_probability("numeric", snap, {"continuous_cdf": cdf}, _make_resolution("2.0"))
        self.assertAlmostEqual(baseline_score("numeric", out), -50.0, delta=1e-4)

        # PMF arithmetic check for +50 case (e/2 over baseline 0.5)
        self.assertAlmostEqual(
            baseline_score("numeric", OutcomeProbability(p=math.e / 2.0, baseline_p=0.5)),
            50.0,
            delta=1e-4,
        )

    def test_discrete_and_date(self) -> None:
        cdf = [0.0, 0.1, 0.3, 0.7, 1.0]
        disc_snap = {
            "lower_bound": -0.5,
            "upper_bound": 3.5,
            "open_lower_bound": False,
            "open_upper_bound": False,
            "zero_point": None,
            "cdf_size": 5,
        }
        out_d = outcome_probability(
            "discrete", disc_snap, {"continuous_cdf": cdf}, _make_resolution("2")
        )
        self.assertAlmostEqual(out_d.p, 0.4, delta=1e-9)
        self.assertAlmostEqual(baseline_score("discrete", out_d), 23.5002, delta=1e-4)

        date_snap = {
            "lower_bound": 1798761600.0,  # 2027-01-01T00:00:00Z
            "upper_bound": 1799107200.0,  # 2027-01-05T00:00:00Z
            "open_lower_bound": False,
            "open_upper_bound": False,
            "zero_point": None,
            "cdf_size": 5,
        }
        out_dt = outcome_probability(
            "date",
            date_snap,
            {"continuous_cdf": cdf},
            _make_resolution("2027-01-03T12:00:00Z"),
        )
        self.assertAlmostEqual(out_dt.p, 0.4, delta=1e-9)
        self.assertAlmostEqual(baseline_score("date", out_dt), 23.5002, delta=1e-4)

    def test_uniform_open_both_scores_zero(self) -> None:
        cdf = np.linspace(0.05, 0.95, 201).tolist()
        snap = {
            "lower_bound": 0.0,
            "upper_bound": 100.0,
            "open_lower_bound": True,
            "open_upper_bound": True,
            "zero_point": None,
            "cdf_size": 201,
        }
        for res_str in ("-10", "50", "110"):
            out = outcome_probability(
                "numeric", snap, {"continuous_cdf": cdf}, _make_resolution(res_str)
            )
            self.assertAlmostEqual(baseline_score("numeric", out), 0.0, delta=1e-9)


class TestDifferencesBrierCalibrationAndUnscorable(unittest.TestCase):
    def test_paired_difference_and_repeats(self) -> None:
        self.assertAlmostEqual(paired_difference("binary", 0.4, 0.6), 40.5465, delta=1e-4)
        self.assertAlmostEqual(paired_difference("numeric", 0.25, 0.40), 23.5002, delta=1e-4)

        # Repeated runs: average ln p within variant
        p_b_geom = math.exp(0.5 * (math.log(0.6) + math.log(0.8)))
        self.assertAlmostEqual(paired_difference("binary", 0.5, p_b_geom), 32.6163, delta=1e-4)

        with self.assertRaises(ValueError):
            paired_difference("binary", 0.0, 0.5)
        with self.assertRaises(ValueError):
            paired_difference("unknown", 0.4, 0.6)

    def test_brier_and_calibration(self) -> None:
        vals = [brier(0.8, True), brier(0.3, False), brier(0.6, False)]
        self.assertAlmostEqual(sum(vals) / len(vals), 0.163333, delta=1e-6)

        self.assertEqual(calibration_table([]), [])
        table = calibration_table([(0.15, False), (0.19, True), (0.85, True), (1.0, True)])
        self.assertEqual(len(table), 3)
        self.assertEqual(table[0][0], 1)
        self.assertEqual(table[0][1], 2)
        self.assertAlmostEqual(table[0][2], 0.17, delta=1e-9)
        self.assertAlmostEqual(table[0][3], 0.5, delta=1e-9)
        self.assertEqual(table[2][0], 9)

    def test_unscorable_reasons(self) -> None:
        cases = [
            ("conditional", {}, None, _make_resolution("yes"), "unsupported_type"),
            (
                "binary",
                {},
                {"probability_yes": 0.5},
                _make_resolution("annulled", status="annulled"),
                "annulled",
            ),
            (
                "binary",
                {},
                {"probability_yes": 0.5},
                _make_resolution("ambiguous", status="resolved"),
                "annulled",
            ),
            (
                "binary",
                {},
                {"probability_yes": 0.5},
                _make_resolution(None, status="hidden"),
                "hidden",
            ),
            (
                "binary",
                {},
                {"probability_yes": 0.5},
                _make_resolution(None, status="open"),
                "not_resolved",
            ),
            (
                "numeric",
                {
                    "lower_bound": 0.0,
                    "upper_bound": 10.0,
                    "open_lower_bound": False,
                    "open_upper_bound": False,
                    "cdf_size": 3,
                },
                {"continuous_cdf": [0.0, 0.5, 1.0]},
                _make_resolution("5", range_lower=4.0, range_upper=6.0),
                "range_resolution",
            ),
            ("binary", {}, None, _make_resolution("yes"), "no_payload"),
            ("binary", {}, {"probability_yes": 0.0001}, _make_resolution("yes"), "invalid_payload"),
            ("binary", {}, {"probability_yes": 0.5}, _make_resolution("maybe"), "bad_resolution"),
            (
                "multiple_choice",
                {},
                {"probability_yes_per_category": {"A": 0.6, "B": 0.4}},
                _make_resolution("Z"),
                "bad_resolution",
            ),
            (
                "numeric",
                {"cdf_size": 3, "open_lower_bound": False, "open_upper_bound": False},
                {"continuous_cdf": [0.0, 0.5, 1.0]},
                _make_resolution("5"),
                "bad_resolution",
            ),
            (
                "numeric",
                {
                    "lower_bound": 0.0,
                    "upper_bound": 10.0,
                    "open_lower_bound": False,
                    "open_upper_bound": False,
                    "cdf_size": 3,
                },
                {"continuous_cdf": [0.0, 0.5, 1.0]},
                _make_resolution("not-a-number"),
                "bad_resolution",
            ),
        ]
        for qtype, snap, payload, res, expected_reason in cases:
            with self.subTest(expected=expected_reason):
                with self.assertRaises(Unscorable) as ctx:
                    outcome_probability(qtype, snap, payload, res)
                self.assertEqual(ctx.exception.reason, expected_reason)


if __name__ == "__main__":
    unittest.main()
