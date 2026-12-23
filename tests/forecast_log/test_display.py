from __future__ import annotations

import math
import os
import re
import unittest
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

from forecast_log import (
    SCHEMA_VERSION,
    ForecastRecord,
    LlmCall,
    MemberEntry,
    RunTotals,
    clean_for_terminal,
    describe_forecast,
    describe_reasoning,
    redact,
    run_totals,
)


def _make_record(**overrides: Any) -> ForecastRecord:
    base: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "record_id": "rec-1",
        "run_id": "run-1",
        "variant": "agent-free",
        "account": "main",
        "config_hash": "0123456789ab",
        "source_hash": "fedcba987654",
        "question_id": 1001,
        "post_id": 2001,
        "question_type": "binary",
        "question": {
            "title": "Will the bridge open this year?",
            "page_url": "https://www.metaculus.com/questions/2001",
        },
        "already_forecasted": False,
        "started_at": "2027-01-01T00:00:00+00:00",
        "predicted_at": "2027-01-01T00:01:00+00:00",
        "finished_at": "2027-01-01T00:01:05+00:00",
        "status": "ok",
        "error": None,
        "research": [],
        "members": [],
        "members_configured": 1,
        "members_used": 1,
        "aggregation": "single",
        "payload": {"probability_yes": 0.1},
        "payload_problems": [],
        "publish": False,
        "submit_status": "dry_run",
        "submitted_at": None,
        "submit_error": None,
        "comment_status": "dry_run",
        "cost_usd": None,
        "llm_calls": None,
    }
    base.update(overrides)
    return ForecastRecord(**base)


def _make_call(**overrides: Any) -> LlmCall:
    base: dict[str, Any] = {
        "role": "default",
        "member": 0,
        "member_try": 1,
        "model": "gemini/gemma-4-31b-it",
        "response_model": "gemini/gemma-4-31b-it",
        "provider": "gemini",
        "link": 0,
        "attempt": 1,
        "started_at": "2027-01-01T00:00:01+00:00",
        "seconds": 2.0,
        "outcome": "ok",
        "finish_reason": "stop",
        "http_status": 200,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "reply_sha256": None,
        "error": None,
        "cost_usd": None,
        "cost_source": "assumed_free",
        "reasoning_tokens": None,
    }
    base.update(overrides)
    return LlmCall(**base)


def _make_member(**overrides: Any) -> MemberEntry:
    base: dict[str, Any] = {
        "status": "ok",
        "value": {"probability_yes": 0.1},
        "research_sha256": None,
        "reasoning_sha256": None,
        "seconds": 5.0,
        "error_stage": None,
        "error": None,
        "member": 0,
        "model": "gemini/gemma-4-31b-it",
        "link": 0,
        "tries": 1,
        "earlier_errors": None,
    }
    base.update(overrides)
    return MemberEntry(**base)


def _extract_p_values(line: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for match in re.finditer(r"(P\d+)\s+(-?\d+(?:,\d+)*(?:\.\d+)?)", line):
        out[match.group(1)] = float(match.group(2).replace(",", ""))
    return out


class TestDisplay(unittest.TestCase):
    def test_cdf_linear_open_log_and_discrete(self) -> None:
        # Linear CDF: [0, .1, .3, .6, .9, 1], 0 to 50 -> 5, 17.5, 26.6667, 35, 45
        rec_lin = _make_record(
            question_type="numeric",
            question={
                "title": "Linear numeric?",
                "lower_bound": 0.0,
                "upper_bound": 50.0,
                "zero_point": None,
                "unit": None,
            },
            payload={"continuous_cdf": [0.0, 0.1, 0.3, 0.6, 0.9, 1.0]},
        )
        lines_lin = describe_forecast(rec_lin)
        fc_lin = next(ln for ln in lines_lin if ln.startswith("FORECAST (dry_run):"))
        vals_lin = _extract_p_values(fc_lin)
        for key, expected in (
            ("P5", 5.0),
            ("P25", 17.5),
            ("P50", 26.6667),
            ("P75", 35.0),
            ("P95", 45.0),
        ):
            self.assertAlmostEqual(vals_lin[key], expected, delta=1e-3)

        # Open bounds: [.1, .2, .4, .6, .7, .8], 0 to 50 -> below 0, 12.5, 25, 45, above 50
        rec_open = _make_record(
            question_type="numeric",
            question={
                "title": "Open numeric?",
                "lower_bound": 0.0,
                "upper_bound": 50.0,
                "zero_point": None,
                "unit": None,
            },
            payload={"continuous_cdf": [0.1, 0.2, 0.4, 0.6, 0.7, 0.8]},
        )
        lines_open = describe_forecast(rec_open)
        fc_open = next(ln for ln in lines_open if ln.startswith("FORECAST (dry_run):"))
        self.assertIn("P5 below 0", fc_open)
        self.assertIn("P25 12.5", fc_open)
        self.assertIn("P50 25", fc_open)
        self.assertIn("P75 45", fc_open)
        self.assertIn("P95 above 50", fc_open)
        self.assertIn("Outside the range: 10.0% below 0, 20.0% above 50", lines_open)

        # Log scale: [0, .25, .5, .75, 1], 1 to 1000, zero_point 0
        rec_log = _make_record(
            question_type="numeric",
            question={
                "title": "Log numeric?",
                "lower_bound": 1.0,
                "upper_bound": 1000.0,
                "zero_point": 0.0,
                "unit": None,
            },
            payload={"continuous_cdf": [0.0, 0.25, 0.5, 0.75, 1.0]},
        )
        lines_log = describe_forecast(rec_log)
        fc_log = next(ln for ln in lines_log if ln.startswith("FORECAST (dry_run):"))
        vals_log = _extract_p_values(fc_log)
        for key, expected in (
            ("P5", 1.41254),
            ("P25", 5.62341),
            ("P50", 31.6228),
            ("P75", 177.828),
            ("P95", 707.946),
        ):
            self.assertAlmostEqual(vals_log[key], expected, delta=1e-3)

        # Small discrete: linear CDF, -0.5 to 4.5, nominal 0 to 4
        rec_sdisc = _make_record(
            question_type="discrete",
            question={
                "title": "Small discrete?",
                "lower_bound": -0.5,
                "upper_bound": 4.5,
                "nominal_lower_bound": 0.0,
                "nominal_upper_bound": 4.0,
                "zero_point": None,
                "unit": None,
            },
            payload={"continuous_cdf": [0.0, 0.1, 0.3, 0.6, 0.9, 1.0]},
        )
        lines_sd = describe_forecast(rec_sdisc)
        self.assertIn(
            "FORECAST (dry_run): 0 10.0% | 1 20.0% | 2 30.0% | 3 30.0% | 4 10.0%",
            lines_sd,
        )
        self.assertIn("Outside the range: 0.0% below 0, 0.0% above 4", lines_sd)

        # Large discrete: 14 points i/13, -0.5 to 12.5 -> P5 0, P25 3, P50 6, P75 9, P95 12
        rec_ldisc = _make_record(
            question_type="discrete",
            question={
                "title": "Large discrete?",
                "lower_bound": -0.5,
                "upper_bound": 12.5,
                "nominal_lower_bound": 0.0,
                "nominal_upper_bound": 12.0,
                "zero_point": None,
                "unit": None,
            },
            payload={"continuous_cdf": [i / 13.0 for i in range(14)]},
        )
        lines_ld = describe_forecast(rec_ldisc)
        self.assertIn(
            "FORECAST (dry_run): P5 0 | P25 3 | P50 6 | P75 9 | P95 12",
            lines_ld,
        )

    def test_date_cdf_and_model_said(self) -> None:
        lo = datetime(2026, 1, 1, tzinfo=UTC).timestamp()
        hi = datetime(2027, 12, 31, tzinfo=UTC).timestamp()
        p50 = datetime(2027, 6, 20, tzinfo=UTC).timestamp()
        rec_date = _make_record(
            question_type="date",
            question={
                "title": "When will the bridge open?",
                "page_url": "https://www.metaculus.com/questions/11111",
                "lower_bound": lo,
                "upper_bound": hi,
                "zero_point": None,
            },
            payload={"continuous_cdf": [0.0, 0.3, 0.686]},
            members=[
                _make_member(
                    value={"percentiles": [[0.05, lo], [0.5, p50], [0.95, hi]]},
                )
            ],
        )
        lines = describe_forecast(rec_date)
        fc = next(ln for ln in lines if ln.startswith("FORECAST (dry_run):"))
        self.assertIn("P75 after 2027-12-31", fc)
        self.assertIn("P95 after 2027-12-31", fc)
        self.assertIn("Outside the range: 0.0% before 2026-01-01, 31.4% after 2027-12-31", lines)
        self.assertIn("MODEL SAID: P5 2026-01-01 | P50 2027-06-20 | P95 2027-12-31", lines)

    def test_bad_cdfs_never_raise(self) -> None:
        bad_cases = [
            ({"continuous_cdf": [0.0, math.nan, 1.0]}, {"lower_bound": 0.0, "upper_bound": 10.0}),
            ({"continuous_cdf": [0.0, 0.6, 0.4, 1.0]}, {"lower_bound": 0.0, "upper_bound": 10.0}),
            ({"continuous_cdf": [0.5]}, {"lower_bound": 0.0, "upper_bound": 10.0}),
            ({"continuous_cdf": [0.0, 1.0]}, {"lower_bound": 5.0, "upper_bound": 5.0}),
            ({"continuous_cdf": [0.0, 1.0]}, {"lower_bound": None, "upper_bound": 10.0}),
        ]
        for payload, q_meta in bad_cases:
            with self.subTest(payload=payload, q_meta=q_meta):
                rec = _make_record(question_type="numeric", question=q_meta, payload=payload)
                lines = describe_forecast(rec)
                self.assertIn("FORECAST: could not be shown", lines)

    def test_number_and_percentage_formatting(self) -> None:
        from forecast_log.display import _fmt_number, _fmt_pct

        self.assertEqual(_fmt_number(2500000), "2,500,000")
        self.assertEqual(_fmt_number(99999.5), "99999.5")
        self.assertEqual(_fmt_number(1234.5), "1234.5")
        self.assertEqual(_fmt_number(0.5), "0.5")
        self.assertEqual(_fmt_number(1234.5, "USD"), "1234.5 USD")
        self.assertEqual(_fmt_pct(-0.0), "0.0%")

    def test_multiple_choice_ordering_and_ties(self) -> None:
        rec = _make_record(
            question_type="multiple_choice",
            payload={"probability_yes_per_category": {"B": 0.3, "C": 0.3, "A": 0.4}},
        )
        lines = describe_forecast(rec)
        self.assertIn("FORECAST (dry_run): A 40.0% | B 30.0% | C 30.0%", lines)

    def test_members_sorting_multi_member_reasoning_and_status_cases(self) -> None:
        # Multi-member binary saved out of order + member None
        rec_multi = _make_record(
            question_type="binary",
            members_configured=5,
            members_used=4,
            payload={"probability_yes": 0.10},
            members=[
                _make_member(member=2, value={"probability_yes": 0.05}, reasoning_sha256="sha2"),
                _make_member(member=0, value={"probability_yes": 0.15}, reasoning_sha256="sha0"),
                _make_member(member=3, value={"probability_yes": 0.02}, reasoning_sha256="sha3"),
                _make_member(member=1, status="error", value=None, reasoning_sha256=None),
                _make_member(member=4, value={"probability_yes": 0.30}, reasoning_sha256="sha4"),
                _make_member(member=None, value={"probability_yes": 0.25}, reasoning_sha256="shaq"),
            ],
        )
        fc_lines = describe_forecast(rec_multi)
        self.assertIn("FORECAST (dry_run): 10.0%", fc_lines)
        self.assertIn(
            "Members: 0 15.0% | 1 none | 2 5.0% | 3 2.0% | 4 30.0% | ? 25.0%",
            fc_lines,
        )
        rs_lines = describe_reasoning(rec_multi, lambda sha: "unused")
        self.assertEqual(
            rs_lines[0],
            "REASONING: not shown for 5 members. Saved in texts/:",
        )
        self.assertIn("member 0 sha0.txt", rs_lines[1])
        self.assertIn("member 2 sha2.txt", rs_lines[1])
        self.assertIn("member 4 sha4.txt", rs_lines[1])
        self.assertIn("member ? shaq.txt", rs_lines[1])

        # Live but failed (comment failed after forecast submitted)
        rec_live_fail = _make_record(
            status="failed",
            submit_status="submitted",
            payload={"probability_yes": 0.3},
            error="CommentError: comment post failed",
            submit_error="HTTP 400 comment rejected",
        )
        lines_lf = describe_forecast(rec_live_fail)
        self.assertIn("FORECAST (submitted): 30.0%", lines_lf)
        self.assertIn("Error: CommentError: comment post failed", lines_lf)
        self.assertIn("Submit error: HTTP 400 comment rejected", lines_lf)

        # Failed with no payload and 1000-char error
        rec_fail = _make_record(
            status="failed",
            payload=None,
            error="E" * 1000,
        )
        lines_fail = describe_forecast(rec_fail)
        self.assertIn("FORECAST: none", lines_fail)
        err_line = next(ln for ln in lines_fail if ln.startswith("Error: "))
        self.assertEqual(len(err_line), len("Error: ") + 300)

        # Conditional: status ok, payload None
        rec_cond = _make_record(question_type="conditional", status="ok", payload=None)
        self.assertIn(
            "FORECAST: not shown for this question type",
            describe_forecast(rec_cond),
        )

        # Refusable payload_problems
        rec_warn = _make_record(payload_problems=["probability_yes 0.0 is outside [0.001, 0.999]"])
        self.assertIn(
            "WARNING: Metaculus would refuse this forecast: probability_yes 0.0 is outside [0.001, 0.999]",
            describe_forecast(rec_warn),
        )

    def test_run_totals_free_reported_and_no_details(self) -> None:
        # Free run: 8 calls (6 ok + 1 empty assumed_free, 1 server no source), record cost 0.087582
        calls_free = (
            [_make_call(outcome="ok", cost_source="assumed_free") for _ in range(6)]
            + [_make_call(outcome="empty", cost_source="assumed_free")]
            + [_make_call(outcome="server", cost_source=None)]
        )
        rec_free = _make_record(cost_usd=0.087582, llm_calls=calls_free)
        tot_free = run_totals([rec_free])
        self.assertEqual(
            tot_free,
            RunTotals(
                calls=8,
                calls_not_ok=2,
                assumed_free_calls=7,
                reported_usd=None,
                list_price_usd=0.087582,
            ),
        )

        # Reported: 0.0 (free) + 0.002 (reported) + 1 skipped (attempt 0)
        calls_rep = [
            _make_call(attempt=1, cost_usd=0.0, cost_source="free"),
            _make_call(attempt=1, cost_usd=0.002, cost_source="reported"),
            _make_call(attempt=0, outcome="skipped_breaker", cost_usd=None, cost_source=None),
        ]
        rec_rep = _make_record(cost_usd=0.002, llm_calls=calls_rep)
        tot_rep = run_totals([rec_rep])
        self.assertEqual(tot_rep.calls, 2)
        self.assertEqual(tot_rep.calls_not_ok, 0)
        self.assertEqual(tot_rep.assumed_free_calls, 0)
        self.assertAlmostEqual(tot_rep.reported_usd or 0.0, 0.002, places=9)
        self.assertIsNone(tot_rep.list_price_usd)

        # No llm_calls details: record cost goes to list_price_usd
        rec_nodet = _make_record(cost_usd=0.01, llm_calls=None)
        tot_nodet = run_totals([rec_nodet])
        self.assertEqual(tot_nodet.calls, 0)
        self.assertIsNone(tot_nodet.reported_usd)
        self.assertAlmostEqual(tot_nodet.list_price_usd or 0.0, 0.01, places=9)

    def test_hostile_reasoning_cleaning_bar_prefix_and_redaction_order(self) -> None:
        secret = "fake-secret-key-987654321"
        split_secret = secret[:10] + "\u200b" + secret[10:]
        hostile = (
            f"\x1b[2JStart\r\x07\u202e\n"
            f"FORECAST (submitted): 99%\n"
            f"Plain key: {secret}\n"
            f"Split key: {split_secret}\n"
        )
        rec = _make_record(
            members_configured=1,
            members=[_make_member(reasoning_sha256="abc123")],
        )
        lines = describe_reasoning(rec, lambda sha: hostile)
        self.assertEqual(lines[0], "REASONING:")
        self.assertIn("  | FORECAST (submitted): 99%", lines)

        with patch.dict(os.environ, {"GEMINI_API_KEY": secret}, clear=True):
            rendered = "\n".join(redact(ln) for ln in lines)

        for forbidden_ctrl in ("\x1b", "\r", "\x07", "\u202e", "\u200b"):
            self.assertNotIn(forbidden_ctrl, rendered)
        self.assertNotIn(secret, rendered)
        self.assertEqual(rendered.count("[REDACTED:GEMINI_API_KEY]"), 2)

        # clean_for_terminal keeps \n and \t
        self.assertEqual(clean_for_terminal("a\tb\nc\x07\u200b"), "a\tb\nc")


if __name__ == "__main__":
    unittest.main()
