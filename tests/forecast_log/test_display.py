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
    fit_lines,
    redact,
    run_totals,
    wrap_line,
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


def _parse_quantile_rows(lines: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for ln in lines:
        m = re.match(r"^\s+(P\d+)\s{2,}(.+)$", ln)
        if m:
            cols = re.split(r"\s{2,}", m.group(2).strip())
            out[m.group(1)] = cols
    return out


class TestDisplay(unittest.TestCase):
    def test_multiple_choice_bars_alignment_and_long_options(self) -> None:
        rec = _make_record(
            question_type="multiple_choice",
            payload={
                "probability_yes_per_category": {
                    "Beta Works": 0.47,
                    "Other": 0.02,
                    "Alpha Builders": 0.51,
                }
            },
        )
        lines = describe_forecast(rec)
        self.assertIn("FORECAST (dry run, not sent)", lines)
        rows = [ln for ln in lines if "Builders" in ln or "Works" in ln or "Other" in ln]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0].count("█"), 10)
        self.assertEqual(rows[1].count("█"), 9)
        self.assertEqual(rows[2].count("█"), 0)
        # Percentages aligned at the same column
        pct_cols = {row.index("%") for row in rows}
        self.assertEqual(len(pct_cols), 1)

        # Bar lengths for 0.04, 0.025, 1, 0 -> 1, 1, 20, 0
        from forecast_log.display import _fmt_bar

        self.assertEqual(len(_fmt_bar(0.04)), 1)
        self.assertEqual(len(_fmt_bar(0.025)), 1)
        self.assertEqual(len(_fmt_bar(1.0)), 20)
        self.assertEqual(len(_fmt_bar(0.0)), 0)

        # Names of 27, 28, and 60 chars at width 60
        name27 = "A" * 27
        rec27 = _make_record(
            question_type="multiple_choice",
            payload={"probability_yes_per_category": {name27: 0.6, "Short": 0.4}},
        )
        fitted27 = fit_lines(describe_forecast(rec27), width=60, redact=lambda s: s)
        row27 = next(ln for ln in fitted27 if name27 in ln)
        self.assertIn("█", row27)
        self.assertLessEqual(len(row27), 60)

        for long_len in (28, 60):
            name_long = "Option " + "word " * (long_len // 5)
            name_long = name_long.strip()
            if len(name_long) < long_len:
                name_long += "x" * (long_len - len(name_long))
            rec_long = _make_record(
                question_type="multiple_choice",
                payload={"probability_yes_per_category": {name_long: 0.7, "Other": 0.3}},
            )
            lines_long = describe_forecast(rec_long)
            opt_lines = [ln for ln in lines_long if "70.0%" in ln or "30.0%" in ln]
            for ln in opt_lines:
                self.assertNotIn("█", ln)
                self.assertTrue(ln.strip().startswith(("70.0%", "30.0%")))
            fitted_long = fit_lines(lines_long, width=60, redact=lambda s: s)
            self.assertIn(name_long.split()[0], "\n".join(fitted_long))
            self.assertIn(name_long.split()[-1], "\n".join(fitted_long))

    def test_numeric_date_discrete_one_and_five_members(self) -> None:
        # Numeric, 1 member: CDF [0, .1, .3, .6, .9, 1], 0 to 50 -> P5 5, P20 15, P50 26.6667, P80 36.6667, P95 45
        model_9 = [
            [0.05, 6.0],
            [0.10, 10.0],
            [0.20, 16.0],
            [0.40, 22.0],
            [0.50, 26.0],
            [0.60, 30.0],
            [0.80, 38.0],
            [0.90, 42.0],
            [0.95, 46.0],
        ]
        rec_num1 = _make_record(
            question_type="numeric",
            members_configured=1,
            question={
                "title": "Linear numeric?",
                "lower_bound": 0.0,
                "upper_bound": 50.0,
                "zero_point": None,
                "unit": None,
            },
            payload={"continuous_cdf": [0.0, 0.1, 0.3, 0.6, 0.9, 1.0]},
            members=[_make_member(value={"percentiles": model_9})],
        )
        lines_num1 = describe_forecast(rec_num1)
        self.assertTrue(any("Forecast" in ln and "Model said" in ln for ln in lines_num1))
        rows1 = _parse_quantile_rows(lines_num1)
        for key, exp_fc, exp_ms in (
            ("P5", 5.0, 6.0),
            ("P20", 15.0, 16.0),
            ("P50", 26.6667, 26.0),
            ("P80", 36.6667, 38.0),
            ("P95", 45.0, 46.0),
        ):
            self.assertAlmostEqual(float(rows1[key][0]), exp_fc, delta=1e-3)
            self.assertAlmostEqual(float(rows1[key][1]), exp_ms, delta=1e-3)
        self.assertIn(
            "  P20 means: 20% chance that the answer is lower (for a date, earlier).",
            lines_num1,
        )

        # Numeric, 5 members -> one column only (no Model said header)
        rec_num5 = _make_record(
            question_type="numeric",
            members_configured=5,
            members_used=5,
            question={
                "title": "Five-member numeric?",
                "lower_bound": 0.0,
                "upper_bound": 50.0,
                "zero_point": None,
                "unit": None,
            },
            payload={"continuous_cdf": [0.0, 0.1, 0.3, 0.6, 0.9, 1.0]},
            members=[_make_member(member=i, value={"percentiles": model_9}) for i in range(5)],
        )
        lines_num5 = describe_forecast(rec_num5)
        self.assertFalse(any("Model said" in ln for ln in lines_num5))
        rows5 = _parse_quantile_rows(lines_num5)
        self.assertEqual(len(rows5["P50"]), 1)

        # Date, 1 member: 2026-01-01 12:00 to 2026-02-20 12:00 UTC -> 2026-01-06, 01-16, 01-28, 02-07, 02-15
        lo_dt = datetime(2026, 1, 1, 12, 0, tzinfo=UTC).timestamp()
        hi_dt = datetime(2026, 2, 20, 12, 0, tzinfo=UTC).timestamp()
        rec_date = _make_record(
            question_type="date",
            members_configured=1,
            question={
                "title": "When will it open?",
                "lower_bound": lo_dt,
                "upper_bound": hi_dt,
                "zero_point": None,
            },
            payload={"continuous_cdf": [0.0, 0.1, 0.3, 0.6, 0.9, 1.0]},
            members=[_make_member(value={"percentiles": [[0.05, lo_dt], [0.95, hi_dt]]})],
        )
        lines_date = describe_forecast(rec_date)
        rows_dt = _parse_quantile_rows(lines_date)
        self.assertEqual(rows_dt["P5"][0], "2026-01-06")
        self.assertEqual(rows_dt["P20"][0], "2026-01-16")
        self.assertEqual(rows_dt["P50"][0], "2026-01-28")
        self.assertEqual(rows_dt["P80"][0], "2026-02-07")
        self.assertEqual(rows_dt["P95"][0], "2026-02-15")
        self.assertEqual(rows_dt["P50"][1], "-")

        # Small discrete: bars + Model said
        rec_sd = _make_record(
            question_type="discrete",
            members_configured=1,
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
            members=[_make_member(value={"percentiles": [[0.05, 0.0], [0.50, 2.0]]})],
        )
        lines_sd = describe_forecast(rec_sd)
        self.assertTrue(any("10.0%" in ln and "██" in ln for ln in lines_sd))
        self.assertIn("  Outside the range: 0.0% below 0, 0.0% above 4", lines_sd)
        self.assertIn("  Model said: P5 0 | P50 2", lines_sd)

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
        rows_log = _parse_quantile_rows(describe_forecast(rec_log))
        self.assertAlmostEqual(float(rows_log["P5"][0]), 1.41254, delta=1e-3)
        self.assertAlmostEqual(float(rows_log["P50"][0]), 31.6228, delta=1e-3)
        self.assertAlmostEqual(float(rows_log["P95"][0]), 707.946, delta=1e-3)

        # Open bounds: [.1, .2, .4, .6, .7, .8], 0 to 50 -> below 0, 10, 25, 50, above 50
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
        rows_open = _parse_quantile_rows(lines_open)
        self.assertEqual(rows_open["P5"][0], "below 0")
        self.assertAlmostEqual(float(rows_open["P20"][0]), 10.0, delta=1e-3)
        self.assertAlmostEqual(float(rows_open["P50"][0]), 25.0, delta=1e-3)
        self.assertAlmostEqual(float(rows_open["P80"][0]), 50.0, delta=1e-3)
        self.assertEqual(rows_open["P95"][0], "above 50")
        self.assertIn("  Outside the range: 10.0% below 0, 20.0% above 50", lines_open)

        # Open upper date bound: P80/P95 after upper bound + Model said
        lo_open_dt = datetime(2026, 1, 1, tzinfo=UTC).timestamp()
        hi_open_dt = datetime(2027, 12, 31, tzinfo=UTC).timestamp()
        p50_open_dt = datetime(2027, 6, 20, tzinfo=UTC).timestamp()
        rec_date_open = _make_record(
            question_type="date",
            members_configured=1,
            question={
                "title": "When will the bridge open?",
                "lower_bound": lo_open_dt,
                "upper_bound": hi_open_dt,
                "zero_point": None,
            },
            payload={"continuous_cdf": [0.0, 0.3, 0.686]},
            members=[
                _make_member(
                    value={
                        "percentiles": [[0.05, lo_open_dt], [0.5, p50_open_dt], [0.95, hi_open_dt]]
                    }
                )
            ],
        )
        lines_date_open = describe_forecast(rec_date_open)
        rows_date_open = _parse_quantile_rows(lines_date_open)
        self.assertEqual(rows_date_open["P80"][0], "after 2027-12-31")
        self.assertEqual(rows_date_open["P95"][0], "after 2027-12-31")
        self.assertEqual(rows_date_open["P5"][1], "2026-01-01")
        self.assertEqual(rows_date_open["P50"][1], "2027-06-20")
        self.assertEqual(rows_date_open["P95"][1], "2027-12-31")
        self.assertIn(
            "  Outside the range: 0.0% before 2026-01-01, 31.4% after 2027-12-31",
            lines_date_open,
        )

        # Large discrete: 14 points i/13, -0.5 to 12.5 -> middle of bin: P5 0, P20 2, P50 6, P80 10, P95 12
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
        rows_ld = _parse_quantile_rows(describe_forecast(rec_ldisc))
        for key, expected in (
            ("P5", "0"),
            ("P20", "2"),
            ("P50", "6"),
            ("P80", "10"),
            ("P95", "12"),
        ):
            self.assertEqual(rows_ld[key][0], expected)

    def test_number_percentage_formatting_and_equal_option_order(self) -> None:
        from forecast_log.display import _fmt_number, _fmt_pct

        self.assertEqual(_fmt_number(2500000), "2,500,000")
        self.assertEqual(_fmt_number(99999.5), "99999.5")
        self.assertEqual(_fmt_number(1234.5), "1234.5")
        self.assertEqual(_fmt_number(0.5), "0.5")
        self.assertEqual(_fmt_number(1234.5, "USD"), "1234.5 USD")
        self.assertEqual(_fmt_pct(-0.0), "0.0%")

        # Equal multiple-choice probabilities preserve insertion order
        rec_ties = _make_record(
            question_type="multiple_choice",
            payload={"probability_yes_per_category": {"B": 0.3, "C": 0.3, "A": 0.4}},
        )
        lines_ties = describe_forecast(rec_ties)
        opt_rows = [ln for ln in lines_ties if "%" in ln]
        self.assertEqual([row.strip().split()[0] for row in opt_rows], ["A", "B", "C"])

    def test_submit_labels_live_failed_bad_cdfs_and_failed_member_header(self) -> None:
        for status_key, expected_hdr in (
            ("dry_run", "FORECAST (dry run, not sent)"),
            ("submitted", "FORECAST (SENT)"),
            ("failed", "FORECAST (SENDING FAILED, check on Metaculus)"),
            ("not_attempted", "FORECAST (not sent)"),
            ("custom_state", "FORECAST (custom_state)"),
        ):
            with self.subTest(submit_status=status_key):
                rec = _make_record(submit_status=status_key, payload={"probability_yes": 0.3})
                self.assertIn(expected_hdr, describe_forecast(rec))

        # Live but failed: status failed, submitted, payload 0.3
        rec_lf = _make_record(
            status="failed",
            submit_status="submitted",
            payload={"probability_yes": 0.3},
            error="CommentError: comment post failed",
            submit_error="HTTP 400",
        )
        lines_lf = describe_forecast(rec_lf)
        self.assertIn("FORECAST (SENT)", lines_lf)
        self.assertTrue(any("Yes" in ln and "30.0%" in ln for ln in lines_lf))
        self.assertIn("Error: CommentError: comment post failed", lines_lf)
        self.assertIn("Submit error: HTTP 400", lines_lf)

        # Failed member text gets the failed-run header
        rec_fm = _make_record(
            status="failed",
            payload=None,
            members=[_make_member(status="error", value=None, reasoning_sha256="sha-fail")],
        )
        rs_fm = describe_reasoning(rec_fm, lambda sha: "Draft reply before crash")
        self.assertEqual(rs_fm[0], "LAST REPLY OF THE MODEL (the run failed)")
        self.assertEqual(rs_fm[1], "  | Draft reply before crash")

        # Failed with no payload and 1000-char error and submit_error -> truncated to 300 chars
        rec_fail = _make_record(
            status="failed",
            payload=None,
            error="E" * 1000,
            submit_error="S" * 1000,
        )
        lines_fail = describe_forecast(rec_fail)
        self.assertIn("FORECAST: none", lines_fail)
        err_line = next(ln for ln in lines_fail if ln.startswith("Error: "))
        self.assertEqual(len(err_line), len("Error: ") + 300)
        sub_err_line = next(ln for ln in lines_fail if ln.startswith("Submit error: "))
        self.assertEqual(len(sub_err_line), len("Submit error: ") + 300)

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

        # Bad CDFs never raise (including zero_point >= lower_bound)
        for payload, q_meta in (
            ({"continuous_cdf": [0.0, math.nan, 1.0]}, {"lower_bound": 0.0, "upper_bound": 10.0}),
            ({"continuous_cdf": [0.0, 0.6, 0.4, 1.0]}, {"lower_bound": 0.0, "upper_bound": 10.0}),
            ({"continuous_cdf": [0.5]}, {"lower_bound": 0.0, "upper_bound": 10.0}),
            ({"continuous_cdf": [0.0, 1.0]}, {"lower_bound": 5.0, "upper_bound": 5.0}),
            ({"continuous_cdf": [0.0, 1.0]}, {"lower_bound": None, "upper_bound": 10.0}),
            (
                {"continuous_cdf": [0.0, 1.0]},
                {"lower_bound": 5.0, "upper_bound": 10.0, "zero_point": 5.0},
            ),
            (
                {"continuous_cdf": [0.0, 1.0]},
                {"lower_bound": 5.0, "upper_bound": 10.0, "zero_point": 6.0},
            ),
        ):
            rec = _make_record(question_type="numeric", question=q_meta, payload=payload)
            self.assertIn("FORECAST: could not be shown", describe_forecast(rec))

    def test_wrap_line_fit_lines_and_imitation_defense(self) -> None:
        # Bar prefix repeated across wrapped lines
        wrapped = wrap_line("  | aaa bbb ccc ddd eee", 12)
        self.assertEqual(wrapped, ["  | aaa bbb", "  | ccc ddd", "  | eee"])

        # Title wrapping adds two-space indent on continuation so CHECKS cannot imitate a header
        wrapped_title = wrap_line("Will the city approve CHECKS next year?", 22)
        self.assertEqual(wrapped_title[0], "Will the city approve")
        self.assertEqual(wrapped_title[1], "  CHECKS next year?")

        # Long URL without spaces and space-only line are unchanged
        long_url = "https://www.metaculus.com/questions/123456789012345678901234567890/"
        self.assertEqual(wrap_line(long_url, 30), [long_url])
        self.assertEqual(wrap_line("      ", 4), ["      "])

        # CHECKS rows align continuations at column 17 under the value
        cost_row = (
            "  Cost           no charge reported; about $0.09 at public prices, "
            "free only while billing is off"
        )
        wrapped_cost = wrap_line(cost_row, 60)
        self.assertGreater(len(wrapped_cost), 1)
        self.assertTrue(wrapped_cost[0].startswith("  Cost           no charge"))
        for cont in wrapped_cost[1:]:
            self.assertTrue(cont.startswith(" " * 17))
            self.assertNotEqual(cont[17], " ")
            self.assertLessEqual(len(cont), 60)

        # FORECAST rows keep their normal leading-space indent (do not jump to column 17)
        forecast_long_100 = (
            "  100.0%  A very long option description that wraps across multiple lines in output"
        )
        wrapped_fc100 = wrap_line(forecast_long_100, 60)
        self.assertGreater(len(wrapped_fc100), 1)
        self.assertTrue(wrapped_fc100[1].startswith("  "))
        self.assertFalse(wrapped_fc100[1].startswith("   "))

        forecast_long_70 = (
            "   70.0%  A very long option description that wraps across multiple lines in output"
        )
        wrapped_fc70 = wrap_line(forecast_long_70, 60)
        self.assertGreater(len(wrapped_fc70), 1)
        self.assertTrue(wrapped_fc70[1].startswith("   "))
        self.assertFalse(wrapped_fc70[1].startswith("    "))

        # Hostile reasoning trying to imitate CHECKS and FORECAST (SENT), plus split secret
        secret = "fake-secret-key-987654321"
        split_secret = secret[:10] + "\u200b" + secret[10:]
        hostile = (
            f"\x1b[2JStart\r\x07\u202e\n"
            f"CHECKS\n"
            f"FORECAST (SENT)\n"
            f"Plain key: {secret}\n"
            f"Split key: {split_secret}\n"
        )
        rec = _make_record(
            members_configured=1,
            members=[_make_member(reasoning_sha256="abc123")],
        )
        lines = describe_reasoning(rec, lambda sha: hostile)
        self.assertEqual(lines[0], "REASONING")
        self.assertIn("  | CHECKS", lines)
        self.assertIn("  | FORECAST (SENT)", lines)

        with patch.dict(os.environ, {"GEMINI_API_KEY": secret}, clear=True):
            fitted = fit_lines(lines, width=30, redact=redact)
        rendered = "\n".join(fitted)
        for forbidden_ctrl in ("\x1b", "\r", "\x07", "\u202e", "\u200b"):
            self.assertNotIn(forbidden_ctrl, rendered)
        self.assertNotIn(secret, rendered)
        self.assertEqual(rendered.count("[REDACTED:GEMINI_API_KEY]"), 2)
        self.assertEqual(clean_for_terminal("a\tb\nc\x07\u200b"), "a\tb\nc")

    def test_members_sorting_and_run_totals(self) -> None:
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
        self.assertIn(
            "  Members: 0 15.0% | 1 none | 2 5.0% | 3 2.0% | 4 30.0% | ? 25.0%",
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

        calls_free = (
            [_make_call(outcome="ok", cost_source="assumed_free") for _ in range(6)]
            + [_make_call(outcome="empty", cost_source="assumed_free")]
            + [_make_call(outcome="server", cost_source=None)]
        )
        rec_free = _make_record(cost_usd=0.087582, llm_calls=calls_free)
        self.assertEqual(
            run_totals([rec_free]),
            RunTotals(
                calls=8,
                calls_not_ok=2,
                assumed_free_calls=7,
                reported_usd=None,
                list_price_usd=0.087582,
            ),
        )

        # Reported: 0.0 (free) + 0.002 (reported) + 1 skipped (attempt 0 not counted)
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


if __name__ == "__main__":
    unittest.main()
