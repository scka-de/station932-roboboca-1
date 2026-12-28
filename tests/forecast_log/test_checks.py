from __future__ import annotations

import unittest
from typing import Any

from forecast_log import (
    SCHEMA_VERSION,
    ForecastRecord,
    LlmCall,
    MemberEntry,
    ResearchEntry,
    RunCounts,
    RunTotals,
    describe_checks,
    describe_run,
)
from forecast_log.checks import _format_cost
from forecast_log.display import run_totals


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
        "question": {"title": "Will X happen?"},
        "already_forecasted": False,
        "started_at": "2027-01-01T00:00:00+00:00",
        "predicted_at": "2027-01-01T00:00:50+00:00",
        "finished_at": "2027-01-01T00:00:52+00:00",
        "status": "ok",
        "error": None,
        "research": [],
        "members": [
            MemberEntry(
                status="ok",
                value={"probability_yes": 0.4},
                research_sha256=None,
                reasoning_sha256="sha1",
                seconds=50.0,
                error_stage=None,
                error=None,
                member=0,
                model="openrouter/vendor/model:free",
            )
        ],
        "members_configured": 1,
        "members_used": 1,
        "aggregation": "single",
        "payload": {"probability_yes": 0.4},
        "payload_problems": [],
        "publish": False,
        "submit_status": "dry_run",
        "submitted_at": None,
        "submit_error": None,
        "comment_status": "dry_run",
        "cost_usd": 0.0,
        "llm_calls": None,
    }
    base.update(overrides)
    return ForecastRecord(**base)


def _make_call(**overrides: Any) -> LlmCall:
    base: dict[str, Any] = {
        "role": "default",
        "member": 0,
        "member_try": 1,
        "model": "openrouter/vendor/model:free",
        "response_model": "openrouter/vendor/model:free",
        "provider": "openrouter",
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
        "cost_usd": 0.0,
        "cost_source": "free",
        "reasoning_tokens": None,
    }
    base.update(overrides)
    return LlmCall(**base)


class TestChecks(unittest.TestCase):
    def test_sources_rows_all_cases_and_legacy_event(self) -> None:
        rec = _make_record()
        cases: list[tuple[dict[str, Any], str]] = [
            (
                {
                    "evidence_by": "model",
                    "outcomes": {
                        "web_search": {"ok": 3},
                        "open_page": {"ok": 1},
                        "fred_series": {"ok": 2},
                    },
                },
                "3 searches made, 1 page opened, 2 data series read",
            ),
            ({"evidence_by": "model", "outcomes": {}}, "yes"),
            (
                {"evidence_by": "auto"},
                "only a search made by the code; the model checked nothing",
            ),
            (
                {"evidence_by": "none", "no_evidence_reason": "forced"},
                "NONE: the agent had to stop early",
            ),
            (
                {"evidence_by": "none", "no_evidence_reason": "no_tool"},
                "NONE: this profile has no source to read",
            ),
            (
                {"evidence_by": "none", "no_evidence_reason": "no_time"},
                "NONE: no time left",
            ),
            (
                {"evidence_by": "none", "no_evidence_reason": "ignored"},
                "NONE: the model did not check",
            ),
            (
                {"evidence_by": "none", "no_evidence_reason": "search_failed"},
                "NONE: the search failed or found nothing",
            ),
            ({"evidence_by": "none", "ok": True}, "NONE: answered from memory"),
            ({"evidence_by": "none", "ok": False}, "NONE"),
            ({"evidence": True, "outcomes": {"web_search": {"ok": 1}}}, "1 search made"),
            ({"evidence": False, "ok": True}, "NONE: answered from memory"),
        ]
        for ev, expected in cases:
            with self.subTest(ev=ev):
                lines = describe_checks(rec, [ev])
                self.assertIn(f"  Sources read   {expected}", lines)

        # Record without agent events shows Research row
        rec_res = _make_record(
            research=[
                ResearchEntry(
                    researcher="no_research",
                    status="ok",
                    text_sha256=None,
                    chars=0,
                    seconds=0.0,
                    error=None,
                )
            ]
        )
        self.assertIn("  Research       ok", describe_checks(rec_res, []))
        self.assertIn("  Research       none", describe_checks(_make_record(), []))

    def test_cost_all_table_rows_and_mixed_total(self) -> None:
        self.assertEqual(
            _format_cost(RunTotals(1, 0, 0, 0.0, None)),
            "$0.00",
        )
        self.assertEqual(
            _format_cost(RunTotals(1, 0, 0, 0.002, None)),
            "$0.002000, reported by the provider",
        )
        self.assertEqual(
            _format_cost(RunTotals(7, 0, 6, 0.0, None)),
            "$0.00 reported; 6 calls without a cost report, free only while billing is off",
        )
        self.assertEqual(
            _format_cost(RunTotals(8, 0, 7, None, 0.087582)),
            "no charge reported; about $0.09 at public prices, free only while billing is off",
        )
        self.assertEqual(
            _format_cost(RunTotals(2, 0, 1, None, 0.001)),
            "no charge reported; less than $0.01 at public prices, free only while billing is off",
        )
        self.assertEqual(
            _format_cost(RunTotals(5, 0, 3, 0.0, 0.087582)),
            "$0.00 reported; about $0.09 more at public prices, free only while billing is off",
        )
        self.assertEqual(
            _format_cost(RunTotals(1, 0, 0, None, None)),
            "not reported",
        )
        self.assertEqual(
            _format_cost(RunTotals(6, 0, 6, None, None)),
            "no charge reported; 6 calls without a cost report, free only while billing is off",
        )

        # Paid calls: a reported cost, one that was not charged, and one without a cost report
        rec_paid = _make_record(
            llm_calls=[
                _make_call(cost_usd=0.03, cost_source="reported"),
                _make_call(cost_usd=0.0, cost_source="not_charged", outcome="server"),
                _make_call(cost_usd=0.048205, cost_source="reserved", outcome="timeout"),
            ],
        )
        totals = run_totals([rec_paid])
        self.assertEqual((totals.reported_usd, totals.reserved_usd), (0.03, 0.048205))
        self.assertIsNone(totals.list_price_usd)
        self.assertEqual(
            _format_cost(totals),
            "$0.030000, reported by the provider; "
            "at most $0.048205 more for calls without a cost report",
        )

        # Two records: one reported 0 and one with an estimate -> Total cost shows both
        rec_rep = _make_record(
            question_id=1,
            cost_usd=0.0,
            llm_calls=[_make_call(cost_usd=0.0, cost_source="free")],
        )
        rec_est = _make_record(
            question_id=2,
            cost_usd=0.087582,
            llm_calls=[_make_call(cost_usd=None, cost_source="assumed_free")],
        )
        counts = RunCounts(
            attempted=3,
            failed=1,
            skipped=0,
            deferred=0,
            missing_ids=(3,),
            log_failures=0,
            money_alarms=(),
            unreadable_lines=0,
        )
        run_lines = describe_run("run-mix", counts, [rec_rep, rec_est], "benchmarks/forecast_log")
        self.assertIn(
            "Total cost: $0.00 reported; about $0.09 more at public prices, "
            "free only while billing is off",
            run_lines,
        )
        self.assertIn("WARNING: 1 question left no record: 3.", run_lines)

    def test_time_calls_and_problems(self) -> None:
        # 52 s
        lines_52 = describe_checks(_make_record(), [])
        self.assertIn("  Time           52 s", lines_52)

        # 153 s -> 2 min 33 s
        rec_153 = _make_record(
            started_at="2027-01-01T00:00:00+00:00",
            finished_at="2027-01-01T00:02:33+00:00",
        )
        self.assertIn("  Time           2 min 33 s", describe_checks(rec_153, []))

        # Bad date -> no Time row
        rec_bad_dt = _make_record(started_at="not-a-date", finished_at="2027-01-01T00:01:00+00:00")
        self.assertFalse(any("Time" in ln for ln in describe_checks(rec_bad_dt, [])))

        # Negative duration -> no Time row
        rec_neg_dt = _make_record(
            started_at="2027-01-01T00:02:00+00:00",
            finished_at="2027-01-01T00:01:00+00:00",
        )
        self.assertFalse(any("Time" in ln for ln in describe_checks(rec_neg_dt, [])))

        # Calls breakdown: ok, server, server, empty, skipped (attempt=0) -> 4 (3 failed: server 2, empty 1)
        calls = [
            _make_call(attempt=1, outcome="ok"),
            _make_call(attempt=1, outcome="server"),
            _make_call(attempt=1, outcome="server"),
            _make_call(attempt=1, outcome="empty"),
            _make_call(attempt=0, outcome="skipped_breaker"),
        ]
        lines_calls = describe_checks(_make_record(llm_calls=calls), [])
        self.assertIn("  Calls          4 (3 failed: server 2, empty 1)", lines_calls)

        # Problems: 5 members with 2 missing, reserve model, 2 failed lookups, 1 refused answer
        rec_prob = _make_record(
            members_configured=5,
            members_used=3,
            members=[
                MemberEntry(
                    status="ok",
                    value={"probability_yes": 0.4},
                    research_sha256=None,
                    reasoning_sha256=None,
                    seconds=5.0,
                    error_stage=None,
                    error=None,
                    member=0,
                    model="reserve-model",
                    link=1,
                ),
                MemberEntry(
                    status="ok",
                    value={"probability_yes": 0.5},
                    research_sha256=None,
                    reasoning_sha256=None,
                    seconds=5.0,
                    error_stage=None,
                    error=None,
                    member=1,
                    model="primary-model",
                    link=0,
                ),
                MemberEntry(
                    status="ok",
                    value={"probability_yes": 0.6},
                    research_sha256=None,
                    reasoning_sha256=None,
                    seconds=5.0,
                    error_stage=None,
                    error=None,
                    member=2,
                    model="primary-model",
                    link=0,
                ),
            ],
        )
        ev_prob = {
            "evidence_by": "model",
            "forced_by": "steps",
            "outcomes": {
                "web_search": {"ok": 1, "error": 1},
                "open_page": {"refused": 1},
            },
            "bad_replies": 0,
            "bad_answers": 1,
            "kept_answer": True,
            "error": "AllModelsFailed: 503",
        }
        prob_lines = describe_checks(rec_prob, [ev_prob])
        self.assertIn("  Problem        a reserve model answered", prob_lines)
        self.assertIn("  Problem        2 of 5 forecasts are missing", prob_lines)
        self.assertIn("  Problem        the agent had to stop early (steps)", prob_lines)
        self.assertIn("  Problem        2 lookups failed", prob_lines)
        self.assertIn("  Problem        1 reply could not be used", prob_lines)
        self.assertIn(
            "  Problem        the run failed later; the last valid answer was used: AllModelsFailed: 503",
            prob_lines,
        )

    def test_unchecked_problem_and_unreadable_lines_warning(self) -> None:
        rec = _make_record()
        expected_row = "  Problem        the model first answered without checking anything"

        self.assertIn(
            expected_row,
            describe_checks(rec, [{"evidence_by": "model", "unchecked": 1}]),
        )
        self.assertNotIn(
            expected_row,
            describe_checks(rec, [{"evidence_by": "model", "unchecked": 0}]),
        )
        self.assertNotIn(
            expected_row,
            describe_checks(rec, [{"evidence_by": "model"}]),
        )

        # Unreadable lines warning in describe_run (plural, singular, and zero)
        for count, expected_warn in (
            (3, "WARNING: 3 lines of the log could not be read."),
            (1, "WARNING: 1 line of the log could not be read."),
            (0, None),
        ):
            with self.subTest(unreadable_lines=count):
                counts = RunCounts(
                    attempted=1,
                    failed=0,
                    skipped=0,
                    deferred=0,
                    missing_ids=(),
                    log_failures=0,
                    money_alarms=(),
                    unreadable_lines=count,
                )
                lines = describe_run("run-u", counts, [rec], "benchmarks/forecast_log")
                if expected_warn is not None:
                    self.assertIn(expected_warn, lines)
                else:
                    self.assertFalse(any("could not be read" in ln for ln in lines))

    def test_confidence_rows_all_reasons_and_second_opinion_suffixes(self) -> None:
        rec = _make_record()
        cases = [
            (
                {"level": "low", "reason": "price", "distance": 0.22, "price": 0.40},
                "  Confidence     low: 22 points from a price of 40%",
            ),
            (
                {
                    "level": "high",
                    "reason": "price",
                    "distance": 0.02,
                    "price": 0.40,
                    "agent_value": 0.45,
                    "second": {"value": 0.38},
                },
                "  Confidence     high: 2 points from a price of 40%; second model 38%, agent 45%",
            ),
            (
                {"level": "unknown", "reason": "no_price", "class": "LEGAL"},
                "  Confidence     unknown: no price for this question (LEGAL)",
            ),
            (
                {
                    "level": "unknown",
                    "reason": "no_price",
                    "class": None,
                    "second": {"value": None, "error": "TimeoutError"},
                },
                "  Confidence     unknown: no price for this question (no class); second model did not answer",
            ),
            (
                {"level": "unknown", "reason": "not_asked"},
                "  Confidence     unknown: this profile does not ask for a price",
            ),
            (
                {
                    "level": "unknown",
                    "reason": "not_asked",
                    "agent_value": 0.45,
                    "second": {"value": 0.38},
                },
                "  Confidence     unknown: this profile does not ask for a price; second model 38%, agent 45%",
            ),
            (
                {
                    "level": "unknown",
                    "reason": "not_asked",
                    "second": {"value": None, "error": "TimeoutError"},
                },
                "  Confidence     unknown: this profile does not ask for a price; second model did not answer",
            ),
            (
                {"level": "unknown", "reason": "early_answer", "early": True},
                "  Confidence     unknown: the run broke off before the final answer",
            ),
            (
                {
                    "level": "unknown",
                    "reason": "early_answer",
                    "early": True,
                    "agent_value": 0.45,
                    "second": {"value": 0.38},
                },
                "  Confidence     unknown: the run broke off before the final answer; second model 38%, agent 45%",
            ),
            (
                {"level": "unknown", "reason": "question_type"},
                "  Confidence     unknown: not measured for this question type",
            ),
            (
                {"level": "unknown", "reason": "error"},
                "  Confidence     unknown: could not be computed",
            ),
        ]
        for cev, expected in cases:
            with self.subTest(cev=cev):
                lines = describe_checks(rec, [], [cev])
                self.assertIn(expected, lines)

        # Multiple confidence events produce one Confidence row per event
        multi = describe_checks(rec, [], [cases[0][0], cases[2][0]])
        conf_rows = [ln for ln in multi if ln.startswith("  Confidence")]
        self.assertEqual(len(conf_rows), 2)

    def test_cut_replies_problem_row_and_ordering(self) -> None:
        rec = _make_record()
        row_1 = "  Problem        the model wrote past its first action in 1 reply; the rest was removed"
        row_2 = "  Problem        the model wrote past its first action in 2 replies; the rest was removed"

        self.assertIn(row_1, describe_checks(rec, [{"evidence_by": "model", "cut_replies": 1}]))
        self.assertIn(row_2, describe_checks(rec, [{"evidence_by": "model", "cut_replies": 2}]))

        # When both bad replies and cut replies occur, both lines appear with cut_replies right after
        both = describe_checks(rec, [{"evidence_by": "model", "bad_replies": 1, "cut_replies": 1}])
        bad_row = "  Problem        1 reply could not be used"
        self.assertIn(bad_row, both)
        self.assertIn(row_1, both)
        self.assertLess(both.index(bad_row), both.index(row_1))

        # No line for 0, missing key, or True
        for ev in (
            {"evidence_by": "model", "cut_replies": 0},
            {"evidence_by": "model"},
            {"evidence_by": "model", "cut_replies": True},
        ):
            with self.subTest(ev=ev):
                lines = describe_checks(rec, [ev])
                self.assertFalse(any("wrote past its first action" in ln for ln in lines))

    def test_early_answer_problem_row_variants_replace_kept_answer_row(self) -> None:
        rec = _make_record()

        # 1. this_try with reply numbers and error
        lines1 = describe_checks(
            rec,
            [
                {
                    "evidence_by": "model",
                    "kept_answer": True,
                    "early_answer": True,
                    "early_from": "this_try",
                    "early_step": 2,
                    "steps": 3,
                    "error": "AllModelsFailed: 503",
                }
            ],
        )
        self.assertIn(
            "  Problem        the run broke off; an early forecast was used (from reply 2 of 3): AllModelsFailed: 503",
            lines1,
        )
        self.assertFalse(any("last valid answer was used" in ln for ln in lines1))

        # 2. earlier_try -> (from the first try)
        lines2 = describe_checks(
            rec,
            [
                {
                    "evidence_by": "none",
                    "kept_answer": True,
                    "early_answer": True,
                    "early_from": "earlier_try",
                    "error": "AllModelsFailed: 503",
                }
            ],
        )
        self.assertIn(
            "  Problem        the run broke off; an early forecast was used (from the first try): AllModelsFailed: 503",
            lines2,
        )
        self.assertIn("  Sources read   only in the first try", lines2)
        self.assertFalse(any("NONE" in ln for ln in lines2))

        # Event without early_from still renders answered from memory as before
        lines_plain = describe_checks(rec, [{"evidence_by": "none", "ok": True}])
        self.assertIn("  Sources read   NONE: answered from memory", lines_plain)

        # 3. without numbers or error -> bracket omitted
        lines3 = describe_checks(
            rec,
            [
                {
                    "evidence_by": "model",
                    "kept_answer": True,
                    "early_answer": True,
                    "early_from": "this_try",
                    "early_step": None,
                    "steps": 0,
                    "error": None,
                }
            ],
        )
        self.assertIn(
            "  Problem        the run broke off; an early forecast was used",
            lines3,
        )

    def test_decision_rows_and_held_submit_labels(self) -> None:
        from forecast_log import describe_forecast

        rec_post = _make_record(submit_status="postponed", publish=True)
        self.assertIn(
            "FORECAST (NOT SENT, will be tried again)",
            describe_forecast(rec_post),
        )
        rec_with = _make_record(submit_status="withheld", publish=True)
        self.assertIn(
            "FORECAST (NOT SENT, low confidence)",
            describe_forecast(rec_with),
        )

        rec = _make_record()
        cases = [
            (
                {
                    "publish": True,
                    "action": "postpone",
                    "reason": "price_far",
                    "try": 1,
                    "distance": 0.30,
                    "price": 0.40,
                },
                "not sent: 30 points from a price of 40%; one more try follows",
            ),
            (
                {
                    "publish": True,
                    "action": "withhold",
                    "reason": "price_far",
                    "try": 2,
                    "distance": 0.30,
                    "price": 0.40,
                },
                "not sent: still 30 points from a price of 40%; final",
            ),
            (
                {
                    "publish": True,
                    "action": "withhold",
                    "reason": "price_far",
                    "try": 1,
                    "distance": 0.30,
                    "price": 0.40,
                },
                "not sent: 30 points from a price of 40%, no time for another try; final",
            ),
            (
                {
                    "publish": False,
                    "action": "postpone",
                    "reason": "price_far",
                    "try": 1,
                    "distance": 0.30,
                    "price": 0.40,
                },
                "would not be sent: 30 points from a price of 40%",
            ),
            (
                {
                    "publish": True,
                    "action": "send",
                    "reason": "limit_reached",
                    "try": 2,
                    "distance": 0.30,
                    "price": 0.40,
                },
                "30 points from a price of 40%, but too many were withheld today",
            ),
            (
                {"publish": True, "action": "send", "reason": "price_dropped", "try": 1},
                "the agent dropped the price it was far from",
            ),
            (
                {"publish": True, "action": "send", "reason": "price_lost", "try": 2},
                "no price in the second try",
            ),
            (
                {"publish": True, "action": "send", "reason": "not_judged", "try": 1},
                "could not be judged",
            ),
            (
                {"publish": True, "action": "send", "reason": "error", "try": 1},
                "could not be judged",
            ),
        ]
        for ev, expected in cases:
            with self.subTest(ev=ev):
                lines = describe_checks(rec, [], release_events=[ev])
                self.assertIn(f"  Decision       {expected}", lines)

        # reason=None emits no Decision row (R7)
        lines_none = describe_checks(
            rec, [], release_events=[{"publish": True, "action": "send", "reason": None, "try": 1}]
        )
        self.assertFalse(any("Decision" in ln for ln in lines_none))
        self.assertEqual(describe_checks(rec, []), lines_none)


if __name__ == "__main__":
    unittest.main()
