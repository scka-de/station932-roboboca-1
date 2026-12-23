from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from evaluation.__main__ import main as cli_main
from evaluation.operations import pair_report, profile_report, questions_in_three_hours
from forecast_log.records import (
    SCHEMA_VERSION,
    ForecastRecord,
    LlmCall,
    LogEvent,
    MemberEntry,
)
from forecast_log.store import ForecastLogStore


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def _make_record(
    qid: int,
    *,
    run_id: str = "run-1",
    variant: str = "prof-a",
    config_hash: str = "cfg000000001",
    source_hash: str | None = "src000000001",
    question_type: str = "binary",
    started_at: datetime | None = None,
    duration_s: float = 120.0,
    status: str = "ok",
    error: str | None = None,
    payload: dict[str, Any] | None = None,
    payload_problems: list[str] | None = None,
    submit_status: str = "dry_run",
    members_configured: int = 5,
    members_used: int = 5,
    members: list[MemberEntry] | None = None,
    llm_calls: list[LlmCall] | None = None,
) -> ForecastRecord:
    t0 = started_at or datetime(2027, 1, 10, 12, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(seconds=duration_s)
    if payload is None and status == "ok":
        payload = {"probability_yes": 0.5}
    if payload_problems is None and payload is not None:
        payload_problems = []
    if members is None:
        members = [
            MemberEntry(
                status="ok",
                value={"probability_yes": 0.5},
                research_sha256=None,
                reasoning_sha256="r1",
                seconds=10.0,
                error_stage=None,
                error=None,
                member=i,
                model="gemini/gemma-4-31b-it",
                link=0,
                tries=1,
            )
            for i in range(members_used)
        ]
    return ForecastRecord(
        schema_version=SCHEMA_VERSION,
        record_id=f"rec-{run_id}-{qid}",
        run_id=run_id,
        variant=variant,
        account="main",
        config_hash=config_hash,
        source_hash=source_hash,
        question_id=qid,
        post_id=qid + 1000,
        question_type=question_type,
        question={"title": f"Q {qid}"},
        already_forecasted=False,
        started_at=_iso(t0),
        predicted_at=_iso(t1) if status == "ok" else None,
        finished_at=_iso(t1),
        status=status,
        error=error,
        research=[],
        members=members,
        members_configured=members_configured,
        members_used=members_used,
        aggregation="median(5)" if status == "ok" else None,
        payload=payload,
        payload_problems=payload_problems,
        publish=(submit_status == "submitted"),
        submit_status=submit_status,
        submitted_at=_iso(t1) if submit_status == "submitted" else None,
        submit_error="http 500" if submit_status == "failed" else None,
        comment_status="not_attempted",
        cost_usd=None,
        llm_calls=llm_calls,
    )


def _run_started(
    run_id: str,
    qids: list[int],
    *,
    variant: str = "prof-a",
    config_hash: str = "cfg000000001",
    source_hash: str | None = "src000000001",
    at: datetime | None = None,
    profile_meta: dict[str, Any] | None = None,
) -> LogEvent:
    data: dict[str, Any] = {
        "variant": variant,
        "config_hash": config_hash,
        "source_hash": source_hash,
        "question_ids": qids,
    }
    if profile_meta is not None:
        data["profile"] = profile_meta
    return LogEvent(
        schema_version=SCHEMA_VERSION,
        event="run_started",
        run_id=run_id,
        at=_iso(at or datetime(2027, 1, 10, 12, 0, 0, tzinfo=UTC)),
        question_id=None,
        data=data,
    )


def _run_finished(run_id: str, at: datetime | None = None) -> LogEvent:
    return LogEvent(
        schema_version=SCHEMA_VERSION,
        event="run_finished",
        run_id=run_id,
        at=_iso(at or datetime(2027, 1, 10, 12, 5, 0, tzinfo=UTC)),
        question_id=None,
        data={"ok": 1, "failed": 0, "cancelled": 0, "no_record": 0, "log_failures": 0},
    )


class TestOperations(unittest.TestCase):
    def test_questions_in_three_hours_threshold(self) -> None:
        self.assertEqual(questions_in_three_hours([500.0] * 10), 21)
        self.assertIsNone(questions_in_three_hours([500.0] * 9))
        self.assertIsNone(questions_in_three_hours([]))

    def test_attempts_with_missing_records_and_refused_excluded_from_denominator(self) -> None:
        # Run started with 3 questions, only 1 record -> n = 3, 2 no_record
        ev = _run_started("r1", [1, 2, 3])
        rec = _make_record(1, run_id="r1")
        out = profile_report([rec], [ev, _run_finished("r1")], variant=None, since=None)
        self.assertIn("| 3 | 1/3 (33.3%) | 2 | 0 |", out)
        self.assertIn("| unknown | 0 | 2 |", out)

        # Refused (ClosesTooSoon, no calls) + 1 ok -> made 1/1, refused 1
        ev2 = _run_started("r2", [10, 11])
        r_refused = _make_record(
            10,
            run_id="r2",
            status="failed",
            error="ClosesTooSoon: Question 10 closes in 100s",
            payload=None,
            members_used=0,
            members=[],
            llm_calls=None,
        )
        r_ok = _make_record(11, run_id="r2", status="ok")
        out2 = profile_report(
            [r_refused, r_ok], [ev2, _run_finished("r2")], variant=None, since=None
        )
        self.assertIn("| 1 | 1/1 (100.0%) | 0 | 1 |", out2)

    def test_question_types_times_and_two_operations_warning(self) -> None:
        t0 = datetime(2027, 1, 10, 12, 0, 0, tzinfo=UTC)
        ev1 = _run_started(
            "r1",
            [1, 2, 3, 4],
            at=t0,
            profile_meta={
                "name": "prof-a",
                "operation_hash": "op1111111111",
                "operation": {
                    "max_usd_per_run": 0.0,
                    "models": {"gemma-31b": {"timeout_s": 120.0}},
                },
            },
        )
        ev2 = _run_started(
            "r2",
            [5],
            at=t0 + timedelta(hours=1),
            profile_meta={
                "name": "prof-a",
                "operation_hash": "op2222222222",
                "operation": {
                    "max_usd_per_run": 0.0,
                    "models": {"gemma-31b": {"timeout_s": 60.0}},
                },
            },
        )
        recs = [
            _make_record(1, run_id="r1", question_type="binary", duration_s=100.0, started_at=t0),
            _make_record(2, run_id="r1", question_type="binary", duration_s=300.0, started_at=t0),
            _make_record(3, run_id="r1", question_type="binary", duration_s=1120.0, started_at=t0),
            _make_record(
                4,
                run_id="r1",
                question_type="numeric",
                status="failed",
                error="AllModelsFailed: 503",
                payload=None,
                members_used=0,
                members=[],
                duration_s=60.0,
                started_at=t0,
            ),
            _make_record(
                5,
                run_id="r2",
                question_type="numeric",
                status="failed",
                error="AllModelsFailed: 503",
                payload=None,
                members_used=0,
                members=[],
                duration_s=60.0,
                started_at=t0 + timedelta(hours=1),
            ),
        ]
        out = profile_report(
            recs,
            [ev1, _run_finished("r1"), ev2, _run_finished("r2")],
            variant=None,
            since=None,
        )
        self.assertIn("| binary | 3 | 3 |", out)
        self.assertIn("| numeric | 0 | 2 |", out)
        # Made durations: 100, 300, 1120 s -> median 5.0 min, longest 18.7 min, q_in_3h n/a (<10)
        self.assertIn("5.0 min | 18.7 min", out)
        self.assertIn("| n/a | n/a |", out)
        self.assertIn("timeout_s", out)
        self.assertIn("Operations only, not forecast quality", out)

    def test_pair_first_attempt_reruns_timing_gap_and_code_differs(self) -> None:
        base = datetime(2027, 1, 10, 12, 0, 0, tzinfo=UTC)
        id_common = {
            "forecast": [
                {"model": "gemini/gemma-4-31b-it", "temperature": 0.3, "max_output_tokens": None}
            ],
            "parser": [
                {
                    "model": "gemini/gemma-4-26b-a4b-it",
                    "temperature": 0.0,
                    "max_output_tokens": None,
                }
            ],
            "researcher": "no_research",
            "members": 5,
        }
        op_common = {"max_usd_per_run": 0.0, "max_usd_per_day": 0.0, "models": {}}

        meta_a = {
            "name": "prof-a",
            "identity": id_common,
            "operation": op_common,
            "operation_hash": "op1",
        }
        meta_b = {
            "name": "prof-b",
            "identity": id_common,
            "operation": op_common,
            "operation_hash": "op1",
        }

        # Shared questions 1, 2, 3:
        # Q1: A fails first, then succeeds on rerun; B succeeds 10 min after A -> only B made on first attempt
        # Q2: A succeeds, B succeeds 90 min after A (> 60 min)
        # Q3: B runs 20 min BEFORE A (gap -20 min), both succeed
        events = [
            _run_started(
                "a1", [1], variant="prof-a", source_hash="srcAAA", at=base, profile_meta=meta_a
            ),
            _run_started(
                "a1_rerun",
                [1],
                variant="prof-a",
                source_hash="srcAAA",
                at=base + timedelta(minutes=5),
                profile_meta=meta_a,
            ),
            _run_started(
                "b1",
                [1],
                variant="prof-b",
                source_hash="srcBBB",
                at=base + timedelta(minutes=10),
                profile_meta=meta_b,
            ),
            _run_started(
                "a2",
                [2],
                variant="prof-a",
                source_hash="srcAAA",
                at=base + timedelta(hours=2),
                profile_meta=meta_a,
            ),
            _run_started(
                "b2",
                [2],
                variant="prof-b",
                source_hash="srcBBB",
                at=base + timedelta(hours=3, minutes=30),
                profile_meta=meta_b,
            ),
            _run_started(
                "b3",
                [3],
                variant="prof-b",
                source_hash="srcBBB",
                at=base + timedelta(hours=5),
                profile_meta=meta_b,
            ),
            _run_started(
                "a3",
                [3],
                variant="prof-a",
                source_hash="srcAAA",
                at=base + timedelta(hours=5, minutes=20),
                profile_meta=meta_a,
            ),
        ]
        recs = [
            _make_record(
                1,
                run_id="a1",
                variant="prof-a",
                source_hash="srcAAA",
                started_at=base,
                status="failed",
                error="AllModelsFailed: 503",
                payload=None,
                members_used=0,
                members=[],
            ),
            _make_record(
                1,
                run_id="a1_rerun",
                variant="prof-a",
                source_hash="srcAAA",
                started_at=base + timedelta(minutes=5),
                status="ok",
            ),
            _make_record(
                1,
                run_id="b1",
                variant="prof-b",
                source_hash="srcBBB",
                started_at=base + timedelta(minutes=10),
                status="ok",
            ),
            _make_record(
                2,
                run_id="a2",
                variant="prof-a",
                source_hash="srcAAA",
                started_at=base + timedelta(hours=2),
                status="ok",
            ),
            _make_record(
                2,
                run_id="b2",
                variant="prof-b",
                source_hash="srcBBB",
                started_at=base + timedelta(hours=3, minutes=30),
                status="ok",
            ),
            _make_record(
                3,
                run_id="b3",
                variant="prof-b",
                source_hash="srcBBB",
                started_at=base + timedelta(hours=5),
                status="ok",
            ),
            _make_record(
                3,
                run_id="a3",
                variant="prof-a",
                source_hash="srcAAA",
                started_at=base + timedelta(hours=5, minutes=20),
                status="ok",
            ),
        ]

        out = pair_report(recs, events, "prof-a", "prof-b", since=None)
        # First attempt rule: Q1 is only B made; A has 1 rerun on shared
        self.assertIn("both made=2, only prof-a made=0, only prof-b made=1, neither made=0", out)
        self.assertIn("prof-a=1, prof-b=0", out)
        # Gaps: +10, +90, -20 -> median +10.0 min, 1/3 > 60 min, A ran first 2/3
        self.assertIn("Median gap (prof-b - prof-a): +10.0 min", out)
        self.assertIn("pairs > 60 min apart: 1/3", out)
        self.assertIn("prof-a ran first: 2/3", out)
        # Same identity, different source_hash -> exactly 1 line under What differs (no multi-change warning)
        self.assertIn("- source_hash: srcAAA vs srcBBB", out)
        self.assertNotIn("More than one thing changed", out)

    def test_empty_log_and_cli_profiles_validation(self) -> None:
        self.assertEqual(profile_report([], [], variant=None, since=None), "no data")
        with self.assertRaises(ValueError):
            pair_report([], [], "prof-a", "prof-b", since=None)

        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "log"
            # Empty log -> prints "no data", exits 0
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = cli_main(["profiles", "--log-dir", str(log_dir)])
            self.assertEqual(code, 0)
            self.assertEqual(out.getvalue().strip(), "no data")

            # --pair with --variant exits 2
            out2, err2 = io.StringIO(), io.StringIO()
            with redirect_stdout(out2), redirect_stderr(err2):
                code2 = cli_main(
                    ["profiles", "--pair", "a", "b", "--variant", "a", "--log-dir", str(log_dir)]
                )
            self.assertEqual(code2, 2)

            # Old log lines without new LlmCall fields or profile metadata parse cleanly
            store = ForecastLogStore(log_dir)
            old_rec = _make_record(
                77, run_id="old-run", variant="baseline-noresearch", llm_calls=None
            )
            store.append_forecast(old_rec)
            out3, err3 = io.StringIO(), io.StringIO()
            with redirect_stdout(out3), redirect_stderr(err3):
                code3 = cli_main(["profiles", "--log-dir", str(log_dir)])
            self.assertEqual(code3, 0)
            self.assertIn("baseline-noresearch", out3.getvalue())
            self.assertIn("| n/a |", out3.getvalue())

    def test_failed_submission_counts_as_made_and_payload_problem_does_not(self) -> None:
        ev = _run_started("r-sub", [1, 2, 3])
        r_ok = _make_record(1, run_id="r-sub", status="ok", submit_status="submitted")
        r_sub_fail = _make_record(
            2,
            run_id="r-sub",
            status="failed",
            error="HTTPError: 500",
            payload={"probability_yes": 0.4},
            payload_problems=[],
            submit_status="failed",
        )
        r_bad_payload = _make_record(
            3,
            run_id="r-sub",
            status="ok",
            payload={"probability_yes": 0.5},
            payload_problems=["probability_yes out of bounds"],
            submit_status="dry_run",
        )
        out = profile_report(
            [r_ok, r_sub_fail, r_bad_payload],
            [ev, _run_finished("r-sub")],
            variant=None,
            since=None,
        )
        self.assertIn("| 3 | 2/3 (66.7%) | 0 | 0 | 1 |", out)

    def test_fallback_share_and_cost_and_assumed_free_note(self) -> None:
        def _call(
            role: str,
            model: str,
            link: int,
            outcome: str,
            *,
            attempt: int = 1,
            cost_usd: float | None = None,
            cost_source: str | None = None,
        ) -> LlmCall:
            return LlmCall(
                role=role,
                member=0,
                member_try=1,
                model=model,
                response_model=model,
                provider=None,
                link=link,
                attempt=attempt,
                started_at="2027-01-10T12:00:00+00:00",
                seconds=1.0,
                outcome=outcome,
                finish_reason="stop" if outcome == "ok" else None,
                http_status=200 if outcome == "ok" else 503,
                prompt_tokens=10,
                completion_tokens=5,
                reply_sha256=None,
                error=None if outcome == "ok" else "err",
                cost_usd=cost_usd,
                cost_source=cost_source,
            )

        calls = [
            _call(
                "default",
                "gemini/gemma-4-31b-it",
                0,
                "ok",
                cost_usd=0.0,
                cost_source="free",
            ),
            _call(
                "default",
                "gemini/gemma-4-26b-a4b-it",
                1,
                "server",
                cost_usd=None,
                cost_source=None,
            ),
            _call(
                "default",
                "gemini/gemma-4-26b-a4b-it",
                1,
                "skipped_cost",
                attempt=0,
                cost_usd=None,
                cost_source=None,
            ),
            _call(
                "default",
                "openrouter/google/gemma-4-31b-it:free",
                2,
                "ok",
                cost_usd=0.002,
                cost_source="reported",
            ),
            _call(
                "parser",
                "gemini/gemma-4-31b-it",
                1,
                "ok",
                cost_usd=0.01,
                cost_source="ceiling",
            ),
            _call(
                "parser",
                "gemini/gemma-4-26b-a4b-it",
                0,
                "ok",
                cost_usd=0.0,
                cost_source="free",
            ),
        ]
        ev = _run_started("r-fb", [1])
        rec = _make_record(1, run_id="r-fb", llm_calls=calls)
        out = profile_report([rec], [ev, _run_finished("r-fb")], variant=None, since=None)
        self.assertIn("| 1/2 (50.0%) | 1/2 (50.0%) |", out)
        self.assertIn("charged 0.002000 (at most +0.010000)", out)
        self.assertNotIn("Google cost is assumed zero, not measured.", out)

        # Adding an assumed_free call brings in the note
        calls_with_assumed = [
            *calls,
            _call(
                "default",
                "gemini/gemma-4-31b-it",
                0,
                "ok",
                cost_usd=None,
                cost_source="assumed_free",
            ),
        ]
        rec2 = _make_record(1, run_id="r-fb", llm_calls=calls_with_assumed)
        out2 = profile_report([rec2], [ev, _run_finished("r-fb")], variant=None, since=None)
        self.assertIn("Google cost is assumed zero, not measured.", out2)

    def test_since_filter_and_few_days_warning(self) -> None:
        now = datetime(2027, 1, 15, 12, 0, 0, tzinfo=UTC)
        old = now - timedelta(days=2)
        ev_old = _run_started("r-old", [1], at=old)
        ev_new = _run_started("r-new", [2], at=now)
        r_old = _make_record(1, run_id="r-old", started_at=old)
        r_new = _make_record(2, run_id="r-new", started_at=now)

        out = profile_report(
            [r_old, r_new],
            [ev_old, _run_finished("r-old", old), ev_new, _run_finished("r-new", now)],
            variant=None,
            since=now - timedelta(days=1),
        )
        self.assertIn("| 1 | 1/1 (100.0%) |", out)

        # 4 distinct UTC days -> warning present; 5 distinct UTC days -> warning absent
        recs_4: list[ForecastRecord] = []
        evs_4: list[LogEvent] = []
        for day in range(4):
            dt = datetime(2027, 1, 10 + day, 12, 0, 0, tzinfo=UTC)
            rid = f"r-day-{day}"
            evs_4.extend([_run_started(rid, [day + 1], at=dt), _run_finished(rid, dt)])
            recs_4.append(_make_record(day + 1, run_id=rid, started_at=dt))
        out_4 = profile_report(recs_4, evs_4, variant=None, since=None)
        self.assertIn("outages hit many questions at once", out_4)

        dt5 = datetime(2027, 1, 14, 12, 0, 0, tzinfo=UTC)
        evs_5 = [*evs_4, _run_started("r-day-4", [5], at=dt5), _run_finished("r-day-4", dt5)]
        recs_5 = [*recs_4, _make_record(5, run_id="r-day-4", started_at=dt5)]
        out_5 = profile_report(recs_5, evs_5, variant=None, since=None)
        self.assertNotIn("outages hit many questions at once", out_5)

    def test_newest_group_first_in_profile_and_pair_reports(self) -> None:
        t_old = datetime(2027, 1, 10, 12, 0, 0, tzinfo=UTC)
        t_new = datetime(2027, 1, 11, 12, 0, 0, tzinfo=UTC)
        evs = [
            _run_started("r-old", [1], variant="prof-a", source_hash="srcOLD", at=t_old),
            _run_finished("r-old", t_old),
            _run_started("r-new", [2], variant="prof-a", source_hash="srcNEW", at=t_new),
            _run_finished("r-new", t_new),
            _run_started("r-b", [2], variant="prof-b", source_hash="srcBBB", at=t_new),
            _run_finished("r-b", t_new),
        ]
        recs = [
            _make_record(
                1, run_id="r-old", variant="prof-a", source_hash="srcOLD", started_at=t_old
            ),
            _make_record(
                2, run_id="r-new", variant="prof-a", source_hash="srcNEW", started_at=t_new
            ),
            _make_record(2, run_id="r-b", variant="prof-b", source_hash="srcBBB", started_at=t_new),
        ]

        out = profile_report(recs, evs, variant="prof-a", since=None)
        self.assertLess(out.index("source_hash=srcNEW"), out.index("source_hash=srcOLD"))

        pair_out = pair_report(recs, evs, "prof-a", "prof-b", since=None)
        self.assertIn("- prof-a: config_hash=cfg000000001 source_hash=srcNEW", pair_out)
        self.assertIn("1 older group(s) ignored", pair_out)

    def test_refused_question_excluded_from_degraded_records_but_keeps_error(self) -> None:
        ev = _run_started("r-ref", [10, 11])
        r_refused = _make_record(
            10,
            run_id="r-ref",
            status="failed",
            error="ClosesTooSoon: Question 10 closes in 100s",
            payload=None,
            members_configured=5,
            members_used=0,
            members=[],
            llm_calls=None,
        )
        r_ok = _make_record(11, run_id="r-ref", status="ok", members_configured=5, members_used=5)
        out = profile_report(
            [r_refused, r_ok], [ev, _run_finished("r-ref")], variant=None, since=None
        )
        self.assertIn("- Degraded records: none", out)
        self.assertIn("ClosesTooSoon: Question 10 closes in 100s", out)


if __name__ == "__main__":
    unittest.main()
