from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from evaluation.__main__ import main as cli_main
from evaluation.agent_runs import (
    RunKey,
    StudyRun,
    agent_report,
    complete_pairs,
    error_preview,
    load_runs,
    wilson_interval,
)
from forecast_log.records import (
    SCHEMA_VERSION,
    ForecastRecord,
    LlmCall,
    LogEvent,
)
from forecast_log.store import ForecastLogStore


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def _call(
    outcome: str = "ok",
    *,
    model: str = "openrouter/nvidia/nemotron-3-super-120b-a12b:free",
    attempt: int = 1,
    member_try: int = 1,
    completion_tokens: int | None = 200,
    started_at: datetime | None = None,
) -> LlmCall:
    t0 = started_at or datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC)
    return LlmCall(
        role="forecast",
        member=0,
        member_try=member_try,
        model=model,
        response_model=model,
        provider="openrouter",
        link=0,
        attempt=attempt,
        started_at=_iso(t0),
        seconds=5.0,
        outcome=outcome,
        finish_reason="stop" if outcome == "ok" else None,
        http_status=200 if outcome == "ok" else 429,
        prompt_tokens=500,
        completion_tokens=completion_tokens,
        reply_sha256="abc" if outcome == "ok" else None,
        error=None if outcome == "ok" else outcome,
    )


def _record(
    post_id: int = 43324,
    *,
    variant: str = "agent-nemotron-super",
    source_hash: str | None = "src-a",
    config_hash: str = "cfg-wo",
    question_type: str = "binary",
    started_at: datetime | None = None,
    duration_min: float = 2.0,
    status: str = "ok",
    error: str | None = None,
    llm_calls: list[LlmCall] | None = None,
) -> ForecastRecord:
    t0 = started_at or datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=duration_min)
    return ForecastRecord(
        schema_version=SCHEMA_VERSION,
        record_id=f"rec-{post_id}-{variant}",
        run_id=f"run-{post_id}-{variant}",
        variant=variant,
        account="main",
        config_hash=config_hash,
        source_hash=source_hash,
        question_id=post_id,
        post_id=post_id,
        question_type=question_type,
        question={"title": f"Post {post_id}"},
        already_forecasted=False,
        started_at=_iso(t0),
        predicted_at=_iso(t1) if status == "ok" else None,
        finished_at=_iso(t1),
        status=status,
        error=error,
        research=[],
        members=[],
        members_configured=1,
        members_used=1 if status == "ok" else 0,
        aggregation="agent" if status == "ok" else None,
        payload={"probability_yes": 0.5} if status == "ok" else None,
        payload_problems=[] if status == "ok" else None,
        publish=False,
        submit_status="dry_run",
        submitted_at=None,
        submit_error=None,
        comment_status="not_attempted",
        cost_usd=0.0,
        llm_calls=llm_calls if llm_calls is not None else [_call("ok", started_at=t0)],
    )


def _event(
    name: str,
    data: dict[str, Any] | None = None,
    *,
    at: datetime | None = None,
    run_id: str = "run-1",
    question_id: int | None = None,
) -> LogEvent:
    t0 = at or datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC)
    return LogEvent(
        schema_version=SCHEMA_VERSION,
        at=_iso(t0),
        run_id=run_id,
        question_id=question_id,
        event=name,
        data=data or {},
    )


def _write_run_folder(
    root: Path,
    key: RunKey,
    *,
    result: dict[str, Any] | None = None,
    write_result: bool = True,
    record: ForecastRecord | None = None,
    events: list[LogEvent] | None = None,
    corrupt_event_line: str | None = None,
) -> Path:
    folder = root / key.folder()
    folder.mkdir(parents=True, exist_ok=True)
    if write_result:
        payload = result or {
            "schema_version": 1,
            "profile": "agent-nemotron-super" if key.arm == "without" else "agent-nemotron-early",
            "started_at": "2026-12-25T10:00:00+00:00",
            "finished_at": "2026-12-25T10:02:00+00:00",
            "exit_code": 0,
        }
        (folder / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    store = ForecastLogStore(folder / "forecast_log")
    if record is not None:
        store.append_forecast(record)
    for ev in events or []:
        store.append_event(ev)
    if corrupt_event_line is not None:
        store.events_path.parent.mkdir(parents=True, exist_ok=True)
        with open(store.events_path, "a", encoding="utf-8") as fh:
            fh.write(corrupt_event_line + "\n")
    return folder


def _study_run(
    key: RunKey,
    *,
    outcome: str = "answered",
    counts: bool = True,
    quota_hit: bool = False,
    record: ForecastRecord | None = None,
    events: tuple[LogEvent, ...] = (),
    result: dict[str, Any] | None = None,
    duration_min: float = 2.0,
    started_at: datetime | None = None,
    source_hash: str | None = "src-a",
    config_hash: str | None = None,
    question_type: str = "binary",
    completion_tokens: int = 200,
) -> StudyRun:
    t0 = started_at or datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=duration_min)
    ch = (
        config_hash if config_hash is not None else ("cfg-wo" if key.arm == "without" else "cfg-wi")
    )
    rec = record
    if rec is None and outcome != "interrupted":
        rec = _record(
            post_id=key.post_id,
            source_hash=source_hash,
            config_hash=ch,
            question_type=question_type,
            started_at=t0,
            duration_min=duration_min,
            status="ok" if outcome in ("answered", "early", "kept") else "failed",
            llm_calls=[_call("ok", completion_tokens=completion_tokens, started_at=t0)],
        )
    res = result
    if res is None and outcome != "interrupted":
        res = {
            "schema_version": 1,
            "profile": "p",
            "started_at": _iso(t0),
            "finished_at": _iso(t1),
            "exit_code": 0,
        }
    return StudyRun(
        key=key,
        record=rec,
        events=events,
        result=res,
        unreadable_lines=0,
        outcome=outcome,
        counts=counts,
        quota_hit=quota_hit,
    )


class TestWilsonInterval(unittest.TestCase):
    def test_reference_values(self) -> None:
        cases = [
            (0, 7, 0.0, 0.3543),
            (0, 14, 0.0, 0.2153),
            (1, 14, 0.0127, 0.3147),
            (14, 14, 0.7847, 1.0),
            (2, 16, 0.0350, 0.3602),
        ]
        for events, runs, exp_lo, exp_hi in cases:
            lo, hi = wilson_interval(events, runs)
            self.assertAlmostEqual(lo, exp_lo, places=4, msg=f"{events}/{runs} low")
            self.assertAlmostEqual(hi, exp_hi, places=4, msg=f"{events}/{runs} high")

    def test_zero_runs_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            wilson_interval(0, 0)
        with self.assertRaises(ValueError):
            wilson_interval(-1, 5)
        with self.assertRaises(ValueError):
            wilson_interval(6, 5)


class TestRunKey(unittest.TestCase):
    def test_round_trip(self) -> None:
        for name in (
            "p1-nemotron-43324-t1-1-without",
            "p2-gemma-47236-t3-2-with",
        ):
            key = RunKey.parse(name)
            self.assertIsNotNone(key)
            assert key is not None
            self.assertEqual(key.folder(), name)

    def test_invalid_names_return_none(self) -> None:
        for bad in (
            "p1-x",
            ".DS_Store",
            "p0-nemotron-43324-t1-1-without",
            "p1-nemotron-43324-t1-3-without",
            "p1-nemotron-43324-t1-1-other",
        ):
            self.assertIsNone(RunKey.parse(bad), bad)


class TestOutcomes(unittest.TestCase):
    def test_all_outcome_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. interrupted: no result.json
            k_int = RunKey(1, "nemotron", 43324, 1, 1, "without")
            _write_run_folder(
                root,
                k_int,
                write_result=False,
                record=_record(43324, status="cancelled"),
                events=[_event("run_started", {"source_hash": "src-a"})],
            )
            # 2. not_started: result.json exists, no run_started event
            k_ns = RunKey(1, "nemotron", 46224, 1, 1, "without")
            _write_run_folder(root, k_ns, events=[])
            # 3. refused: failed, no real calls, refused error prefix (skipped call ignored)
            k_ref = RunKey(1, "nemotron", 46223, 1, 1, "without")
            _write_run_folder(
                root,
                k_ref,
                record=_record(
                    46223,
                    status="failed",
                    error="PublishNotAllowed: group question",
                    llm_calls=[_call("skipped_breaker", attempt=0)],
                ),
                events=[_event("run_started")],
            )
            # 4. no_quota: no ok call, at least one daily_quota
            k_nq = RunKey(1, "nemotron", 47238, 1, 1, "without")
            _write_run_folder(
                root,
                k_nq,
                record=_record(
                    47238,
                    status="failed",
                    error="daily quota",
                    llm_calls=[_call("daily_quota")],
                ),
                events=[_event("run_started")],
            )
            # 5a. failed: run_started without record, with result.json
            k_fnorec = RunKey(1, "nemotron", 47237, 1, 1, "without")
            _write_run_folder(root, k_fnorec, record=None, events=[_event("run_started")])
            # 5b. failed: exit_code None and record with status cancelled
            k_fcancel = RunKey(1, "nemotron", 45517, 1, 1, "without")
            _write_run_folder(
                root,
                k_fcancel,
                result={
                    "schema_version": 1,
                    "profile": "agent-nemotron-super",
                    "started_at": "2026-12-25T10:00:00+00:00",
                    "finished_at": "2026-12-25T10:25:00+00:00",
                    "exit_code": None,
                },
                record=_record(45517, status="cancelled", error="timeout"),
                events=[_event("run_started")],
            )
            # 6. early + quota_hit: 3 ok calls, then daily_quota, early_answer
            k_early = RunKey(1, "nemotron", 47236, 1, 1, "with")
            _write_run_folder(
                root,
                k_early,
                record=_record(
                    47236,
                    status="ok",
                    llm_calls=[
                        _call("ok"),
                        _call("ok"),
                        _call("ok"),
                        _call("daily_quota"),
                    ],
                ),
                events=[
                    _event("run_started"),
                    _event("agent_finished", {"early_answer": True, "forced_by": "daily_quota"}),
                ],
            )
            # 7. kept
            k_kept = RunKey(1, "gemma", 43324, 1, 1, "without")
            _write_run_folder(
                root,
                k_kept,
                record=_record(43324, status="ok"),
                events=[
                    _event("run_started"),
                    _event("agent_finished", {"kept_answer": True, "forced_by": "time"}),
                ],
            )
            # 8. answered
            k_ans = RunKey(1, "gemma", 46224, 1, 1, "without")
            _write_run_folder(
                root,
                k_ans,
                record=_record(46224, status="ok"),
                events=[
                    _event("run_started"),
                    _event(
                        "agent_finished", {"ok": True, "early_answer": False, "kept_answer": False}
                    ),
                ],
            )
            # Ignored non-key directory and file
            (root / ".DS_Store").write_text("junk", encoding="utf-8")
            (root / "p1-x").mkdir()

            loaded = {r.key: r for r in load_runs(root)}
            self.assertEqual(len(loaded), 9)

            self.assertEqual(
                (loaded[k_int].outcome, loaded[k_int].counts, loaded[k_int].quota_hit),
                ("interrupted", False, False),
            )
            self.assertEqual(
                (loaded[k_ns].outcome, loaded[k_ns].counts, loaded[k_ns].quota_hit),
                ("not_started", False, False),
            )
            self.assertEqual(
                (loaded[k_ref].outcome, loaded[k_ref].counts, loaded[k_ref].quota_hit),
                ("refused", False, False),
            )
            self.assertEqual(
                (loaded[k_nq].outcome, loaded[k_nq].counts, loaded[k_nq].quota_hit),
                ("no_quota", False, False),
            )
            self.assertEqual(
                (loaded[k_fnorec].outcome, loaded[k_fnorec].counts, loaded[k_fnorec].quota_hit),
                ("failed", True, False),
            )
            self.assertEqual(
                (loaded[k_fcancel].outcome, loaded[k_fcancel].counts, loaded[k_fcancel].quota_hit),
                ("failed", True, False),
            )
            self.assertEqual(
                (loaded[k_early].outcome, loaded[k_early].counts, loaded[k_early].quota_hit),
                ("early", True, True),
            )
            self.assertEqual(
                (loaded[k_kept].outcome, loaded[k_kept].counts, loaded[k_kept].quota_hit),
                ("kept", True, False),
            )
            self.assertEqual(
                (loaded[k_ans].outcome, loaded[k_ans].counts, loaded[k_ans].quota_hit),
                ("answered", True, False),
            )

    def test_refused_requires_no_calls_and_last_agent_finished_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Failed with ClosesTooSoon error AND an ok call -> failed (not refused)
            k_not_refused = RunKey(1, "nemotron", 43324, 1, 1, "without")
            _write_run_folder(
                root,
                k_not_refused,
                record=_record(
                    43324,
                    status="failed",
                    error="ClosesTooSoon: closes in 200s",
                    llm_calls=[_call("ok")],
                ),
                events=[_event("run_started")],
            )
            # Two agent_finished events: only the last has early_answer -> early
            k_last_early = RunKey(1, "nemotron", 46224, 1, 1, "with")
            _write_run_folder(
                root,
                k_last_early,
                record=_record(46224, status="ok"),
                events=[
                    _event("run_started"),
                    _event("agent_finished", {"ok": False, "early_answer": False}),
                    _event("agent_finished", {"ok": True, "early_answer": True}),
                ],
            )
            # Two agent_finished events: only the first has early_answer -> answered
            k_first_early = RunKey(1, "nemotron", 46223, 1, 1, "with")
            _write_run_folder(
                root,
                k_first_early,
                record=_record(46223, status="ok"),
                events=[
                    _event("run_started"),
                    _event("agent_finished", {"ok": True, "early_answer": True}),
                    _event("agent_finished", {"ok": True, "early_answer": False}),
                ],
            )

            loaded = {r.key: r for r in load_runs(root)}
            self.assertEqual(
                (loaded[k_not_refused].outcome, loaded[k_not_refused].counts),
                ("failed", True),
            )
            self.assertEqual(loaded[k_last_early].outcome, "early")
            self.assertEqual(loaded[k_first_early].outcome, "answered")


class TestCompletePairs(unittest.TestCase):
    def test_mismatched_tries_not_complete(self) -> None:
        r_t1_wo = _study_run(
            RunKey(1, "nemotron", 43324, 1, 1, "without"), outcome="no_quota", counts=False
        )
        r_t1_wi = _study_run(
            RunKey(1, "nemotron", 43324, 1, 2, "with"), outcome="answered", counts=True
        )
        r_t2_wo = _study_run(
            RunKey(1, "nemotron", 43324, 2, 1, "without"), outcome="answered", counts=True
        )
        r_t2_wi = _study_run(
            RunKey(1, "nemotron", 43324, 2, 2, "with"), outcome="interrupted", counts=False
        )
        self.assertEqual(complete_pairs([r_t1_wo, r_t1_wi, r_t2_wo, r_t2_wi]), [])

    def test_different_or_null_source_hash_not_complete(self) -> None:
        r1_wo = _study_run(RunKey(1, "nemotron", 43324, 1, 1, "without"), source_hash="src-a")
        r1_wi = _study_run(RunKey(1, "nemotron", 43324, 1, 2, "with"), source_hash="src-b")
        r2_wo = _study_run(RunKey(1, "nemotron", 46224, 1, 1, "without"), source_hash=None)
        r2_wi = _study_run(RunKey(1, "nemotron", 46224, 1, 2, "with"), source_hash=None)
        self.assertEqual(complete_pairs([r1_wo, r1_wi, r2_wo, r2_wi]), [])

    def test_valid_pair_returned_as_without_then_with(self) -> None:
        r_wi = _study_run(RunKey(1, "nemotron", 43324, 1, 1, "with"), source_hash="src-a")
        r_wo = _study_run(RunKey(1, "nemotron", 43324, 1, 2, "without"), source_hash="src-a")
        pairs = complete_pairs([r_wi, r_wo])
        self.assertEqual(pairs, [(r_wo, r_wi)])


class TestAgentReport(unittest.TestCase):
    def test_breakoffs_counts_and_zero_arm_prints_dash(self) -> None:
        posts = [43324, 46224, 46223, 47238, 47237, 45517, 47236]
        outcomes = ["failed", "early", "answered", "answered", "answered", "answered", "answered"]
        runs = [
            _study_run(
                RunKey(1, "nemotron", pid, 1, 1, "with"),
                outcome=oc,
                counts=True,
                quota_hit=(oc == "early"),
            )
            for pid, oc in zip(posts, outcomes, strict=True)
        ]
        report = agent_report(runs)
        self.assertIn("broke off: 2/7", report)
        self.assertIn("no forecast at all: 1/7", report)
        self.assertIn(
            "without (all counted=0):\n    broke off: -\n    no forecast at all: -", report
        )
        self.assertIn("with (without quota_hit, counted=6):", report)
        self.assertIn("Do not compare Nemotron with Gemma: they ran at different hours.", report)
        self.assertIn("This says nothing about the quality of the forecasts.", report)

        # A kept run counts in broke off, not in no forecast at all
        kept_runs = [
            _study_run(
                RunKey(1, "nemotron", pid, 1, 1, "with"),
                outcome="kept" if idx == 0 else "answered",
                counts=True,
            )
            for idx, pid in enumerate(posts)
        ]
        kept_report = agent_report(kept_runs)
        self.assertIn("broke off: 1/7", kept_report)
        self.assertIn("no forecast at all: 0/7", kept_report)

    def test_error_preview_prefers_last_agent_finished_error(self) -> None:
        key = RunKey(1, "nemotron", 43324, 1, 1, "without")
        rec = _record(
            43324,
            status="failed",
            error="ExceptionGroup: 1 sub-exceptions -> All 1 research reports/predictions failed",
        )
        events = (
            _event("run_started"),
            _event("agent_finished", {"ok": False, "error": "DeadlineExceeded: Pacing wait"}),
        )
        run = _study_run(key, outcome="failed", counts=True, record=rec, events=events)
        self.assertEqual(error_preview(run), "DeadlineExceeded: Pacing wait")
        rep = agent_report([run])
        self.assertIn("error=DeadlineExceeded: Pacing wait", rep)
        self.assertNotIn("ExceptionGroup:", rep)

    def test_multitry_why_sums_steps_and_bad_replies(self) -> None:
        key = RunKey(1, "nemotron", 43324, 1, 1, "with")
        events = (
            _event("run_started"),
            _event("agent_step", {"status": "ask_timeout"}),
            _event(
                "agent_finished",
                {"steps": 3, "bad_replies": 2, "forced_by": "first_try", "early_answer": False},
            ),
            _event(
                "agent_finished",
                {"steps": 4, "bad_replies": 1, "forced_by": "time", "early_answer": True},
            ),
        )
        run = _study_run(key, outcome="early", counts=True, events=events)
        report = agent_report([run])
        self.assertIn("forced_by=time", report)
        self.assertIn("steps=7", report)
        self.assertIn("bad_replies=3", report)
        self.assertIn("ask_timeout=1", report)

    def _make_estimate_runs(
        self,
        *,
        eligible: int,
        valid: int,
        posts: list[tuple[int, str]],
        extra_non_evidence_valid: int = 0,
        mismatch_calls: bool = False,
    ) -> list[StudyRun]:
        runs: list[StudyRun] = []
        # Distribute eligible steps round-robin across posts
        per_post_steps: list[list[bool]] = [[] for _ in posts]
        for idx in range(eligible):
            per_post_steps[idx % len(posts)].append(idx < valid)

        for idx, (pid, qtype) in enumerate(posts):
            step_flags = per_post_steps[idx]
            events: list[LogEvent] = [_event("run_started")]
            calls: list[LlmCall] = []
            for s_idx, is_valid in enumerate(step_flags, start=1):
                events.append(
                    _event(
                        "agent_step",
                        {
                            "step": s_idx,
                            "status": "ok",
                            "estimate": {
                                "evidence": True,
                                "status": "valid" if is_valid else "missing",
                            },
                        },
                    )
                )
                calls.append(_call("ok", model="model-alpha", member_try=1))
            if idx == 0:
                for extra in range(extra_non_evidence_valid):
                    events.append(
                        _event(
                            "agent_step",
                            {
                                "step": len(step_flags) + extra + 1,
                                "status": "ok",
                                "estimate": {"evidence": False, "status": "valid"},
                            },
                        )
                    )
                    calls.append(_call("ok", model="model-alpha", member_try=1))
            events.append(_event("agent_finished", {"ok": True}))
            if mismatch_calls and calls:
                calls = calls[:-1]
            rec = _record(pid, question_type=qtype, llm_calls=calls)
            runs.append(
                _study_run(
                    RunKey(1, "nemotron", pid, 1, 1, "with"),
                    outcome="answered",
                    counts=True,
                    record=rec,
                    events=tuple(events),
                )
            )
        return runs

    def test_estimate_verdicts_and_model_matching(self) -> None:
        four_posts = [
            (43324, "date"),
            (46224, "numeric"),
            (47236, "binary"),
            (47237, "binary"),
        ]
        # 10 eligible on 4 questions (one numeric): 8, 7, 4
        r8 = agent_report(self._make_estimate_runs(eligible=10, valid=8, posts=four_posts))
        self.assertIn("filled: 8/10", r8)
        self.assertIn("  verdict: filled in often enough for now", r8.splitlines())
        self.assertIn("model-alpha: 8/10", r8)

        r7 = agent_report(self._make_estimate_runs(eligible=10, valid=7, posts=four_posts))
        self.assertIn("  verdict: collect 10 more", r7.splitlines())

        r4 = agent_report(self._make_estimate_runs(eligible=10, valid=4, posts=four_posts))
        self.assertIn("  verdict: change the text or drop the option", r4.splitlines())

        # 20 eligible, 13 count -> undecided
        r20 = agent_report(self._make_estimate_runs(eligible=20, valid=13, posts=four_posts))
        self.assertIn("  verdict: undecided: the owner decides", r20.splitlines())

        # 9 eligible + 2 valid steps with evidence=False -> still 9 eligible, not enough yet
        r9 = agent_report(
            self._make_estimate_runs(
                eligible=9, valid=9, posts=four_posts, extra_non_evidence_valid=2
            )
        )
        self.assertIn("filled: 9/9", r9)
        self.assertIn("  verdict: not enough yet", r9.splitlines())

        # 10 eligible, all valid, on only 3 questions (one numeric) -> not enough yet
        three_posts = [(43324, "date"), (46224, "numeric"), (47236, "binary")]
        r3 = agent_report(self._make_estimate_runs(eligible=10, valid=10, posts=three_posts))
        self.assertIn("filled: 10/10", r3)
        self.assertIn("  verdict: not enough yet", r3.splitlines())

        # 10 eligible on only binary and date questions -> not enough yet
        no_num_posts = [
            (43324, "date"),
            (46224, "binary"),
            (47236, "binary"),
            (47237, "date"),
        ]
        r_nonum = agent_report(self._make_estimate_runs(eligible=10, valid=10, posts=no_num_posts))
        self.assertIn("  verdict: not enough yet", r_nonum.splitlines())

        # Mismatched ok call count -> model is unknown
        r_unk = agent_report(
            self._make_estimate_runs(eligible=10, valid=8, posts=four_posts, mismatch_calls=True)
        )
        self.assertIn("unknown: 8/10", r_unk)

        # An ask_timeout step before an ok step does not shift model matching
        to_rec = _record(
            43324,
            question_type="numeric",
            llm_calls=[_call("ok", model="model-beta", member_try=1)],
        )
        to_events = (
            _event("run_started"),
            _event("agent_step", {"step": 1, "status": "ask_timeout"}),
            _event(
                "agent_step",
                {
                    "step": 2,
                    "status": "ok",
                    "estimate": {"evidence": True, "status": "valid"},
                },
            ),
            _event("agent_finished", {"ok": True}),
        )
        to_run = _study_run(
            RunKey(1, "nemotron", 43324, 1, 1, "with"),
            outcome="answered",
            counts=True,
            record=to_rec,
            events=to_events,
        )
        self.assertIn("by model: model-beta: 1/1", agent_report([to_run]))

    def test_cost_by_pair_ratios_and_verdicts(self) -> None:
        posts = [43324, 46224, 46223, 47238, 47237]
        ratios = [1.0, 1.1, 1.3, 1.4, 1.5]
        runs: list[StudyRun] = []
        for pid, ratio in zip(posts, ratios, strict=True):
            runs.append(
                _study_run(
                    RunKey(1, "nemotron", pid, 1, 1, "without"),
                    duration_min=10.0,
                    completion_tokens=100,
                )
            )
            runs.append(
                _study_run(
                    RunKey(1, "nemotron", pid, 1, 2, "with"),
                    duration_min=10.0 * ratio,
                    completion_tokens=int(100 * ratio),
                )
            )
        rep = agent_report(runs)
        self.assertIn("minutes ratio (with/without): median 1.30, above 1 in 4/5", rep)
        self.assertIn("cost verdict: visibly higher", rep)

        # Fewer than 5 both-answered pairs -> not enough yet
        rep_small = agent_report(runs[:8])
        self.assertIn("cost verdict: not enough yet", rep_small)

        # 5 pairs with ratio 1.1 and no extra break-offs -> not visibly higher
        low_runs: list[StudyRun] = []
        for pid in posts:
            low_runs.append(
                _study_run(RunKey(1, "nemotron", pid, 1, 1, "without"), duration_min=10.0)
            )
            low_runs.append(_study_run(RunKey(1, "nemotron", pid, 1, 2, "with"), duration_min=11.0))
        self.assertIn("  cost verdict: not visibly higher", agent_report(low_runs).splitlines())

        # 5 both-answered pairs + 2 pairs where only "with" broke off -> visibly higher
        extra_with_broke = list(low_runs)
        for pid in (45517, 47236):
            extra_with_broke.append(
                _study_run(
                    RunKey(1, "nemotron", pid, 1, 1, "without"),
                    outcome="answered",
                    duration_min=10.0,
                )
            )
            extra_with_broke.append(
                _study_run(
                    RunKey(1, "nemotron", pid, 1, 2, "with"),
                    outcome="failed",
                    duration_min=10.0,
                )
            )
        self.assertIn("  cost verdict: visibly higher", agent_report(extra_with_broke).splitlines())

        # Adding 2 pairs where only "without" broke off balances it -> not visibly higher
        balanced = list(extra_with_broke)
        for pid in (48001, 48002):
            balanced.append(
                _study_run(
                    RunKey(1, "nemotron", pid, 1, 1, "without"),
                    outcome="failed",
                    duration_min=10.0,
                )
            )
            balanced.append(
                _study_run(
                    RunKey(1, "nemotron", pid, 1, 2, "with"),
                    outcome="answered",
                    duration_min=10.0,
                )
            )
        self.assertIn("  cost verdict: not visibly higher", agent_report(balanced).splitlines())

    def test_cli_empty_or_missing_dir_and_unreadable_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["agents", "--dir", str(missing)])
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().strip(), "No dry runs found.")

            empty = Path(tmp) / "empty"
            empty.mkdir()
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["agents", "--dir", str(empty)])
            self.assertEqual(rc2, 0)
            self.assertEqual(buf2.getvalue().strip(), "No dry runs found.")

            # Folder with a corrupt log line reports unreadable lines count
            k = RunKey(1, "nemotron", 43324, 1, 1, "without")
            _write_run_folder(
                empty,
                k,
                record=_record(43324),
                events=[_event("run_started"), _event("agent_finished", {"ok": True})],
                corrupt_event_line="{bad json",
            )
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = cli_main(["agents", "--dir", str(empty)])
            self.assertEqual(rc3, 0)
            self.assertIn("Unreadable log lines: 1", buf3.getvalue())


if __name__ == "__main__":
    unittest.main()
