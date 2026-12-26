from __future__ import annotations

import io
import json
import socket
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from evaluation.__main__ import main as cli_main
from evaluation.records import SCHEMA_VERSION, ResolutionRecord
from evaluation.report import score_report
from evaluation.resolutions import load_latest
from forecast_log.records import ForecastRecord, MemberEntry, ResearchEntry
from forecast_log.store import ForecastLogStore, append_jsonl


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


def _make_forecast(
    question_id: int,
    *,
    post_id: int | None = None,
    variant: str = "variant-a",
    account: str = "main",
    config_hash: str = "0123456789ab",
    source_hash: str | None = "fedcba987654",
    question_type: str = "binary",
    payload: dict[str, Any] | None = None,
    payload_problems: list[str] | None = None,
    submit_status: str = "dry_run",
    status: str = "ok",
    predicted_at: str = "2027-01-01T10:00:00+00:00",
    submitted_at: str | None = None,
    finished_at: str = "2027-01-01T10:01:00+00:00",
    close_time: str = "2027-01-01T12:00:00+00:00",
    question_weight: float = 1.0,
    extra_question: dict[str, Any] | None = None,
    record_id: str | None = None,
    omit_default_payload: bool = False,
) -> ForecastRecord:
    q_snap: dict[str, Any] = {
        "title": f"Question {question_id}",
        "open_time": "2027-01-01T09:00:00+00:00",
        "close_time": close_time,
        "question_weight": question_weight,
    }
    if extra_question:
        q_snap.update(extra_question)
    if (
        not omit_default_payload
        and payload is None
        and question_type == "binary"
        and submit_status in {"dry_run", "submitted"}
    ):
        payload = {"probability_yes": 0.8}
    if payload_problems is None and payload is not None:
        payload_problems = []
    if submit_status == "submitted" and submitted_at is None:
        submitted_at = predicted_at
    return ForecastRecord(
        schema_version=1,
        record_id=record_id or f"rec-{question_id}-{submit_status}",
        run_id="run-1",
        variant=variant,
        account=account,
        config_hash=config_hash,
        source_hash=source_hash,
        question_id=question_id,
        post_id=post_id if post_id is not None else question_id + 1000,
        question_type=question_type,
        question=q_snap,
        already_forecasted=False,
        started_at="2027-01-01T09:55:00+00:00",
        predicted_at=predicted_at if submit_status != "not_attempted" else None,
        finished_at=finished_at,
        status=status,
        error=None,
        research=[
            ResearchEntry(
                researcher="no_research",
                status="ok",
                text_sha256="res_hash_123",
                chars=10,
                seconds=0.1,
                error=None,
            )
        ],
        members=[
            MemberEntry(
                status="ok",
                value=payload,
                research_sha256="res_hash_123",
                reasoning_sha256="reason_hash_456",
                seconds=0.2,
                error_stage=None,
                error=None,
            )
        ],
        members_configured=3,
        members_used=2,
        aggregation="median(2 of 3)" if payload is not None else None,
        payload=payload,
        payload_problems=payload_problems,
        publish=(submit_status == "submitted"),
        submit_status=submit_status,
        submitted_at=submitted_at,
        submit_error=None,
        comment_status="posted" if submit_status == "submitted" else "not_attempted",
        cost_usd=None,
        llm_calls=None,
    )


def _make_resolution(
    question_id: int,
    *,
    account: str = "main",
    status: str = "resolved",
    resolution: str | None = "yes",
    range_lower: float | None = None,
    range_upper: float | None = None,
    actual_close_time: str | None = "2027-01-01T12:00:00+00:00",
    spot_scoring_time: str | None = "2027-01-01T12:00:00+00:00",
    score_data: dict[str, Any] | None = None,
) -> ResolutionRecord:
    return ResolutionRecord(
        schema_version=SCHEMA_VERSION,
        question_id=question_id,
        post_id=question_id + 1000,
        account=account,
        status=status,
        resolution=resolution,
        range_lower=range_lower,
        range_upper=range_upper,
        actual_close_time=actual_close_time,
        spot_scoring_time=spot_scoring_time,
        cp_reveal_time=spot_scoring_time,
        resolved_at="2027-01-02T00:00:00+00:00" if status == "resolved" else None,
        score_data=score_data or {},
        pulled_at="2027-01-02T01:00:00+00:00",
    )


class TestScoreReport(unittest.TestCase):
    def setUp(self) -> None:
        self._connect = patch.object(socket.socket, "connect", _block_network)
        self._connect_ex = patch.object(socket.socket, "connect_ex", _block_network)
        self._connect.start()
        self._connect_ex.start()

    def tearDown(self) -> None:
        self._connect_ex.stop()
        self._connect.stop()

    def test_empty_returns_no_data(self) -> None:
        self.assertEqual(score_report([], {}, variant=None), "no data")
        f = _make_forecast(1, variant="variant-a")
        self.assertEqual(score_report([f], {}, variant="variant-b"), "no data")

    def test_unscorable_reasons_counted(self) -> None:
        forecasts = [
            _make_forecast(1),  # annulled
            _make_forecast(2),  # hidden
            _make_forecast(
                3,
                question_type="numeric",
                payload={"continuous_cdf": [0.0, 0.5, 1.0]},
                extra_question={
                    "lower_bound": 0.0,
                    "upper_bound": 10.0,
                    "open_lower_bound": False,
                    "open_upper_bound": False,
                    "cdf_size": 3,
                },
            ),  # range_resolution
            _make_forecast(4, question_type="conditional", payload=None),  # unsupported_type
            _make_forecast(5),  # not_resolved (no row)
        ]
        resolutions = [
            _make_resolution(1, status="annulled", resolution="annulled"),
            _make_resolution(2, status="hidden", resolution=None),
            _make_resolution(
                3, status="resolved", resolution="5", range_lower=4.0, range_upper=6.0
            ),
        ]
        text = score_report(forecasts, load_latest(resolutions), variant=None)
        self.assertIn("annulled=1", text)
        self.assertIn("hidden=1", text)
        self.assertIn("range_resolution=1", text)
        self.assertIn("unsupported_type=1", text)
        self.assertIn("not_resolved=1", text)
        self.assertIn("Binary Brier: no data", text)

    def test_cutoff_excludes_late_forecast_but_keeps_late_comment(self) -> None:
        # Late forecast: submitted after close_time -> excluded as late
        f_late = _make_forecast(
            10,
            submit_status="submitted",
            submitted_at="2027-01-01T12:05:00+00:00",
            finished_at="2027-01-01T12:06:00+00:00",
        )
        # Submitted in time, comment failed/finished after close_time -> scored!
        f_late_comment = _make_forecast(
            11,
            submit_status="submitted",
            status="failed",
            submitted_at="2027-01-01T11:59:00+00:00",
            finished_at="2027-01-01T12:05:00+00:00",
            payload={"probability_yes": 0.5},
        )
        latest = load_latest([_make_resolution(10), _make_resolution(11)])
        text = score_report([f_late, f_late_comment], latest, variant=None)
        self.assertIn("scored=1", text)
        self.assertIn("late=1", text)
        self.assertIn("11 | binary", text)
        self.assertIn("0.5!", text)
        self.assertIn("2/3", text)
        self.assertIn("res_hash_123", text)
        self.assertIn("reason_hash_456", text)

    def test_account_isolation_and_self_check_and_duplicate_warning(self) -> None:
        # Account "second" has a submitted forecast; only "main" has score_data
        f_second = _make_forecast(
            20,
            account="second",
            submit_status="submitted",
            payload={"probability_yes": 0.8},
        )
        r_main = _make_resolution(
            20,
            account="main",
            resolution="yes",
            score_data={"spot_peer_score": 99.0, "spot_baseline_score": 67.8072},
        )
        r_second = _make_resolution(
            20,
            account="second",
            resolution="yes",
            score_data={},
        )
        text_second = score_report([f_second], load_latest([r_main, r_second]), variant=None)
        self.assertIn("Official weighted spot peer sum: no data", text_second)
        self.assertNotIn("99.0", text_second)
        self.assertIn("| n/a |", text_second)

        # Duplicate submitted records + self-check mismatch warning on account "main"
        f_dup1 = _make_forecast(
            21,
            account="main",
            submit_status="submitted",
            submitted_at="2027-01-01T10:00:00+00:00",
            payload={"probability_yes": 0.8},
            record_id="r1",
        )
        f_dup2 = _make_forecast(
            21,
            account="main",
            submit_status="submitted",
            submitted_at="2027-01-01T10:30:00+00:00",
            payload={"probability_yes": 0.8},
            record_id="r2",
        )
        r_mismatch = _make_resolution(
            21,
            account="main",
            resolution="yes",
            score_data={"spot_peer_score": 15.0, "spot_baseline_score": 60.0},
        )
        text_main = score_report([f_dup1, f_dup2], load_latest([r_mismatch]), variant=None)
        self.assertIn("WARNING: question 21 (account=main) has 2 submitted records", text_main)
        self.assertIn("Official weighted spot peer sum: 15.0000", text_main)
        self.assertIn("WARNING: baseline self-check max_abs_diff", text_main)

    def test_official_peer_sum_includes_unscorable_range_question_and_zero_scored(self) -> None:
        f_bin = _make_forecast(
            40,
            submit_status="submitted",
            payload={"probability_yes": 0.8},
        )
        f_range = _make_forecast(
            41,
            question_type="numeric",
            submit_status="submitted",
            payload={"continuous_cdf": [0.0, 0.5, 1.0]},
            extra_question={
                "lower_bound": 0.0,
                "upper_bound": 10.0,
                "open_lower_bound": False,
                "open_upper_bound": False,
                "cdf_size": 3,
            },
        )
        r_bin = _make_resolution(
            40,
            resolution="yes",
            score_data={"spot_peer_score": 10.0},
        )
        r_range = _make_resolution(
            41,
            resolution="5",
            range_lower=4.0,
            range_upper=6.0,
            score_data={"spot_peer_score": -90.0},
        )
        latest = load_latest([r_bin, r_range])
        text_both = score_report([f_bin, f_range], latest, variant=None)
        self.assertIn("scored=1", text_both)
        self.assertIn("range_resolution=1", text_both)
        self.assertIn("Official weighted spot peer sum: -80.0000 (n=2)", text_both)

        # Even when no question can be scored by us, still print the official peer sum
        text_only_range = score_report([f_range], latest, variant=None)
        self.assertIn("scored=0", text_only_range)
        self.assertIn("Official weighted spot peer sum: -90.0000 (n=1)", text_only_range)

    def test_duplicate_submission_warning_across_identities_and_variants_printed_once(self) -> None:
        f_v1 = _make_forecast(
            50,
            variant="variant-a",
            account="main",
            config_hash="aaaaaaaaaaaa",
            source_hash="111111111111",
            submit_status="submitted",
            submitted_at="2027-01-01T10:00:00+00:00",
            record_id="r-v1",
        )
        f_v2 = _make_forecast(
            50,
            variant="variant-b",
            account="main",
            config_hash="bbbbbbbbbbbb",
            source_hash="222222222222",
            submit_status="submitted",
            submitted_at="2027-01-01T10:30:00+00:00",
            record_id="r-v2",
        )
        latest = load_latest([_make_resolution(50, resolution="yes")])

        # Even when filtering to variant-a only, warning appears once at top
        text = score_report([f_v1, f_v2], latest, variant="variant-a")
        self.assertTrue(
            text.startswith("WARNING: question 50 (account=main) has 2 submitted records")
        )
        self.assertEqual(
            text.count("WARNING: question 50 (account=main) has 2 submitted records"),
            1,
        )

    def test_newer_invalid_dry_run_does_not_hide_older_valid_dry_run(self) -> None:
        f_valid_older = _make_forecast(
            60,
            submit_status="dry_run",
            predicted_at="2027-01-01T10:00:00+00:00",
            finished_at="2027-01-01T10:01:00+00:00",
            payload={"probability_yes": 0.8},
            record_id="r-valid",
        )
        f_invalid_newer = _make_forecast(
            60,
            submit_status="dry_run",
            predicted_at="2027-01-01T11:00:00+00:00",
            finished_at="2027-01-01T11:01:00+00:00",
            payload={"probability_yes": 0.0001},
            payload_problems=["probability_yes 0.0001 is outside [0.001, 0.999]"],
            record_id="r-invalid",
        )
        f_only_invalid = _make_forecast(
            61,
            submit_status="dry_run",
            predicted_at="2027-01-01T10:00:00+00:00",
            payload={"probability_yes": 0.0001},
            payload_problems=["probability_yes 0.0001 is outside [0.001, 0.999]"],
            record_id="r-bad-only",
        )
        f_only_null = _make_forecast(
            62,
            submit_status="dry_run",
            predicted_at="2027-01-01T10:00:00+00:00",
            payload=None,
            omit_default_payload=True,
            record_id="r-null-only",
        )
        latest = load_latest(
            [
                _make_resolution(60, resolution="yes"),
                _make_resolution(61, resolution="yes"),
                _make_resolution(62, resolution="yes"),
            ]
        )
        text = score_report(
            [f_valid_older, f_invalid_newer, f_only_invalid, f_only_null],
            latest,
            variant=None,
        )
        self.assertIn("scored=1", text)
        self.assertIn("invalid_payload=1", text)
        self.assertIn("no_payload=1", text)
        self.assertIn("r-valid", text)
        self.assertIn("67.8072", text)

    def test_r5_r6_r7_withheld_and_postponed_in_score_report(self) -> None:
        # R5: one submitted, one withheld, one only postponed
        rec_sub = _make_forecast(
            101,
            submit_status="submitted",
            payload={"probability_yes": 0.8},
        )
        rec_with = _make_forecast(
            102,
            submit_status="withheld",
            submitted_at=None,
            payload={"probability_yes": 0.2},
        )
        rec_post = _make_forecast(
            103,
            submit_status="postponed",
            submitted_at=None,
            payload={"probability_yes": 0.3},
        )
        latest = {
            (101, "main"): _make_resolution(101, resolution="yes"),
            (102, "main"): _make_resolution(102, resolution="yes"),
            (103, "main"): _make_resolution(103, resolution="yes"),
        }
        text_r5 = score_report([rec_sub, rec_with, rec_post], latest, variant=None)
        self.assertIn("Counts: attempted=3 scored=1 failed=1 withheld=1 unscorable=(none)", text_r5)
        self.assertIn(
            "Note: 1 withheld questions are left out; "
            "do not compare these means with a profile that withheld another number.",
            text_r5,
        )
        self.assertIn("binary: mean=67.8072 (n=1)", text_r5)

        # R6: only a withheld record -> failed=0 withheld=1, note, then "no data" lines
        text_r6 = score_report([rec_with], latest, variant=None)
        lines_r6 = text_r6.splitlines()
        self.assertIn(
            "Counts: attempted=1 scored=0 failed=0 withheld=1 unscorable=(none)", lines_r6
        )
        note_line = (
            "Note: 1 withheld questions are left out; "
            "do not compare these means with a profile that withheld another number."
        )
        self.assertIn(note_line, lines_r6)
        self.assertLess(
            lines_r6.index(note_line),
            lines_r6.index("Baseline means by type: no data"),
        )

        # R7: old log (no withheld) has neither withheld= nor Note:
        text_r7 = score_report([rec_sub], latest, variant=None)
        self.assertIn("Counts: attempted=1 scored=1 failed=0 unscorable=(none)", text_r7)
        self.assertNotIn("withheld=", text_r7)
        self.assertNotIn("Note:", text_r7)


class TestCliStage1(unittest.TestCase):
    def setUp(self) -> None:
        self._connect = patch.object(socket.socket, "connect", _block_network)
        self._connect_ex = patch.object(socket.socket, "connect_ex", _block_network)
        self._connect.start()
        self._connect_ex.start()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()
        self._connect_ex.stop()
        self._connect.stop()

    def test_corrupt_log_line_warns_and_produces_full_report_and_look_log(self) -> None:
        log_dir = self.tmp_path / "log"
        looks_path = self.tmp_path / "comparisons" / "looks.jsonl"
        store = ForecastLogStore(log_dir)
        store.forecasts_path.parent.mkdir(parents=True, exist_ok=True)
        store.forecasts_path.write_text('{"corrupt\n', encoding="utf-8")
        store.append_forecast(_make_forecast(30, payload={"probability_yes": 0.8}))
        append_jsonl(
            log_dir / "resolutions.jsonl",
            _make_resolution(30, resolution="yes").to_json_dict(),
        )

        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_main(
                [
                    "score",
                    "--log-dir",
                    str(log_dir),
                    "--looks-path",
                    str(looks_path),
                ]
            )

        self.assertEqual(code, 0)
        self.assertIn("WARNING:", err.getvalue())
        self.assertIn("[1]", err.getvalue())
        self.assertIn("67.8072", out.getvalue())

        looks = [json.loads(line) for line in looks_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(looks), 1)
        self.assertEqual(looks[0]["command"], "score")
        self.assertEqual(looks[0]["n_questions"], 1)


if __name__ == "__main__":
    unittest.main()
