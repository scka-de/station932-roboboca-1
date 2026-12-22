from __future__ import annotations

import json
import socket
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

from forecasting_tools.data_models.questions import BinaryQuestion, QuestionState

from evaluation.records import SCHEMA_VERSION, ResolutionRecord
from evaluation.resolutions import fetch_resolutions, load_latest, resolution_for
from forecast_log.records import ForecastRecord
from forecast_log.store import read_jsonl


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


def _make_forecast(
    question_id: int,
    post_id: int,
    *,
    account: str = "main",
    question_type: str = "binary",
    close_time: str = "2027-01-01T12:00:00+00:00",
    submit_status: str = "dry_run",
) -> ForecastRecord:
    return ForecastRecord(
        schema_version=1,
        record_id=f"rec-{question_id}",
        run_id="run-1",
        variant="variant-a",
        account=account,
        config_hash="0123456789ab",
        source_hash="fedcba987654",
        question_id=question_id,
        post_id=post_id,
        question_type=question_type,
        question={"title": f"Q {question_id}", "close_time": close_time},
        already_forecasted=False,
        started_at="2027-01-01T09:00:00+00:00",
        predicted_at="2027-01-01T09:05:00+00:00",
        finished_at="2027-01-01T09:06:00+00:00",
        status="ok",
        error=None,
        research=[],
        members=[],
        members_configured=1,
        members_used=1,
        aggregation="median(1)",
        payload={"probability_yes": 0.6} if question_type == "binary" else None,
        payload_problems=[] if question_type == "binary" else None,
        publish=(submit_status == "submitted"),
        submit_status=submit_status,
        submitted_at="2027-01-01T09:05:30+00:00" if submit_status == "submitted" else None,
        submit_error=None,
        comment_status="posted" if submit_status == "submitted" else "not_attempted",
        cost_usd=None,
        llm_calls=None,
    )


def _make_api_question(
    question_id: int,
    post_id: int,
    *,
    api_status: str = "resolved",
    resolution: str | None = "yes",
    resolved_at: datetime | None = None,
    my_score_data: dict[str, Any] | None = None,
    agg_score_data: dict[str, Any] | None = None,
) -> BinaryQuestion:
    q_json: dict[str, Any] = {
        "id": question_id,
        "status": api_status,
        "actual_close_time": "2027-01-01T12:00:00Z",
        "spot_scoring_time": "2027-01-01T12:00:00Z",
        "cp_reveal_time": "2027-01-01T12:00:00Z",
        "my_forecasts": {
            "history": [],
            "score_data": my_score_data or {},
        },
    }
    if agg_score_data is not None:
        q_json["aggregations"] = {
            "recency_weighted": {"score_data": agg_score_data}
        }
    return BinaryQuestion(
        question_text=f"Q {question_id}",
        id_of_question=question_id,
        id_of_post=post_id,
        state=QuestionState(api_status) if api_status in {"open", "closed", "resolved", "upcoming"} else QuestionState.OPEN,
        resolution_string=resolution,
        actual_resolution_time=resolved_at or datetime(2027, 1, 2, 0, 0, tzinfo=timezone.utc),
        api_json={"id": post_id, "question": q_json},
    )


class _FakeClient:
    def __init__(self, responses: dict[int, Any]) -> None:
        self.responses = responses
        self.calls: list[tuple[int, str]] = []

    def get_question_by_post_id(
        self, post_id: int, group_question_mode: str = "exclude"
    ) -> Any:
        self.calls.append((post_id, group_question_mode))
        val = self.responses[post_id]
        if isinstance(val, Exception):
            raise val
        return val


class TestResolutions(unittest.TestCase):
    def setUp(self) -> None:
        self._connect = patch.object(socket.socket, "connect", _block_network)
        self._connect_ex = patch.object(socket.socket, "connect_ex", _block_network)
        self._connect.start()
        self._connect_ex.start()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.path = Path(self._tmpdir.name) / "resolutions.jsonl"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()
        self._connect_ex.stop()
        self._connect.stop()

    def test_group_post_writes_only_logged_question_and_own_scores(self) -> None:
        now = datetime(2027, 1, 3, 0, 0, tzinfo=timezone.utc)
        forecasts = [_make_forecast(101, 900, submit_status="submitted")]
        q_logged = _make_api_question(
            101,
            900,
            my_score_data={"spot_peer_score": 12.5, "spot_baseline_score": 30.0},
            agg_score_data={"spot_peer_score": 99.0, "spot_baseline_score": 99.0},
        )
        q_unlogged = _make_api_question(
            102,
            900,
            my_score_data={"spot_peer_score": -5.0},
            agg_score_data={"spot_peer_score": 88.0},
        )
        client = _FakeClient({900: [q_logged, q_unlogged]})

        summary = fetch_resolutions(client, forecasts, self.path, account="main", now=now)
        self.assertEqual(client.calls, [(900, "unpack_subquestions")])
        self.assertEqual(summary.checked, 1)
        self.assertEqual(summary.resolved, 1)
        self.assertEqual(summary.errors, {})

        raw_lines = self.path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(raw_lines), 1)
        raw_obj = json.loads(raw_lines[0])
        self.assertNotIn("api_json", raw_obj)
        self.assertNotIn("aggregations", raw_obj)
        self.assertEqual(raw_obj["question_id"], 101)
        self.assertEqual(
            raw_obj["score_data"],
            {"spot_peer_score": 12.5, "spot_baseline_score": 30.0},
        )

    def test_recheck_appends_row_and_picks_up_changed_resolution(self) -> None:
        t1 = datetime(2027, 1, 3, 0, 0, tzinfo=timezone.utc)
        t2 = t1 + timedelta(days=8)
        t3 = t2 + timedelta(days=8)
        forecasts = [_make_forecast(201, 901)]

        client1 = _FakeClient({901: _make_api_question(201, 901, resolution="yes")})
        fetch_resolutions(client1, forecasts, self.path, account="main", now=t1)

        # Within 7 days of t1: settled and recently checked -> not due
        client_skip = _FakeClient({901: _make_api_question(201, 901, resolution="yes")})
        s_skip = fetch_resolutions(
            client_skip, forecasts, self.path, account="main", now=t1 + timedelta(days=3)
        )
        self.assertEqual(s_skip.checked, 0)
        self.assertEqual(client_skip.calls, [])

        # Over 7 days later (still within 30 days of resolved_at): unchanged fetch still appends row
        client2 = _FakeClient({901: _make_api_question(201, 901, resolution="yes")})
        fetch_resolutions(client2, forecasts, self.path, account="main", now=t2)
        rows = read_jsonl(self.path, ResolutionRecord.from_json_dict).records
        self.assertEqual(len(rows), 2)
        latest = load_latest(rows)
        self.assertEqual(latest[(201, "main")].pulled_at, t2.isoformat())

        # Re-resolution picked up
        client3 = _FakeClient({901: _make_api_question(201, 901, resolution="no")})
        fetch_resolutions(client3, forecasts, self.path, account="main", now=t3)
        rows = read_jsonl(self.path, ResolutionRecord.from_json_dict).records
        self.assertEqual(len(rows), 3)
        latest = load_latest(rows)
        self.assertEqual(latest[(201, "main")].resolution, "no")

    def test_submitted_without_score_data_stays_unsettled_and_rechecks_after_20h(self) -> None:
        t1 = datetime(2027, 1, 3, 0, 0, tzinfo=timezone.utc)
        forecasts = [_make_forecast(301, 902, submit_status="submitted")]
        client1 = _FakeClient({902: _make_api_question(301, 902, my_score_data={})})
        fetch_resolutions(client1, forecasts, self.path, account="main", now=t1)

        # 10 hours later: not due yet
        client_early = _FakeClient({902: _make_api_question(301, 902, my_score_data={"spot_peer_score": 5.0})})
        s_early = fetch_resolutions(
            client_early, forecasts, self.path, account="main", now=t1 + timedelta(hours=10)
        )
        self.assertEqual(s_early.checked, 0)

        # 21 hours later: unsettled -> due, picks up score_data
        client_late = _FakeClient({902: _make_api_question(301, 902, my_score_data={"spot_peer_score": 5.0})})
        s_late = fetch_resolutions(
            client_late, forecasts, self.path, account="main", now=t1 + timedelta(hours=21)
        )
        self.assertEqual(s_late.checked, 1)
        latest = load_latest(read_jsonl(self.path, ResolutionRecord.from_json_dict).records)
        self.assertEqual(latest[(301, "main")].score_data, {"spot_peer_score": 5.0})

    def test_ordering_cap_conditional_and_partial_errors(self) -> None:
        now = datetime(2027, 1, 3, 0, 0, tzinfo=timezone.utc)
        forecasts = [
            _make_forecast(401, 911),
            _make_forecast(402, 912),
            _make_forecast(403, 913),
            _make_forecast(404, 914, close_time="2028-01-01T00:00:00+00:00"),  # not closed
            _make_forecast(405, 915, question_type="conditional"),  # conditional skipped
        ]
        client = _FakeClient(
            {
                911: RuntimeError("http 500"),
                912: _make_api_question(402, 912, api_status="resolved", resolution=None),  # hidden
                913: _make_api_question(403, 913, api_status="closed", resolution=None),
            }
        )
        summary = fetch_resolutions(
            client, forecasts, self.path, account="main", now=now, max_posts=2
        )
        self.assertEqual(summary.left_out_by_cap, 1)
        self.assertEqual(summary.skipped_conditional, 1)
        self.assertIn(911, summary.errors)
        self.assertEqual(summary.checked, 1)
        self.assertEqual(summary.hidden, 1)

    def test_resolution_for_prefers_visible_resolution_across_accounts(self) -> None:
        r_hidden = ResolutionRecord(
            schema_version=SCHEMA_VERSION,
            question_id=501,
            post_id=920,
            account="second",
            status="hidden",
            resolution=None,
            range_lower=None,
            range_upper=None,
            actual_close_time=None,
            spot_scoring_time=None,
            cp_reveal_time=None,
            resolved_at=None,
            score_data={},
            pulled_at="2027-01-04T00:00:00+00:00",
        )
        r_visible = ResolutionRecord(
            schema_version=SCHEMA_VERSION,
            question_id=501,
            post_id=920,
            account="main",
            status="resolved",
            resolution="yes",
            range_lower=None,
            range_upper=None,
            actual_close_time=None,
            spot_scoring_time=None,
            cp_reveal_time=None,
            resolved_at="2027-01-02T00:00:00+00:00",
            score_data={"spot_peer_score": 10.0},
            pulled_at="2027-01-03T00:00:00+00:00",
        )
        latest = load_latest([r_visible, r_hidden])
        chosen = resolution_for(latest, 501)
        self.assertEqual(chosen, r_visible)

    def test_conversion_error_on_bad_post_continues_to_good_post(self) -> None:
        now = datetime(2027, 1, 3, 0, 0, tzinfo=timezone.utc)
        forecasts = [
            _make_forecast(601, 930),
            _make_forecast(602, 930),
            _make_forecast(603, 931),
        ]
        # First subquestion on post 930 is valid, second has an unparseable timestamp -> whole post 930 fails with 0 rows written
        q_ok_in_bad_post = _make_api_question(601, 930)
        q_bad = _make_api_question(602, 930)
        q_bad.api_json["question"]["actual_close_time"] = "not-a-timestamp"
        q_good = _make_api_question(603, 931, resolution="no")

        client = _FakeClient({930: [q_ok_in_bad_post, q_bad], 931: q_good})
        summary = fetch_resolutions(client, forecasts, self.path, account="main", now=now)

        self.assertIn(930, summary.errors)
        self.assertNotIn(931, summary.errors)
        self.assertEqual(summary.checked, 1)
        rows = read_jsonl(self.path, ResolutionRecord.from_json_dict).records
        self.assertEqual([r.question_id for r in rows], [603])

    def test_iso_date_range_bounds_converted_to_unix_seconds(self) -> None:
        now = datetime(2027, 1, 3, 0, 0, tzinfo=timezone.utc)
        forecasts = [_make_forecast(610, 932)]
        q = _make_api_question(610, 932, resolution="2027-01-02T00:00:00Z")
        q.api_json["question"]["resolution_lower_bound"] = "2027-01-01T00:00:00Z"
        q.api_json["question"]["resolution_upper_bound"] = "2027-01-05T00:00:00Z"

        client = _FakeClient({932: q})
        summary = fetch_resolutions(client, forecasts, self.path, account="main", now=now)
        self.assertEqual(summary.errors, {})
        rows = read_jsonl(self.path, ResolutionRecord.from_json_dict).records
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].range_lower, 1798761600.0)
        self.assertEqual(rows[0].range_upper, 1799107200.0)

    def test_append_oserror_stops_fetch(self) -> None:
        now = datetime(2027, 1, 3, 0, 0, tzinfo=timezone.utc)
        forecasts = [_make_forecast(620, 933)]
        client = _FakeClient({933: _make_api_question(620, 933)})
        with patch("evaluation.resolutions.append_jsonl", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                fetch_resolutions(client, forecasts, self.path, account="main", now=now)

    def test_missing_logged_closed_question_reported_while_other_rows_written(self) -> None:
        now = datetime(2027, 1, 3, 0, 0, tzinfo=timezone.utc)
        forecasts = [
            _make_forecast(630, 934),
            _make_forecast(631, 934),
        ]
        # Reply includes 630 but omits logged closed question 631
        client = _FakeClient({934: [_make_api_question(630, 934)]})
        summary = fetch_resolutions(client, forecasts, self.path, account="main", now=now)

        self.assertEqual(summary.checked, 1)
        self.assertIn(934, summary.errors)
        self.assertIn("631", summary.errors[934])
        rows = read_jsonl(self.path, ResolutionRecord.from_json_dict).records
        self.assertEqual([r.question_id for r in rows], [630])


if __name__ == "__main__":
    unittest.main()
