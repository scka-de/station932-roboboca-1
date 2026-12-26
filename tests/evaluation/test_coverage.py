from __future__ import annotations

import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import evaluation.__main__ as eval_cli
from evaluation.coverage import (
    CoverageError,
    NoPosts,
    QuestionState,
    check_coverage,
    fetch_states,
    format_coverage,
    read_known_questions,
)


class _FakeResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload


def _dt(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(UTC)


def _state(
    qid: int,
    *,
    open_time: str | None = "2027-01-10T10:00:00Z",
    close_time: str | None = "2027-01-11T12:00:00Z",
    forecasts: int | None = 0,
    conditional: bool = False,
) -> QuestionState:
    return QuestionState(
        question_id=qid,
        post_id=qid + 10000,
        open_time=_dt(open_time) if open_time is not None else None,
        close_time=_dt(close_time) if close_time is not None else None,
        forecasts=forecasts,
        conditional=conditional,
    )


class TestCoverageGroups(unittest.TestCase):
    def test_all_group_rules_and_boundaries(self) -> None:
        now = _dt("2027-01-10T12:00:00Z")
        since = _dt("2027-01-09T00:00:00Z")

        states = [
            _state(1, open_time="2027-01-10T10:00:00Z"),  # waiting
            _state(2, open_time="2027-01-10T11:30:00Z"),  # fresh
            _state(3, open_time="2027-01-10T11:00:00Z"),  # fresh (60m exact)
            _state(4, open_time="2027-01-10T10:00:00Z", forecasts=1),  # answered
            _state(5, close_time="2027-01-10T11:00:00Z"),  # missed (1h)
            _state(6, close_time="2027-01-10T09:00:00Z"),  # missed_earlier (3h exact)
            _state(
                7, open_time="2027-01-01T00:00:00Z", close_time="2027-01-08T23:00:00Z"
            ),  # before since
            _state(8, open_time="2027-01-11T00:00:00Z"),  # opens tomorrow -> left out
            _state(9, forecasts=None),  # unreadable
            _state(10, open_time=None),  # unreadable
            _state(11, close_time=None),  # unreadable
            _state(12, open_time="2027-01-10T10:00:00Z"),  # known
            _state(13, open_time="2027-01-10T10:00:00Z", conditional=True),  # conditional
        ]
        rep = check_coverage(states, now=now, since=since, known={12})
        self.assertEqual(rep.waiting, (1,))
        self.assertEqual(rep.fresh, (2, 3))
        self.assertEqual(rep.answered, (4,))
        self.assertEqual(rep.missed, (5,))
        self.assertEqual(rep.missed_earlier, (6,))
        self.assertEqual(rep.unreadable, (9, 10, 11))
        self.assertEqual(rep.known, (12,))
        self.assertEqual(rep.conditional, (13,))
        self.assertFalse(rep.ok)

        # Open since 2026-12-01, with since = 11:30 today -> fresh
        rep_since = check_coverage(
            [_state(20, open_time="2026-12-01T00:00:00Z")],
            now=now,
            since=_dt("2027-01-10T11:30:00Z"),
        )
        self.assertEqual(rep_since.fresh, (20,))
        self.assertTrue(rep_since.ok)

        # 47h -> missed_earlier; 48h -> left out
        rep_48 = check_coverage(
            [
                _state(21, open_time="2027-01-01T00:00:00Z", close_time="2027-01-08T13:00:00Z"),
                _state(22, open_time="2027-01-01T00:00:00Z", close_time="2027-01-08T12:00:00Z"),
            ],
            now=now,
            since=_dt("2027-01-01T00:00:00Z"),
        )
        self.assertEqual(rep_48.missed_earlier, (21,))
        self.assertEqual(rep_48.missed, ())
        self.assertTrue(rep_48.ok)

        # Known and conditional alone keep ok True
        rep_ok = check_coverage(
            [
                _state(30, open_time="2027-01-10T10:00:00Z"),
                _state(31, open_time="2027-01-10T10:00:00Z", conditional=True),
            ],
            now=now,
            since=since,
            known={30},
        )
        self.assertTrue(rep_ok.ok)
        self.assertEqual(rep_ok.known, (30,))
        self.assertEqual(rep_ok.conditional, (31,))

        # Format output: counts on line 1, ids per non-empty group except answered
        formatted = format_coverage(rep)
        lines = formatted.splitlines()
        self.assertIn("answered=1", lines[0])
        self.assertIn("waiting=1", lines[0])
        self.assertFalse(any(ln.startswith("answered:") for ln in lines))
        self.assertIn("waiting: 1", lines)
        self.assertIn("missed: 5", lines)
        self.assertIn("unreadable: 9, 10, 11", lines)

    def test_c1_c2_c5_closing_soon_boundaries_and_ok_unchanged(self) -> None:
        now = _dt("2027-01-10T12:00:00Z")
        since = _dt("2027-01-09T00:00:00Z")

        # C1: open 31 min, closes in 74 min -> fresh and closing_soon; ok stays True
        r1 = check_coverage(
            [_state(101, open_time="2027-01-10T11:29:00Z", close_time="2027-01-10T13:14:00Z")],
            now=now,
            since=since,
        )
        self.assertEqual(r1.fresh, (101,))
        self.assertEqual(r1.closing_soon, (101,))
        self.assertTrue(r1.ok)

        # C2: open 30 min + closes in 74 min, OR open 31 min + closes in 75 min -> not closing_soon
        r2 = check_coverage(
            [
                _state(102, open_time="2027-01-10T11:30:00Z", close_time="2027-01-10T13:14:00Z"),
                _state(103, open_time="2027-01-10T11:29:00Z", close_time="2027-01-10T13:15:00Z"),
            ],
            now=now,
            since=since,
        )
        self.assertEqual(r2.closing_soon, ())

        # C5: open 90 min in total, checked at minute 40 (50 min left) -> closing_soon
        r5 = check_coverage(
            [_state(104, open_time="2027-01-10T11:20:00Z", close_time="2027-01-10T12:50:00Z")],
            now=now,
            since=since,
        )
        self.assertEqual(r5.closing_soon, (104,))

    def test_r1_r2_r7_withheld_group_ordering_and_cli_log_dir(self) -> None:
        from forecast_log.records import SCHEMA_VERSION, LogEvent
        from forecast_log.store import ForecastLogStore

        now = _dt("2027-01-10T12:00:00Z")
        since = _dt("2027-01-09T00:00:00Z")

        # R1: withheld question, open 2 hours, closes in 20 minutes
        q_open = _state(
            201,
            open_time="2027-01-10T10:00:00Z",
            close_time="2027-01-10T12:20:00Z",
            forecasts=0,
        )
        rep1 = check_coverage([q_open], now=now, since=since, withheld={201})
        self.assertEqual(rep1.withheld, (201,))
        self.assertEqual(rep1.waiting, ())
        self.assertEqual(rep1.closing_soon, ())
        self.assertEqual(rep1.missed, ())
        self.assertTrue(rep1.ok)
        fmt1 = format_coverage(rep1)
        self.assertIn("withheld=1", fmt1.splitlines()[0])
        self.assertIn("withheld: 201", fmt1.splitlines())

        # R2: same id answered on Metaculus -> answered; postponed (not in withheld) -> waiting + closing_soon
        q_ans = _state(
            201,
            open_time="2027-01-10T10:00:00Z",
            close_time="2027-01-10T12:20:00Z",
            forecasts=1,
        )
        rep_ans = check_coverage([q_ans], now=now, since=since, withheld={201})
        self.assertEqual(rep_ans.answered, (201,))
        self.assertEqual(rep_ans.withheld, ())

        rep_post = check_coverage([q_open], now=now, since=since, withheld=())
        self.assertEqual(rep_post.waiting, (201,))
        self.assertEqual(rep_post.closing_soon, (201,))
        self.assertEqual(rep_post.withheld, ())
        self.assertFalse(rep_post.ok)
        # R7: old logs (no withheld) only add withheld=0 to the first line
        fmt_zero = format_coverage(rep_post)
        self.assertIn("withheld=0", fmt_zero.splitlines()[0])
        self.assertFalse(any(ln.startswith("withheld:") for ln in fmt_zero.splitlines()))

        # Withheld closed at or before since -> excluded; without readable close_time -> listed
        q_old = _state(
            202, open_time="2027-01-01T00:00:00Z", close_time="2027-01-09T00:00:00Z", forecasts=0
        )
        q_noclose = _state(203, open_time="2027-01-10T10:00:00Z", close_time=None, forecasts=0)
        rep_edge = check_coverage([q_old, q_noclose], now=now, since=since, withheld={202, 203})
        self.assertEqual(rep_edge.withheld, (203,))
        self.assertEqual(rep_edge.unreadable, ())

        # CLI coverage --log-dir always reads withheld ids from events.jsonl
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "log"
            store = ForecastLogStore(log_dir)
            store.append_event(
                LogEvent(
                    schema_version=SCHEMA_VERSION,
                    event="release_decision",
                    run_id="run-w",
                    at="2027-01-10T11:00:00+00:00",
                    question_id=201,
                    data={"publish": True, "action": "withhold", "reason": "price_far"},
                )
            )
            out = io.StringIO()
            err = io.StringIO()
            with (
                patch.dict(os.environ, {"METACULUS_TOKEN": "tok-12345678"}, clear=True),
                patch.object(eval_cli, "fetch_states", return_value=[q_open]),
                patch.object(eval_cli, "datetime") as dt_mock,
                redirect_stdout(out),
                redirect_stderr(err),
            ):
                dt_mock.now.return_value = now
                code = eval_cli.main(
                    [
                        "coverage",
                        "--since",
                        "2027-01-09T00:00:00Z",
                        "--log-dir",
                        str(log_dir),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("withheld=1", out.getvalue())
            self.assertIn("withheld: 201", out.getvalue())


class TestFetchStatesAndCli(unittest.TestCase):
    def test_fetch_pagination_dedup_groups_unknown_type_close_min_and_null_history(self) -> None:
        calls: list[dict[str, Any]] = []
        sleeps: list[float] = []

        def _post(
            pid: int,
            qid: int,
            *,
            actual_close: str | None = None,
            scheduled_close: str = "2027-01-11T12:00:00Z",
            history: Any = (),
            q_type: str = "binary",
        ) -> dict[str, Any]:
            return {
                "id": pid,
                "question": {
                    "id": qid,
                    "type": q_type,
                    "open_time": "2027-01-10T10:00:00Z",
                    "actual_close_time": actual_close,
                    "scheduled_close_time": scheduled_close,
                    "my_forecasts": {
                        "history": list(history) if isinstance(history, tuple) else history
                    },
                    "aggregations": {"recency_weighted": {"latest": {"centers": [0.77]}}},
                },
            }

        page1 = [_post(1000 + i, 100 + i) for i in range(100)]
        page2 = [
            # Repeated id 100 -> kept once
            _post(2000, 100),
            # Group of 3 -> 3 states; scheduled close tomorrow, actual close today 11:00 -> uses 11:00
            {
                "id": 2001,
                "group_of_questions": {
                    "questions": [
                        {
                            "id": 501,
                            "open_time": "2027-01-10T10:00:00Z",
                            "actual_close_time": "2027-01-10T11:00:00Z",
                            "scheduled_close_time": "2027-01-11T12:00:00Z",
                            "my_forecasts": {"history": []},
                        },
                        {
                            "id": 502,
                            "open_time": "2027-01-10T10:00:00Z",
                            "scheduled_close_time": "2027-01-11T12:00:00Z",
                            "my_forecasts": {"history": None},
                        },
                        {
                            "id": 503,
                            "type": "future_unknown_type",
                            "open_time": "2027-01-10T10:00:00Z",
                            "scheduled_close_time": "2027-01-11T12:00:00Z",
                            "my_forecasts": {"history": [{"x": 1}]},
                        },
                    ]
                },
            },
            # Notebook ignored; conditional marked conditional=True
            {"id": 2002, "notebook": {"markdown": "hello"}},
            {
                "id": 2003,
                "conditional": {
                    "question_yes": {
                        "id": 601,
                        "open_time": "2027-01-10T10:00:00Z",
                        "scheduled_close_time": "2027-01-11T12:00:00Z",
                        "my_forecasts": {"history": []},
                    },
                    "question_no": {
                        "id": 602,
                        "open_time": "2027-01-10T10:00:00Z",
                        "scheduled_close_time": "2027-01-11T12:00:00Z",
                        "my_forecasts": {"history": []},
                    },
                },
            },
        ]
        pages = iter(
            [_FakeResponse(200, {"results": page1}), _FakeResponse(200, {"results": page2})]
        )

        def fake_get(
            url: str, *, headers: dict[str, str], params: dict[str, Any], timeout: float
        ) -> Any:
            calls.append({"url": url, "headers": headers, "params": params, "timeout": timeout})
            return next(pages)

        states = fetch_states(
            "bot-testing-area", token="tok-secret-999", get=fake_get, sleep=sleeps.append
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["params"]["with_cp"], "true")
        self.assertEqual(calls[0]["params"]["offset"], 0)
        self.assertEqual(calls[1]["params"]["offset"], 100)
        self.assertEqual(sleeps, [1.0])

        by_id = {s.question_id: s for s in states}
        # 100 from page 1 + 3 group + 2 conditional = 105 (duplicate 100 removed, notebook ignored)
        self.assertEqual(len(states), 105)
        self.assertEqual(by_id[501].close_time, _dt("2027-01-10T11:00:00Z"))
        self.assertIsNone(by_id[502].forecasts)
        self.assertEqual(by_id[503].forecasts, 1)
        self.assertTrue(by_id[601].conditional)
        self.assertTrue(by_id[602].conditional)

        # Scheduled tomorrow + actual today 11:00 -> classified as missed
        rep = check_coverage(
            [by_id[501]], now=_dt("2027-01-10T12:00:00Z"), since=_dt("2027-01-09T00:00:00Z")
        )
        self.assertEqual(rep.missed, (501,))

    def test_fetch_errors_and_empty_posts_scrub_token(self) -> None:
        token = "SUPER_SECRET_TOKEN_XYZ"
        attempts = {"n": 0}

        def always_boom(*args: Any, **kwargs: Any) -> Any:
            attempts["n"] += 1
            raise RuntimeError(f"failed with {token}")

        with self.assertRaises(CoverageError) as ctx:
            fetch_states("bot-testing-area", token=token, get=always_boom, sleep=lambda _s: None)
        self.assertEqual(attempts["n"], 3)
        self.assertNotIn(token, str(ctx.exception))

        # Zero posts -> NoPosts (which is a CoverageError) (C4)
        with self.assertRaises(NoPosts) as ctx_empty:
            fetch_states(
                "bot-testing-area",
                token=token,
                get=lambda *a, **k: _FakeResponse(200, {"results": []}),
                sleep=lambda _s: None,
            )
        self.assertIsInstance(ctx_empty.exception, CoverageError)

        # C3: question without an id in post 46224 -> unreadable = (-46224,)
        states_noid = fetch_states(
            "bot-testing-area",
            token=token,
            get=lambda *a, **k: _FakeResponse(
                200,
                {
                    "results": [
                        {
                            "id": 46224,
                            "question": {
                                "open_time": "2027-01-10T10:00:00Z",
                                "scheduled_close_time": "2027-01-11T12:00:00Z",
                                "my_forecasts": {"history": []},
                            },
                        }
                    ]
                },
            ),
            sleep=lambda _s: None,
        )
        rep_noid = check_coverage(
            states_noid,
            now=_dt("2027-01-10T12:00:00Z"),
            since=_dt("2027-01-09T00:00:00Z"),
        )
        self.assertEqual(rep_noid.unreadable, (-46224,))

    def test_read_known_questions_and_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            known_file = Path(tmp) / "known_questions.txt"
            known_file.write_text("# comment\n101 # accepted\n\n202\n", encoding="utf-8")
            self.assertEqual(read_known_questions(known_file), {101, 202})

            # Exit 0 when ok, 1 when attention
            out0, err0 = io.StringIO(), io.StringIO()
            with (
                patch.dict(os.environ, {"METACULUS_TOKEN": "tok-12345678"}, clear=True),
                patch.object(
                    eval_cli,
                    "fetch_states",
                    return_value=[_state(101, open_time="2027-01-10T10:00:00Z")],
                ),
                patch.object(eval_cli, "datetime") as dt_mock,
                redirect_stdout(out0),
                redirect_stderr(err0),
            ):
                dt_mock.now.return_value = _dt("2027-01-10T12:00:00Z")
                code0 = eval_cli.main(
                    ["coverage", "--since", "2027-01-09T00:00:00Z", "--known", str(known_file)]
                )
            self.assertEqual(code0, 0)
            self.assertIn("known=1", out0.getvalue())

            out1, err1 = io.StringIO(), io.StringIO()
            with (
                patch.dict(os.environ, {"METACULUS_TOKEN": "tok-12345678"}, clear=True),
                patch.object(
                    eval_cli,
                    "fetch_states",
                    return_value=[_state(999, open_time="2027-01-10T10:00:00Z")],
                ),
                patch.object(eval_cli, "datetime") as dt_mock,
                redirect_stdout(out1),
                redirect_stderr(err1),
            ):
                dt_mock.now.return_value = _dt("2027-01-10T12:00:00Z")
                code1 = eval_cli.main(["coverage", "--since", "2027-01-09T00:00:00Z"])
            self.assertEqual(code1, 1)
            self.assertIn("waiting: 999", out1.getvalue())

            # Unexpected error -> exit 2, not 1
            out2, err2 = io.StringIO(), io.StringIO()
            with (
                patch.dict(os.environ, {"METACULUS_TOKEN": "tok-12345678"}, clear=True),
                patch.object(eval_cli, "fetch_states", side_effect=RuntimeError("unexpected")),
                redirect_stdout(out2),
                redirect_stderr(err2),
            ):
                code2 = eval_cli.main(["coverage", "--since", "2027-01-09T00:00:00Z"])
            self.assertEqual(code2, 2)


if __name__ == "__main__":
    unittest.main()
