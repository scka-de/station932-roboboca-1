from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import requests

from bot_runtime.bot import GuardedMetaculusClient
from bot_runtime.posting import PendingComment, PendingComments, settle_comments


class _Resp:
    def __init__(self, status_code: int, payload: Any = None, *, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text or json.dumps(payload) if payload is not None else text
        self.reason = "OK" if 200 <= status_code < 300 else "ERR"
        self.url = "https://www.metaculus.com/api/comments/create/"

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


def _client() -> GuardedMetaculusClient:
    return GuardedMetaculusClient(
        token="test-token",
        sleep_seconds_between_requests=0.0,
        sleep_jitter_seconds=0.0,
    )


class TestSettleComments(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime(2027, 2, 1, 12, 0, 0, tzinfo=UTC)
        self.recent_entry = {"start_time": (self.now - timedelta(minutes=5)).timestamp()}

    def test_s1_comment_60s_vs_61s_before_saved_at(self) -> None:
        saved_at = self.now - timedelta(minutes=10)
        for delta_s, expect_sent in ((60, False), (61, True)):
            with self.subTest(delta_s=delta_s):
                with tempfile.TemporaryDirectory() as tmp:
                    pending = PendingComments(Path(tmp))
                    pending.save(PendingComment(101, 201, "reasoning text", saved_at))
                    created = (saved_at - timedelta(seconds=delta_s)).isoformat()

                    def fake_get(url: str, *, _created: str = created, **kw: Any) -> _Resp:
                        if url.endswith("/users/me/"):
                            return _Resp(200, {"id": 99})
                        if url.endswith("/posts/201/"):
                            return _Resp(
                                200,
                                {
                                    "question": {
                                        "id": 101,
                                        "my_forecasts": {"history": [self.recent_entry]},
                                    }
                                },
                            )
                        return _Resp(200, {"results": [{"on_post": 201, "created_at": _created}]})

                    posted: list[dict[str, Any]] = []

                    def fake_post(
                        url: str,
                        *,
                        json: dict[str, Any],
                        _posted: list[dict[str, Any]] = posted,
                        **kw: Any,
                    ) -> _Resp:
                        _posted.append(json)
                        return _Resp(200, {"id": 1})

                    with patch(
                        "forecasting_tools.helpers.metaculus_client.requests.post",
                        side_effect=fake_post,
                    ):
                        res = settle_comments(
                            _client(), pending, now=lambda: self.now, get=fake_get
                        )

                    if expect_sent:
                        self.assertEqual(res.sent, (101,))
                        self.assertEqual(res.already_there, ())
                        self.assertEqual(len(posted), 1)
                    else:
                        self.assertEqual(res.already_there, (101,))
                        self.assertEqual(res.sent, ())
                        self.assertEqual(posted, [])
                    self.assertEqual(pending.read(), ([], []))

    def test_s2_comments_unreadable_leaves_file_and_sends_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pending = PendingComments(Path(tmp))
            pending.save(PendingComment(101, 201, "text", self.now - timedelta(minutes=5)))

            def fake_get(url: str, **kw: Any) -> _Resp:
                if url.endswith("/users/me/"):
                    return _Resp(200, {"id": 99})
                if url.endswith("/posts/201/"):
                    return _Resp(
                        200,
                        {"question": {"id": 101, "my_forecasts": {"history": [self.recent_entry]}}},
                    )
                return _Resp(503)

            posted: list[Any] = []
            with patch(
                "forecasting_tools.helpers.metaculus_client.requests.post",
                side_effect=lambda *a, **k: posted.append(a) or _Resp(200),
            ):
                res = settle_comments(_client(), pending, now=lambda: self.now, get=fake_get)

            self.assertEqual(res.waiting, (101,))
            self.assertEqual(posted, [])
            self.assertEqual(len(pending.read()[0]), 1)

        # HTTP 200 with missing "results" or non-list "results" -> file stays, nothing sent
        for bad_payload in ({}, {"results": "x"}):
            with self.subTest(payload=bad_payload):
                with tempfile.TemporaryDirectory() as tmp:
                    pending = PendingComments(Path(tmp))
                    pending.save(PendingComment(101, 201, "text", self.now - timedelta(minutes=5)))

                    def fake_get_bad(
                        url: str, *, _payload: dict[str, Any] = bad_payload, **kw: Any
                    ) -> _Resp:
                        if url.endswith("/users/me/"):
                            return _Resp(200, {"id": 99})
                        if url.endswith("/posts/201/"):
                            return _Resp(
                                200,
                                {
                                    "question": {
                                        "id": 101,
                                        "my_forecasts": {"history": [self.recent_entry]},
                                    }
                                },
                            )
                        return _Resp(200, _payload)

                    posted_bad: list[Any] = []
                    with patch(
                        "forecasting_tools.helpers.metaculus_client.requests.post",
                        side_effect=lambda *a, _p=posted_bad, **k: _p.append(a) or _Resp(200),
                    ):
                        res_bad = settle_comments(
                            _client(), pending, now=lambda: self.now, get=fake_get_bad
                        )
                    self.assertEqual(res_bad.waiting, (101,))
                    self.assertEqual(posted_bad, [])
                    self.assertEqual(len(pending.read()[0]), 1)

    def test_s3_no_forecast_59m_stays_61m_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pending = PendingComments(Path(tmp))
            pending.save(PendingComment(101, 201, "t1", self.now - timedelta(minutes=59)))
            pending.save(PendingComment(102, 202, "t2", self.now - timedelta(minutes=61)))

            def fake_get(url: str, **kw: Any) -> _Resp:
                if url.endswith("/users/me/"):
                    return _Resp(200, {"id": 99})
                if url.endswith("/posts/201/"):
                    return _Resp(200, {"question": {"id": 101, "my_forecasts": {"history": []}}})
                if url.endswith("/posts/202/"):
                    return _Resp(200, {"question": {"id": 102, "my_forecasts": {"history": []}}})
                raise AssertionError(f"unexpected GET {url}")

            res = settle_comments(_client(), pending, now=lambda: self.now, get=fake_get)
            self.assertEqual(res.dropped, (102,))
            self.assertEqual(res.waiting, (101,))
            remaining, _ = pending.read()
            self.assertEqual([c.question_id for c in remaining], [101])

    def test_s4_http_403_refused_429_and_500_wait(self) -> None:
        for status_code, expect_refused in ((403, True), (429, False), (500, False)):
            with self.subTest(status_code=status_code):
                with tempfile.TemporaryDirectory() as tmp:
                    pending = PendingComments(Path(tmp))
                    pending.save(PendingComment(101, 201, "txt", self.now - timedelta(minutes=5)))

                    def fake_get(url: str, **kw: Any) -> _Resp:
                        if url.endswith("/users/me/"):
                            return _Resp(200, {"id": 99})
                        if url.endswith("/posts/201/"):
                            return _Resp(
                                200,
                                {
                                    "question": {
                                        "id": 101,
                                        "my_forecasts": {"history": [self.recent_entry]},
                                    }
                                },
                            )
                        return _Resp(200, {"results": []})

                    with patch(
                        "forecasting_tools.helpers.metaculus_client.requests.post",
                        return_value=_Resp(status_code),
                    ):
                        res = settle_comments(
                            _client(), pending, now=lambda: self.now, get=fake_get
                        )

                    if expect_refused:
                        self.assertEqual(res.refused, (101,))
                        self.assertEqual(pending.read(), ([], []))
                        ref_file = pending.refused_dir / "101.json"
                        self.assertTrue(ref_file.exists())
                        data = json.loads(ref_file.read_text(encoding="utf-8"))
                        self.assertEqual(data["reason"], "HTTP 403")
                    else:
                        self.assertEqual(res.waiting, (101,))
                        self.assertEqual(len(pending.read()[0]), 1)

    def test_s5_expired_24h_1m_refused_with_no_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pending = PendingComments(Path(tmp))
            pending.save(PendingComment(101, 201, "old", self.now - timedelta(hours=24, minutes=1)))

            def exploding_get(*a: Any, **k: Any) -> _Resp:
                raise AssertionError("no HTTP request should be made for 24h+ old file")

            res = settle_comments(_client(), pending, now=lambda: self.now, get=exploding_get)
            self.assertEqual(res.refused, (101,))
            data = json.loads((pending.refused_dir / "101.json").read_text(encoding="utf-8"))
            self.assertEqual(data["reason"], "gave up after 24 hours")

    def test_s6_clock_passes_60s_after_first_of_three_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pending = PendingComments(Path(tmp))
            for i in range(1, 4):
                pending.save(
                    PendingComment(100 + i, 200 + i, f"t{i}", self.now - timedelta(minutes=10 - i))
                )

            t = {"val": 0.0}

            def fake_get(url: str, **kw: Any) -> _Resp:
                if url.endswith("/users/me/"):
                    return _Resp(200, {"id": 99})
                if "/posts/" in url:
                    pid = int(url.rstrip("/").rsplit("/", 1)[-1])
                    return _Resp(
                        200,
                        {
                            "question": {
                                "id": pid - 100,
                                "my_forecasts": {"history": [self.recent_entry]},
                            }
                        },
                    )
                return _Resp(200, {"results": []})

            def fake_post(*a: Any, **k: Any) -> _Resp:
                t["val"] = 61.0
                return _Resp(200, {"id": 1})

            with patch(
                "forecasting_tools.helpers.metaculus_client.requests.post", side_effect=fake_post
            ):
                res = settle_comments(
                    _client(),
                    pending,
                    now=lambda: self.now,
                    get=fake_get,
                    clock=lambda: t["val"],
                )
            self.assertEqual(res.sent, (101,))
            self.assertEqual(res.waiting, (102, 103))

    def test_s7_users_me_timeout_sends_nothing_no_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pending = PendingComments(Path(tmp))
            pending.save(PendingComment(101, 201, "txt", self.now - timedelta(minutes=5)))

            def timeout_get(*a: Any, **k: Any) -> _Resp:
                raise requests.Timeout("timed out")

            res = settle_comments(_client(), pending, now=lambda: self.now, get=timeout_get)
            self.assertEqual(res.waiting, (101,))
            self.assertEqual(res.sent, ())

    def test_s8_group_post_two_questions_forecast_only_on_second(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pending = PendingComments(Path(tmp))
            pending.save(PendingComment(301, 500, "c1", self.now - timedelta(minutes=10)))
            pending.save(PendingComment(302, 500, "c2", self.now - timedelta(minutes=9)))

            def fake_get(url: str, **kw: Any) -> _Resp:
                if url.endswith("/users/me/"):
                    return _Resp(200, {"id": 99})
                if url.endswith("/posts/500/"):
                    return _Resp(
                        200,
                        {
                            "group_of_questions": {
                                "questions": [
                                    {"id": 301, "my_forecasts": {"history": []}},
                                    {"id": 302, "my_forecasts": {"history": [self.recent_entry]}},
                                ]
                            }
                        },
                    )
                return _Resp(200, {"results": []})

            with patch(
                "forecasting_tools.helpers.metaculus_client.requests.post",
                return_value=_Resp(200, {"id": 1}),
            ):
                res = settle_comments(_client(), pending, now=lambda: self.now, get=fake_get)
            self.assertEqual(res.sent, (302,))
            self.assertEqual(res.waiting, (301,))

    def test_s9_broken_json_moved_once_with_reason_and_others_settled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pending = PendingComments(Path(tmp))
            pending.pending_dir.mkdir(parents=True, exist_ok=True)
            (pending.pending_dir / "999.json").write_text("{broken json", encoding="utf-8")
            pending.save(PendingComment(101, 201, "good", self.now - timedelta(minutes=5)))

            def fake_get(url: str, **kw: Any) -> _Resp:
                if url.endswith("/users/me/"):
                    return _Resp(200, {"id": 99})
                if url.endswith("/posts/201/"):
                    return _Resp(
                        200,
                        {"question": {"id": 101, "my_forecasts": {"history": [self.recent_entry]}}},
                    )
                return _Resp(200, {"results": []})

            with patch(
                "forecasting_tools.helpers.metaculus_client.requests.post",
                return_value=_Resp(200, {"id": 1}),
            ):
                res = settle_comments(_client(), pending, now=lambda: self.now, get=fake_get)

            self.assertEqual(res.sent, (101,))
            self.assertFalse((pending.pending_dir / "999.json").exists())
            self.assertTrue((pending.refused_dir / "999.json").exists())
            reason_file = pending.refused_dir / "999.json.reason.json"
            self.assertTrue(reason_file.exists())
            self.assertEqual(
                pending.refused_since(self.now - timedelta(seconds=5)), ["999.json.reason.json"]
            )

    def test_c1_c2_comment_requires_forecast_at_or_after_saved_at_minus_60s(self) -> None:
        saved_at = datetime(2027, 2, 1, 10, 0, 0, tzinfo=UTC)
        old_entry = {"start_time": (saved_at - timedelta(days=7)).timestamp()}

        # C1: only last week's forecast -> waits at 30 min, dropped at 61 min; never sent
        for age_min, expect_dropped in ((30, False), (61, True)):
            with self.subTest(case="C1", age_min=age_min):
                with tempfile.TemporaryDirectory() as tmp:
                    pending = PendingComments(Path(tmp))
                    pending.save(PendingComment(101, 201, "reasoning", saved_at))

                    def fake_get_c1(url: str, **kw: Any) -> _Resp:
                        if url.endswith("/users/me/"):
                            return _Resp(200, {"id": 99})
                        if url.endswith("/posts/201/"):
                            return _Resp(
                                200,
                                {"question": {"id": 101, "my_forecasts": {"history": [old_entry]}}},
                            )
                        raise AssertionError(f"should not read comments or post: {url}")

                    now_c1 = saved_at + timedelta(minutes=age_min)
                    res = settle_comments(
                        _client(), pending, now=lambda _n=now_c1: _n, get=fake_get_c1
                    )
                    self.assertEqual(res.sent, ())
                    if expect_dropped:
                        self.assertEqual(res.dropped, (101,))
                        self.assertEqual(pending.read(), ([], []))
                    else:
                        self.assertEqual(res.waiting, (101,))
                        self.assertEqual([c.question_id for c in pending.read()[0]], [101])

        # C2: old forecast + one at 09:59:30 or 10:00:20 -> sent
        for delta_s in (-30, 20):
            with self.subTest(case="C2", delta_s=delta_s):
                with tempfile.TemporaryDirectory() as tmp:
                    pending = PendingComments(Path(tmp))
                    pending.save(PendingComment(101, 201, "reasoning", saved_at))
                    match_entry = {
                        "start_time": (saved_at + timedelta(seconds=delta_s)).timestamp()
                    }

                    def fake_get_c2(
                        url: str, *, _m: dict[str, float] = match_entry, **kw: Any
                    ) -> _Resp:
                        if url.endswith("/users/me/"):
                            return _Resp(200, {"id": 99})
                        if url.endswith("/posts/201/"):
                            return _Resp(
                                200,
                                {
                                    "question": {
                                        "id": 101,
                                        "my_forecasts": {"history": [old_entry, _m]},
                                    }
                                },
                            )
                        return _Resp(200, {"results": []})

                    posted: list[Any] = []
                    with patch(
                        "forecasting_tools.helpers.metaculus_client.requests.post",
                        side_effect=lambda *a, _p=posted, **k: (
                            _p.append(a) or _Resp(200, {"id": 1})
                        ),
                    ):
                        res = settle_comments(
                            _client(),
                            pending,
                            now=lambda: saved_at + timedelta(minutes=5),
                            get=fake_get_c2,
                        )
                    self.assertEqual(res.sent, (101,))
                    self.assertEqual(len(posted), 1)
                    self.assertEqual(pending.read(), ([], []))


if __name__ == "__main__":
    unittest.main()
