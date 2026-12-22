from __future__ import annotations

import json
import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from forecast_log.records import SCHEMA_VERSION, ForecastRecord, LogEvent
from forecast_log.store import (
    ForecastLogStore,
    append_jsonl,
    read_jsonl,
    redact,
    redact_json,
)


def _worker_append(path_str: str, worker_id: int, count: int) -> None:
    path = Path(path_str)
    for i in range(count):
        append_jsonl(
            path,
            {
                "schema_version": SCHEMA_VERSION,
                "event": "test",
                "run_id": f"w{worker_id}",
                "at": "2026-12-22T00:00:00+00:00",
                "question_id": None,
                "data": {"worker": worker_id, "seq": i},
            },
        )


def _sample_record(question_id: int = 100) -> ForecastRecord:
    return ForecastRecord(
        schema_version=SCHEMA_VERSION,
        record_id=f"rec-{question_id}",
        run_id="run-1",
        variant="variant-a",
        account="main",
        config_hash="0123456789ab",
        source_hash="fedcba987654",
        question_id=question_id,
        post_id=200,
        question_type="binary",
        question={"title": "Q?"},
        already_forecasted=False,
        started_at="2026-12-22T00:00:00+00:00",
        predicted_at="2026-12-22T00:00:05+00:00",
        finished_at="2026-12-22T00:00:06+00:00",
        status="ok",
        error=None,
        research=[],
        members=[],
        members_configured=1,
        members_used=1,
        aggregation="median(1)",
        payload={"probability_yes": 0.1234567890},
        payload_problems=[],
        publish=False,
        submit_status="dry_run",
        submitted_at=None,
        submit_error=None,
        comment_status="not_attempted",
        cost_usd=None,
        llm_calls=None,
    )


class TestRedaction(unittest.TestCase):
    def test_redacts_key_and_url_encoded(self) -> None:
        env = {"GEMINI_API_KEY": "abcd1234efgh"}
        self.assertEqual(
            redact("https://example.com?key=abcd1234efgh", env),
            "https://example.com?key=[REDACTED:GEMINI_API_KEY]",
        )
        env2 = {"MY_TOKEN": "abc+def/1234="}
        self.assertEqual(
            redact("token=abc%2Bdef%2F1234%3D", env2),
            "token=[REDACTED:MY_TOKEN]",
        )

    def test_digits_only_secret_does_not_corrupt_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            with patch.dict(os.environ, {"X_KEY": "1234567890"}, clear=True):
                append_jsonl(
                    path,
                    {"payload": {"probability_yes": 0.1234567890}, "note": "k=1234567890"},
                )
            line = path.read_text(encoding="utf-8").strip()
            parsed = json.loads(line)
            self.assertEqual(parsed["payload"]["probability_yes"], 0.1234567890)
            self.assertEqual(parsed["note"], "k=[REDACTED:X_KEY]")

    def test_secret_with_quote_redacted_before_serializing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            with patch.dict(os.environ, {"X_KEY": 'ab"cd"efgh'}, clear=True):
                append_jsonl(path, {"error": 'bad key ab"cd"efgh here'})
            line = path.read_text(encoding="utf-8").strip()
            parsed = json.loads(line)
            self.assertEqual(parsed["error"], "bad key [REDACTED:X_KEY] here")

    def test_short_secret_unchanged(self) -> None:
        self.assertEqual(redact("abcdef", {"X_KEY": "abc"}), "abcdef")

    def test_longest_secret_first_and_dict_keys(self) -> None:
        env = {"SHORT_KEY": "12345678", "LONG_KEY": "123456789012"}
        self.assertEqual(redact("123456789012", env), "[REDACTED:LONG_KEY]")
        out = redact_json({"123456789012": ["12345678", 12345678]}, env)
        self.assertEqual(out, {"[REDACTED:LONG_KEY]": ["[REDACTED:SHORT_KEY]", 12345678]})


class TestJsonlAndStore(unittest.TestCase):
    def test_broken_last_line_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ForecastLogStore(Path(tmp))
            store.forecasts_path.write_text('{"sch', encoding="utf-8")
            store.append_forecast(_sample_record(42))
            res = store.read_forecasts()
            self.assertEqual(len(res.records), 1)
            self.assertEqual(res.records[0].question_id, 42)
            self.assertEqual(res.corrupt_lines, [1])
            self.assertEqual(res.unsupported_lines, [])

    def test_same_text_saved_once_and_redacted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ForecastLogStore(Path(tmp))
            with patch.dict(os.environ, {"API_KEY": "secretvalue123"}, clear=True):
                h1 = store.save_text("hello secretvalue123")
                h2 = store.save_text("hello secretvalue123")
            self.assertEqual(h1, h2)
            files = list(store.texts_dir.iterdir())
            self.assertEqual(len(files), 1)
            self.assertEqual(store.load_text(h1), "hello [REDACTED:API_KEY]")
            with self.assertRaises(FileNotFoundError):
                store.load_text("0" * 64)

    def test_newer_schema_and_missing_field(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ForecastLogStore(Path(tmp))
            rec = _sample_record(10).to_json_dict()
            rec_v2 = dict(rec, schema_version=2)
            rec_missing = dict(rec)
            del rec_missing["question_id"]
            store.forecasts_path.write_text(
                "\n".join(
                    [
                        json.dumps(rec),
                        json.dumps(rec_v2),
                        json.dumps(rec_missing),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            res = store.read_forecasts()
            self.assertEqual(len(res.records), 1)
            self.assertEqual(res.unsupported_lines, [2])
            self.assertEqual(res.corrupt_lines, [3])

    def test_missing_file_returns_empty_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ForecastLogStore(Path(tmp))
            res = store.read_forecasts()
            self.assertEqual(res.records, [])
            self.assertEqual(res.corrupt_lines, [])
            self.assertEqual(res.unsupported_lines, [])

    def test_short_write_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            with patch("forecast_log.store.os.write", return_value=2):
                with self.assertRaises(OSError):
                    append_jsonl(path, {"a": 1})

    def test_two_processes_concurrent_append(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            ctx = multiprocessing.get_context("spawn")
            p1 = ctx.Process(target=_worker_append, args=(str(path), 1, 200))
            p2 = ctx.Process(target=_worker_append, args=(str(path), 2, 200))
            p1.start()
            p2.start()
            p1.join(timeout=30)
            p2.join(timeout=30)
            self.assertEqual(p1.exitcode, 0)
            self.assertEqual(p2.exitcode, 0)

            res = read_jsonl(path, LogEvent.from_json_dict)
            self.assertEqual(len(res.records), 400)
            self.assertEqual(res.corrupt_lines, [])
            self.assertEqual(res.unsupported_lines, [])


if __name__ == "__main__":
    unittest.main()
