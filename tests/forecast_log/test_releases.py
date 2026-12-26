"""Tests for `forecast_log.releases` (reading `release_decision` history and malformed events)."""

from __future__ import annotations

import math
import unittest
from datetime import UTC, datetime

from forecast_log.records import SCHEMA_VERSION, LogEvent
from forecast_log.releases import Postponed, ReleaseHistory, read_release_history


def _ev(
    *,
    question_id: int | None = 100,
    at: str = "2026-12-27T10:00:00+00:00",
    event: str = "release_decision",
    data: dict | None = None,
) -> LogEvent:
    return LogEvent(
        schema_version=SCHEMA_VERSION,
        event=event,
        run_id="run1",
        at=at,
        question_id=question_id,
        data={} if data is None else data,
    )


class TestReadReleaseHistory(unittest.TestCase):
    def test_reads_publishing_postponed_and_withheld_newest_wins(self) -> None:
        events = [
            _ev(
                question_id=10,
                at="2026-12-27T09:00:00Z",
                data={"publish": True, "action": "postpone", "price": 0.4},
            ),
            _ev(
                question_id=10,
                at="2026-12-27T11:00:00+00:00",
                data={"publish": True, "action": "postpone", "price": 0.35},
            ),
            # Older event later in stream does not overwrite newer postponement
            _ev(
                question_id=10,
                at="2026-12-27T08:00:00+00:00",
                data={"publish": True, "action": "postpone", "price": 0.9},
            ),
            # Dry run event is ignored
            _ev(
                question_id=11,
                at="2026-12-27T10:00:00+00:00",
                data={"publish": False, "action": "withhold", "price": 0.4},
            ),
            # Withheld event
            _ev(
                question_id=12,
                at="2026-12-27T12:00:00+00:00",
                data={"publish": True, "action": "withhold", "price": 0.4},
            ),
            # Send event is not stored in postponed/withheld
            _ev(
                question_id=13,
                at="2026-12-27T12:30:00+00:00",
                data={"publish": True, "action": "send", "price": 0.4},
            ),
            # Price 0.0 is valid
            _ev(
                question_id=14,
                at="2026-12-27T13:00:00+00:00",
                data={"publish": True, "action": "postpone", "price": 0.0},
            ),
            # Unrelated event ignored
            _ev(
                question_id=15,
                event="run_started",
                at="2026-12-27T13:00:00+00:00",
                data={"publish": True, "action": "withhold"},
            ),
        ]

        history = read_release_history(events)
        self.assertEqual(
            history.postponed[10],
            Postponed(at=datetime(2026, 12, 27, 11, 0, tzinfo=UTC), price=0.35),
        )
        self.assertEqual(
            history.postponed[14],
            Postponed(at=datetime(2026, 12, 27, 13, 0, tzinfo=UTC), price=0.0),
        )
        self.assertNotIn(11, history.withheld)
        self.assertNotIn(13, history.postponed)
        self.assertNotIn(13, history.withheld)
        self.assertNotIn(15, history.withheld)
        self.assertEqual(history.withheld[12], datetime(2026, 12, 27, 12, 0, tzinfo=UTC))

    def test_withheld_since_is_strictly_after_and_sorted(self) -> None:
        t0 = datetime(2026, 12, 27, 10, 0, tzinfo=UTC)
        t1 = datetime(2026, 12, 27, 10, 0, 1, tzinfo=UTC)
        t2 = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
        history = ReleaseHistory(
            postponed={},
            withheld={30: t2, 10: t0, 20: t1},
        )
        self.assertEqual(history.withheld_since(t0), (20, 30))
        self.assertEqual(history.withheld_since(t1), (30,))
        self.assertEqual(history.withheld_since(t2), ())

    def test_r10_malformed_price_time_and_id(self) -> None:
        events = [
            _ev(
                question_id=1,
                at="2026-12-27T10:00:00+00:00",
                data={"publish": True, "action": "postpone", "price": "x"},
            ),
            _ev(
                question_id=2,
                at="2026-12-27T10:00:00+00:00",
                data={"publish": True, "action": "postpone", "price": True},
            ),
            _ev(
                question_id=3,
                at="2026-12-27T10:00:00+00:00",
                data={"publish": True, "action": "postpone", "price": math.nan},
            ),
            _ev(
                question_id=4,
                at="2026-12-27T10:00:00+00:00",
                data={"publish": True, "action": "postpone", "price": 1.5},
            ),
            _ev(
                question_id=5,
                at="not-a-timestamp",
                data={"publish": True, "action": "withhold", "price": 0.4},
            ),
            _ev(
                question_id=None,
                at="2026-12-27T10:00:00+00:00",
                data={"publish": True, "action": "withhold", "price": 0.4},
            ),
            _ev(
                question_id=True,  # type: ignore[arg-type]
                at="2026-12-27T10:00:00+00:00",
                data={"publish": True, "action": "withhold", "price": 0.4},
            ),
        ]

        history = read_release_history(events)
        self.assertIsNone(history.postponed[1].price)
        self.assertIsNone(history.postponed[2].price)
        self.assertIsNone(history.postponed[3].price)
        self.assertIsNone(history.postponed[4].price)
        self.assertNotIn(5, history.withheld)
        self.assertEqual(history.withheld, {})


if __name__ == "__main__":
    unittest.main()
