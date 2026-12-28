from __future__ import annotations

import unittest
from datetime import UTC, datetime, timedelta

from forecast_log.records import SCHEMA_VERSION, LogEvent
from ops.queue import Attempts, queue_rank, read_attempts, stopped_by_question_cap


def _run_started(at: datetime, qids: list[int], *, publish: bool = True) -> LogEvent:
    return LogEvent(
        schema_version=SCHEMA_VERSION,
        event="run_started",
        run_id="r1",
        at=at.isoformat(),
        question_id=None,
        data={"publish": publish, "question_ids": qids},
    )


class TestQueue(unittest.TestCase):
    def test_read_attempts_ignores_non_publish_and_older_than_24h(self) -> None:
        now = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
        events = [
            _run_started(now - timedelta(hours=25), [10, 20], publish=True),
            _run_started(now - timedelta(hours=1), [10], publish=False),
            _run_started(now - timedelta(hours=3), [10, 20], publish=True),
            _run_started(now - timedelta(hours=1), [10], publish=True),
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="run_finished",
                run_id="r1",
                at=(now - timedelta(minutes=30)).isoformat(),
                question_id=None,
                data={"publish": True, "question_ids": [10]},
            ),
        ]
        attempts = read_attempts(events, now=now)
        self.assertEqual(attempts[10], Attempts(count=2, last=now - timedelta(hours=1)))
        self.assertEqual(attempts[20], Attempts(count=1, last=now - timedelta(hours=3)))

    def test_queue_rank_priority_and_six_attempt_cooldown(self) -> None:
        now = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
        attempts = {
            1: Attempts(count=1, last=now - timedelta(minutes=20)),
            2: Attempts(count=6, last=now - timedelta(hours=1, minutes=59)),
            3: Attempts(count=6, last=now - timedelta(hours=2)),
        }
        self.assertEqual(queue_rank(99, attempts, now=now), 0)
        self.assertEqual(queue_rank(1, attempts, now=now), 1)
        self.assertIsNone(queue_rank(2, attempts, now=now))
        self.assertEqual(queue_rank(3, attempts, now=now), 6)

        # Q1: 6 attempts 10 minutes ago -> None with cool_down=True, 6 with cool_down=False
        recent = {4: Attempts(count=6, last=now - timedelta(minutes=10))}
        self.assertIsNone(queue_rank(4, recent, now=now, cool_down=True))
        self.assertEqual(queue_rank(4, recent, now=now, cool_down=False), 6)

    def test_r3_postponed_and_withheld_history_in_queue_rank(self) -> None:
        from forecast_log.releases import Postponed, ReleaseHistory

        now = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)
        postponed_at = now - timedelta(minutes=25)
        history = ReleaseHistory(
            postponed={10: Postponed(at=postponed_at, price=0.40)},
            withheld={20: now - timedelta(minutes=10)},
        )

        # Withheld returns None
        self.assertIsNone(queue_rank(20, {}, now=now, history=history))

        # Postponed with earlier attempt (run started 30 min ago, postponed 25 min ago) -> rank -1
        attempts_before = {10: Attempts(count=1, last=now - timedelta(minutes=30))}
        self.assertEqual(queue_rank(10, attempts_before, now=now, history=history), -1)
        # Fresh questions get rank 0, so postponed goes ahead of both fresh questions
        self.assertEqual(queue_rank(11, attempts_before, now=now, history=history), 0)
        self.assertEqual(queue_rank(12, attempts_before, now=now, history=history), 0)

        # After a later failed attempt (5 min ago > postponed_at), postponed loses priority -> rank 2
        attempts_after = {10: Attempts(count=2, last=now - timedelta(minutes=5))}
        self.assertEqual(queue_rank(10, attempts_after, now=now, history=history), 2)

    def test_stopped_by_question_cap_needs_two_stops_within_a_day(self) -> None:
        now = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)

        def _stop(hours_ago: float, qid: int | None, cap: str = "question") -> LogEvent:
            return LogEvent(
                schema_version=SCHEMA_VERSION,
                event="spending_stopped",
                run_id="r1",
                at=(now - timedelta(hours=hours_ago)).isoformat(),
                question_id=qid,
                data={"stage": "call", "cap": cap},
            )

        events = [
            _stop(1, 1),
            _stop(3, 2),
            _stop(1, 2),
            _stop(25, 3),
            _stop(1, 3),
            _stop(3, 4, cap="day"),
            _stop(1, 4, cap="day"),
            _stop(3, None),
            _stop(1, None),
        ]
        self.assertEqual(stopped_by_question_cap(events, now=now), frozenset({2}))


if __name__ == "__main__":
    unittest.main()
