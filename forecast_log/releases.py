"""Read publishing `release_decision` events into a `ReleaseHistory`.

Called by `run_bot.py`, `evaluation.__main__`, and `ops.unattended` to recover
earlier postponements and withholdings from `events.jsonl` across cycles.
Pure over an iterable of `LogEvent` entries; skips malformed records and never
raises.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from forecast_log.records import LogEvent


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _parse_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return _to_utc(dt)


def _valid_price(raw: Any) -> float | None:
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        return None
    val = float(raw)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        return None
    return val


@dataclass(frozen=True)
class Postponed:
    """The newest postponement of a question."""

    at: datetime
    price: float | None


@dataclass(frozen=True)
class ReleaseHistory:
    """Decisions of publishing runs, by question id."""

    postponed: dict[int, Postponed]
    withheld: dict[int, datetime]

    def withheld_since(self, moment: datetime) -> tuple[int, ...]:
        """Return ids withheld strictly later than `moment`, sorted.

        An entry recorded at exactly `moment` is excluded.
        """
        cutoff = _to_utc(moment)
        return tuple(sorted(qid for qid, dt in self.withheld.items() if _to_utc(dt) > cutoff))


def read_release_history(events: Iterable[LogEvent]) -> ReleaseHistory:
    """Read `release_decision` events with `publish` true into a `ReleaseHistory`.

    Skips dry-run events, non-integer question ids, and unreadable timestamps.
    Keeps `price` only when it is a finite number in `[0, 1]` and not a
    boolean. When multiple events exist for one question, the newest timestamp
    wins (ties broken by stream order). Never raises.
    """
    postponed: dict[int, Postponed] = {}
    withheld: dict[int, datetime] = {}

    try:
        iterator = iter(events)
    except TypeError:
        return ReleaseHistory(postponed=postponed, withheld=withheld)

    for ev in iterator:
        try:
            if getattr(ev, "event", None) != "release_decision":
                continue
            data = getattr(ev, "data", None)
            if not isinstance(data, Mapping) or data.get("publish") is not True:
                continue
            qid = getattr(ev, "question_id", None)
            if not isinstance(qid, int) or isinstance(qid, bool):
                continue
            ev_dt = _parse_utc(getattr(ev, "at", None))
            if ev_dt is None:
                continue

            action = data.get("action")
            if action == "postpone":
                prev = postponed.get(qid)
                if prev is None or ev_dt >= prev.at:
                    postponed[qid] = Postponed(at=ev_dt, price=_valid_price(data.get("price")))
            elif action == "withhold":
                prev_dt = withheld.get(qid)
                if prev_dt is None or ev_dt >= prev_dt:
                    withheld[qid] = ev_dt
        except Exception:  # noqa: BLE001 - malformed events are skipped so history reading never raises
            continue

    return ReleaseHistory(postponed=postponed, withheld=withheld)
