"""Fetch Metaculus tournament question states and report forecast coverage.

Called by `evaluation.__main__` (`python -m evaluation coverage`) and
`ops.unattended` to detect unanswered open questions (`waiting`), recently
missed closed questions (`missed`), and unreadable forecast fields without
storing or printing question text, community predictions, or resolutions.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

from evaluation.records import parse_utc_datetime

_POSTS_URL = "https://www.metaculus.com/api/posts/"
_PAGE_LIMIT = 100
_PAGE_TRIES = 3
_REQUEST_TIMEOUT_S = 30.0
_REQUEST_SLEEP_S = 1.0
_WAITING_LIMIT = timedelta(minutes=60)
_CLOSING_SOON_OPEN_MIN = timedelta(minutes=30)
_CLOSING_SOON_LEFT_MAX = timedelta(minutes=75)
_MISSED_WINDOW = timedelta(hours=3)
_MISSED_EARLIER_WINDOW = timedelta(hours=48)


class CoverageError(RuntimeError):
    """Raised when tournament posts cannot be fetched or zero posts are returned."""


class NoPosts(CoverageError):
    """Raised when Metaculus returns zero posts for a tournament."""


@dataclass(frozen=True)
class QuestionState:
    """The few facts the check needs. No text, no community forecast, no resolution."""

    question_id: int
    post_id: int
    open_time: datetime | None
    close_time: datetime | None
    forecasts: int | None
    conditional: bool


@dataclass(frozen=True)
class CoverageReport:
    """Question ids grouped by coverage status."""

    answered: tuple[int, ...]
    fresh: tuple[int, ...]
    waiting: tuple[int, ...]
    missed: tuple[int, ...]
    missed_earlier: tuple[int, ...]
    unreadable: tuple[int, ...]
    known: tuple[int, ...]
    conditional: tuple[int, ...]
    closing_soon: tuple[int, ...] = ()
    withheld: tuple[int, ...] = ()

    @property
    def ok(self) -> bool:
        """Return True when `waiting`, `missed`, and `unreadable` are all empty."""
        return not (self.waiting or self.missed or self.unreadable)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _safe_parse_time(value: Any) -> datetime | None:
    if not isinstance(value, (str, datetime)):
        return None
    try:
        return parse_utc_datetime(value)
    except ValueError:
        return None


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _scrub_token(text: str, token: str) -> str:
    if token and token in text:
        return text.replace(token, "[REDACTED]")
    return text


def _extract_question_state(
    raw_q: Mapping[str, Any],
    *,
    post_id: int,
    conditional: bool,
) -> QuestionState:
    """Extract only id, open/close times, and user forecast count from one question JSON dict.

    When the question id is missing or unreadable, returns an unreadable state
    keyed by `-post_id` so it cannot collide with a real question id.
    """
    qid = raw_q.get("id")
    if not _is_strict_int(qid):
        return QuestionState(
            question_id=-post_id,
            post_id=post_id,
            open_time=None,
            close_time=None,
            forecasts=None,
            conditional=conditional,
        )

    open_time = _safe_parse_time(raw_q.get("open_time"))
    actual_close = _safe_parse_time(raw_q.get("actual_close_time"))
    scheduled_close = _safe_parse_time(raw_q.get("scheduled_close_time"))
    close_candidates = [dt for dt in (actual_close, scheduled_close) if dt is not None]
    close_time = min(close_candidates) if close_candidates else None

    forecasts: int | None = None
    my_forecasts = raw_q.get("my_forecasts")
    if isinstance(my_forecasts, Mapping):
        history = my_forecasts.get("history")
        if isinstance(history, list):
            forecasts = len(history)

    return QuestionState(
        question_id=qid,
        post_id=post_id,
        open_time=open_time,
        close_time=close_time,
        forecasts=forecasts,
        conditional=conditional,
    )


def _extract_post_states(post: Any) -> list[QuestionState]:
    """Extract all `QuestionState` entries from a raw post JSON object, ignoring notebooks."""
    if not isinstance(post, Mapping):
        return []
    post_id = post.get("id")
    if not _is_strict_int(post_id):
        return []

    found: list[QuestionState] = []

    raw_single = post.get("question")
    if isinstance(raw_single, Mapping):
        state = _extract_question_state(raw_single, post_id=post_id, conditional=False)
        if state is not None:
            found.append(state)

    raw_group = post.get("group_of_questions")
    if isinstance(raw_group, Mapping):
        subquestions = raw_group.get("questions")
        if isinstance(subquestions, list):
            for sub in subquestions:
                if isinstance(sub, Mapping):
                    state = _extract_question_state(sub, post_id=post_id, conditional=False)
                    if state is not None:
                        found.append(state)

    raw_cond = post.get("conditional")
    if isinstance(raw_cond, Mapping):
        for child_key in ("question_yes", "question_no"):
            child = raw_cond.get(child_key)
            if isinstance(child, Mapping):
                state = _extract_question_state(child, post_id=post_id, conditional=True)
                if state is not None:
                    found.append(state)

    return found


def fetch_states(
    tournament: str,
    *,
    token: str,
    get: Callable[..., Any] = requests.get,
    sleep: Callable[[float], None] = time.sleep,
) -> list[QuestionState]:
    """Read every post of `tournament` from the Metaculus API and return unique `QuestionState`s.

    Sends `with_cp=true` so `my_forecasts.history` is populated for closed
    questions, discards community predictions immediately, retries each page up
    to 3 times with a 1-second pause between requests, and removes repeated
    question ids. Raises `CoverageError` (never exposing `token`) if any page
    fails after retries or zero posts are returned.
    """
    if not token or not token.strip():
        raise CoverageError("missing Metaculus API token")

    headers = {
        "Authorization": f"Token {token}",
        "Accept-Language": "en",
    }
    states: list[QuestionState] = []
    seen_ids: set[int] = set()
    total_posts = 0
    offset = 0
    first_request = True

    while True:
        params: dict[str, Any] = {
            "tournaments": tournament,
            "statuses": ["open", "closed", "resolved"],
            "order_by": "-published_time",
            "with_cp": "true",
            "limit": _PAGE_LIMIT,
            "offset": offset,
        }

        page_results: list[Any] | None = None
        last_error = "unknown error"
        for _attempt in range(1, _PAGE_TRIES + 1):
            if not first_request:
                sleep(_REQUEST_SLEEP_S)
            first_request = False
            try:
                response = get(
                    _POSTS_URL,
                    headers=headers,
                    params=params,
                    timeout=_REQUEST_TIMEOUT_S,
                )
                status_code = getattr(response, "status_code", None)
                if not isinstance(status_code, int) or status_code < 200 or status_code >= 300:
                    last_error = f"HTTP {status_code}"
                    continue
                payload = response.json()
                if not isinstance(payload, Mapping) or not isinstance(payload.get("results"), list):
                    last_error = "invalid posts payload"
                    continue
                page_results = payload["results"]
                break
            except Exception as exc:  # noqa: BLE001 - retry transient request/JSON errors safely
                last_error = _scrub_token(f"{type(exc).__name__}: {exc}", token)

        if page_results is None:
            raise CoverageError(
                f"Failed to fetch posts for tournament {tournament!r} at offset {offset}: {last_error}"
            )

        total_posts += len(page_results)
        for post in page_results:
            for state in _extract_post_states(post):
                if state.question_id not in seen_ids:
                    seen_ids.add(state.question_id)
                    states.append(state)

        if len(page_results) < _PAGE_LIMIT:
            break
        offset += _PAGE_LIMIT

    if total_posts == 0:
        raise NoPosts(f"No posts returned for tournament {tournament!r}")

    return states


def check_coverage(
    states: Sequence[QuestionState],
    *,
    now: datetime,
    since: datetime,
    known: Collection[int] = (),
    withheld: Collection[int] = (),
) -> CoverageReport:
    """Sort `states` into coverage groups using `now`, `since`, `known`, and `withheld` ids.

    Pure function with no network or clock access. Applies the classification
    rules in strict order: conditional, answered, opens later, known, withheld
    (leaving out withheld questions closed at or before `since`, listing those
    without a readable close time), unreadable, closed, and open.
    """
    now_utc = _to_utc(now)
    since_utc = _to_utc(since)
    known_set = set(known)
    withheld_set = set(withheld)

    answered: list[int] = []
    fresh: list[int] = []
    waiting: list[int] = []
    closing_soon: list[int] = []
    missed: list[int] = []
    missed_earlier: list[int] = []
    unreadable: list[int] = []
    known_list: list[int] = []
    conditional: list[int] = []
    withheld_list: list[int] = []

    for state in states:
        qid = state.question_id
        if state.conditional:
            conditional.append(qid)
            continue
        if state.forecasts is not None and state.forecasts > 0:
            answered.append(qid)
            continue
        open_utc = _to_utc(state.open_time) if state.open_time is not None else None
        if open_utc is not None and open_utc > now_utc:
            continue
        if qid in known_set:
            known_list.append(qid)
            continue
        close_utc = _to_utc(state.close_time) if state.close_time is not None else None
        if qid in withheld_set:
            if close_utc is not None and close_utc <= since_utc:
                continue
            withheld_list.append(qid)
            continue
        if state.forecasts is None or open_utc is None or close_utc is None:
            unreadable.append(qid)
            continue
        if close_utc <= now_utc:
            if close_utc <= since_utc:
                continue
            age = now_utc - close_utc
            if age < _MISSED_WINDOW:
                missed.append(qid)
            elif age < _MISSED_EARLIER_WINDOW:
                missed_earlier.append(qid)
            continue

        open_since = max(open_utc, since_utc)
        open_age = now_utc - open_since
        if open_age > _WAITING_LIMIT:
            waiting.append(qid)
        else:
            fresh.append(qid)
        if open_age > _CLOSING_SOON_OPEN_MIN and (close_utc - now_utc) < _CLOSING_SOON_LEFT_MAX:
            closing_soon.append(qid)

    return CoverageReport(
        answered=tuple(answered),
        fresh=tuple(fresh),
        waiting=tuple(waiting),
        missed=tuple(missed),
        missed_earlier=tuple(missed_earlier),
        unreadable=tuple(unreadable),
        known=tuple(known_list),
        conditional=tuple(conditional),
        closing_soon=tuple(closing_soon),
        withheld=tuple(withheld_list),
    )


def format_coverage(report: CoverageReport) -> str:
    """Format `report` as one count summary line plus one id line per non-empty group except `answered`."""
    lines = [
        f"answered={len(report.answered)} fresh={len(report.fresh)} "
        f"waiting={len(report.waiting)} closing_soon={len(report.closing_soon)} "
        f"missed={len(report.missed)} missed_earlier={len(report.missed_earlier)} "
        f"unreadable={len(report.unreadable)} known={len(report.known)} "
        f"withheld={len(report.withheld)} conditional={len(report.conditional)}"
    ]
    for name, ids in (
        ("fresh", report.fresh),
        ("waiting", report.waiting),
        ("closing_soon", report.closing_soon),
        ("missed", report.missed),
        ("missed_earlier", report.missed_earlier),
        ("unreadable", report.unreadable),
        ("known", report.known),
        ("withheld", report.withheld),
        ("conditional", report.conditional),
    ):
        if ids:
            lines.append(f"{name}: " + ", ".join(str(qid) for qid in ids))
    return "\n".join(lines)


def read_known_questions(path: Path) -> set[int]:
    """Read owner-accepted question ids from `path` (one int per line, `#` starts a comment).

    Raises `OSError` if the file cannot be read or `ValueError` if any
    non-empty line does not parse as an integer id.
    """
    result: set[int] = set()
    text = path.read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        body = raw_line.split("#", 1)[0].strip()
        if not body:
            continue
        try:
            qid = int(body)
        except ValueError as exc:
            raise ValueError(
                f"{path}:{line_no}: expected integer question id, got {body!r}"
            ) from exc
        result.add(qid)
    return result
