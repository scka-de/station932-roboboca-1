"""Fetch due question resolutions from Metaculus and resolve latest records.

Called by `evaluation.__main__` (`fetch` and `score`) and `evaluation.report`.
Selects closed logged posts that are due for a check or recheck, queries
Metaculus up to `max_posts`, appends `ResolutionRecord` rows, and picks the
best available resolution for scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from forecasting_tools.data_models.questions import (
    ConditionalQuestion,
    MetaculusQuestion,
)
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from evaluation.records import (
    SCHEMA_VERSION,
    ResolutionRecord,
    format_utc_iso,
    parse_utc_datetime,
)
from forecast_log.records import ForecastRecord
from forecast_log.store import append_jsonl, read_jsonl

_UNSETTLED_RECHECK = timedelta(hours=20)
_SETTLED_RECHECK = timedelta(days=7)
_SETTLED_WINDOW = timedelta(days=30)


@dataclass(frozen=True)
class FetchSummary:
    """Counts and per-post error messages returned by `fetch_resolutions`."""

    checked: int
    resolved: int
    hidden: int
    unresolved: int
    left_out_by_cap: int
    errors: dict[int, str]
    skipped_conditional: int = 0


def load_latest(
    rows: list[ResolutionRecord],
) -> dict[tuple[int, str], ResolutionRecord]:
    """Collapse an append-only list of resolution rows to the last row per `(question_id, account)`."""
    latest: dict[tuple[int, str], ResolutionRecord] = {}
    for row in rows:
        latest[(row.question_id, row.account)] = row
    return latest


def resolution_for(
    latest: dict[tuple[int, str], ResolutionRecord],
    question_id: int,
) -> ResolutionRecord | None:
    """Pick the best `ResolutionRecord` for `question_id` across accounts, or None.

    Prefers an account with a visible resolution value, then terminal statuses
    (`annulled` or `hidden`), then the most recently pulled record.
    """
    matches = [row for (qid, _), row in latest.items() if qid == question_id]
    if not matches:
        return None

    with_res = [row for row in matches if row.resolution is not None]
    if with_res:
        return max(with_res, key=lambda r: r.pulled_at)

    terminal = [row for row in matches if row.status in {"annulled", "hidden"}]
    if terminal:
        return max(terminal, key=lambda r: r.pulled_at)

    return max(matches, key=lambda r: r.pulled_at)


def _is_settled(prev: ResolutionRecord | None, *, has_submitted: bool) -> bool:
    if prev is None:
        return False
    if prev.status == "annulled":
        return True
    if prev.status == "resolved" and prev.resolution is not None:
        if has_submitted:
            return bool(prev.score_data)
        return True
    return False


def _is_due(
    prev: ResolutionRecord | None,
    *,
    has_submitted: bool,
    now: datetime,
) -> bool:
    """Return True when a closed question should be fetched or rechecked at `now`.

    Unsettled questions are rechecked every 20 hours; settled questions are
    rechecked weekly for 30 days after resolution (to catch late score updates
    or resolution edits) and then stop.
    """
    if prev is None:
        return True
    pulled_dt = parse_utc_datetime(prev.pulled_at)
    if pulled_dt is None:
        return True
    age = now - pulled_dt
    if not _is_settled(prev, has_submitted=has_submitted):
        return age > _UNSETTLED_RECHECK
    resolved_dt = parse_utc_datetime(prev.resolved_at)
    if resolved_dt is None:
        return False
    return (now - resolved_dt) <= _SETTLED_WINDOW and age > _SETTLED_RECHECK


def _optional_range_bound(value: Any) -> float | None:
    """Parse an optional numeric or date resolution range bound to a float, or None.

    Raises `ValueError` on unparseable strings or unsupported types.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        dt = parse_utc_datetime(value)
        assert dt is not None
        return dt.timestamp()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError as err:
            dt = parse_utc_datetime(text)
            if dt is not None:
                return dt.timestamp()
            raise ValueError(f"Unparseable range bound: {value!r}") from err
    raise ValueError(f"Unsupported range bound type: {type(value).__name__}")


def _question_to_resolution_record(
    question: MetaculusQuestion,
    *,
    post_id: int,
    account: str,
    pulled_at: str,
) -> ResolutionRecord:
    """Extract resolution status, timestamps, range bounds, and `score_data` from a fetched question."""
    api_json = question.api_json if isinstance(question.api_json, dict) else {}
    q_json = api_json.get("question")
    if not isinstance(q_json, dict):
        q_json = {}

    raw_resolution = question.resolution_string
    api_status = q_json.get("status")
    if not isinstance(api_status, str) or not api_status:
        api_status = question.state.value if question.state is not None else "open"

    if raw_resolution in {"annulled", "ambiguous"}:
        status = "annulled"
    elif api_status == "resolved" and raw_resolution is None:
        status = "hidden"
    else:
        status = api_status

    range_lower = _optional_range_bound(q_json.get("resolution_lower_bound"))
    range_upper = _optional_range_bound(q_json.get("resolution_upper_bound"))

    actual_close_time = format_utc_iso(q_json.get("actual_close_time"))
    spot_scoring_time = format_utc_iso(q_json.get("spot_scoring_time"))
    cp_reveal_time = format_utc_iso(q_json.get("cp_reveal_time"))

    resolved_at = format_utc_iso(question.actual_resolution_time)
    if resolved_at is None:
        resolved_at = format_utc_iso(q_json.get("actual_resolve_time"))

    my_forecasts = q_json.get("my_forecasts")
    raw_score_data = my_forecasts.get("score_data") if isinstance(my_forecasts, dict) else None
    score_data = dict(raw_score_data) if isinstance(raw_score_data, dict) else {}

    assert question.id_of_question is not None
    return ResolutionRecord(
        schema_version=SCHEMA_VERSION,
        question_id=int(question.id_of_question),
        post_id=int(question.id_of_post if question.id_of_post is not None else post_id),
        account=account,
        status=status,
        resolution=raw_resolution,
        range_lower=range_lower,
        range_upper=range_upper,
        actual_close_time=actual_close_time,
        spot_scoring_time=spot_scoring_time,
        cp_reveal_time=cp_reveal_time,
        resolved_at=resolved_at,
        score_data=score_data,
        pulled_at=pulled_at,
    )


def fetch_resolutions(
    client: MetaculusClient,
    forecasts: list[ForecastRecord],
    path: Path,
    *,
    account: str,
    now: datetime,
    max_posts: int = 50,
) -> FetchSummary:
    """Fetch due posts for closed logged questions of `account` and append rows to `path`.

    Prioritizes never-checked posts first and then oldest-pulled posts, up to
    `max_posts`. Isolates per-post fetch or parse errors into
    `FetchSummary.errors` so one failing post does not abort the batch. Raises
    `ValueError` if `max_posts < 0` or `OSError` on disk I/O errors.
    """
    if max_posts < 0:
        raise ValueError(f"max_posts must be >= 0, got {max_posts}")
    now_utc = now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)
    pulled_at_iso = now_utc.isoformat()

    existing = read_jsonl(path, ResolutionRecord.from_json_dict)
    latest = load_latest(existing.records)

    logged_qids_by_post: dict[int, set[int]] = {}
    closed_qids_by_post: dict[int, set[int]] = {}
    submitted_qids: set[int] = set()
    skipped_conditional_qids: set[int] = set()

    for rec in forecasts:
        if rec.account != account:
            continue
        if rec.question_type == "conditional":
            skipped_conditional_qids.add(rec.question_id)
            continue
        if rec.post_id is None:
            continue
        logged_qids_by_post.setdefault(rec.post_id, set()).add(rec.question_id)
        if rec.submit_status == "submitted":
            submitted_qids.add(rec.question_id)
        close_dt = parse_utc_datetime(rec.question.get("close_time"))
        if close_dt is not None and close_dt <= now_utc:
            closed_qids_by_post.setdefault(rec.post_id, set()).add(rec.question_id)

    due_posts: list[tuple[int, datetime, int]] = []
    min_dt = datetime.min.replace(tzinfo=UTC)

    for post_id, closed_qids in closed_qids_by_post.items():
        due_qids: list[int] = []
        for qid in closed_qids:
            prev = latest.get((qid, account))
            if _is_due(prev, has_submitted=(qid in submitted_qids), now=now_utc):
                due_qids.append(qid)
        if not due_qids:
            continue

        never_checked = any(latest.get((qid, account)) is None for qid in due_qids)
        if never_checked:
            sort_key = (0, min_dt, post_id)
        else:
            oldest_pull = min(
                parse_utc_datetime(latest[(qid, account)].pulled_at) or min_dt for qid in due_qids
            )
            sort_key = (1, oldest_pull, post_id)
        due_posts.append(sort_key)

    due_posts.sort()
    to_fetch = due_posts[:max_posts]
    left_out_by_cap = max(0, len(due_posts) - len(to_fetch))

    checked = 0
    resolved = 0
    hidden = 0
    unresolved = 0
    errors: dict[int, str] = {}

    for _, _, post_id in to_fetch:
        try:
            fetched = client.get_question_by_post_id(
                post_id, group_question_mode="unpack_subquestions"
            )
            questions = fetched if isinstance(fetched, list) else [fetched]
            allowed_qids = logged_qids_by_post.get(post_id, set())
            rows_to_write: list[ResolutionRecord] = []
            seen_qids: set[int] = set()
            for q in questions:
                if isinstance(q, ConditionalQuestion):
                    continue
                if q.id_of_question is None or q.id_of_question not in allowed_qids:
                    continue
                row = _question_to_resolution_record(
                    q,
                    post_id=post_id,
                    account=account,
                    pulled_at=pulled_at_iso,
                )
                rows_to_write.append(row)
                seen_qids.add(row.question_id)
        except Exception as exc:  # noqa: BLE001 - isolate per-post fetch or parse errors
            errors[post_id] = f"{type(exc).__name__}: {exc}"
            continue

        for row in rows_to_write:
            append_jsonl(path, row.to_json_dict())
            checked += 1
            if row.status in {"resolved", "annulled"}:
                resolved += 1
            elif row.status == "hidden":
                hidden += 1
            else:
                unresolved += 1

        expected_closed = closed_qids_by_post.get(post_id, set())
        missing_qids = sorted(expected_closed - seen_qids)
        if missing_qids:
            errors[post_id] = (
                f"Missing logged closed question(s) in reply for post {post_id}: {missing_qids}"
            )

    return FetchSummary(
        checked=checked,
        resolved=resolved,
        hidden=hidden,
        unresolved=unresolved,
        left_out_by_cap=left_out_by_cap,
        errors=errors,
        skipped_conditional=len(skipped_conditional_qids),
    )
