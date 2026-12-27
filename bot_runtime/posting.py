"""Save rationale comments before forecast submission and settle any unsent ones later.

Called by `bot_runtime.bot` (saving before posting and removing after Metaculus
accepts the comment) and `run_bot.py` (`settle_comments` after forecasting when
publishing). Keeps one redacted JSON file per question under
`<log-dir>/pending_comments/` and moves permanently refused or unreadable files
to `<log-dir>/comments_refused/` so a failed comment or lost network reply is
recovered without double-posting.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from forecast_log.store import redact

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 1
_READ_TIMEOUT_S = 10.0
_SETTLE_BUDGET_S = 60.0
_GIVE_UP_AGE = timedelta(hours=24)
_DROP_NO_FORECAST_AGE = timedelta(minutes=60)
_COMMENT_CLOCK_SKEW = timedelta(seconds=60)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return _to_utc(dt)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _has_matching_forecast(history: Sequence[Any], saved_at: datetime) -> bool:
    """Return True if any entry in `history` has numeric `start_time >= saved_at - 60s`."""
    cutoff_ts = (_to_utc(saved_at) - _COMMENT_CLOCK_SKEW).timestamp()
    for entry in history:
        if not isinstance(entry, Mapping):
            continue
        raw_start = entry.get("start_time")
        if (
            isinstance(raw_start, (int, float))
            and not isinstance(raw_start, bool)
            and math.isfinite(raw_start)
            and float(raw_start) >= cutoff_ts
        ):
            return True
    return False


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_path, path)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class PendingComment:
    """One rationale comment saved before its forecast is posted to Metaculus."""

    question_id: int
    post_id: int
    text: str
    saved_at: datetime


class PendingComments:
    """Comments saved before their forecast is sent, one file per question."""

    def __init__(self, folder: Path) -> None:
        self.root = Path(folder)
        self.pending_dir = self.root / "pending_comments"
        self.refused_dir = self.root / "comments_refused"

    def save(self, comment: PendingComment) -> None:
        """Atomically save a redacted `PendingComment` file under `pending_comments/`."""
        payload = {
            "schema_version": _SCHEMA_VERSION,
            "question_id": comment.question_id,
            "post_id": comment.post_id,
            "text": redact(comment.text),
            "saved_at": _to_utc(comment.saved_at).isoformat(),
        }
        _atomic_write_json(self.pending_dir / f"{comment.question_id}.json", payload)

    def remove(self, question_id: int) -> None:
        """Delete the pending comment file for `question_id` if it exists."""
        with suppress(OSError):
            (self.pending_dir / f"{question_id}.json").unlink(missing_ok=True)

    def read(self) -> tuple[list[PendingComment], list[str]]:
        """Read all pending comment files, oldest first, plus names of unreadable files."""
        if not self.pending_dir.exists() or not self.pending_dir.is_dir():
            return [], []

        comments: list[PendingComment] = []
        unreadable: list[str] = []
        for entry in sorted(self.pending_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_file() or entry.name.startswith("."):
                continue
            try:
                raw = json.loads(entry.read_text(encoding="utf-8"))
                if not isinstance(raw, Mapping):
                    raise ValueError("not a JSON object")
                if raw.get("schema_version") != _SCHEMA_VERSION:
                    raise ValueError("unsupported schema_version")
                qid = raw.get("question_id")
                pid = raw.get("post_id")
                text = raw.get("text")
                saved_at = _parse_iso_utc(raw.get("saved_at"))
                if (
                    not _is_strict_int(qid)
                    or not _is_strict_int(pid)
                    or not isinstance(text, str)
                    or saved_at is None
                ):
                    raise ValueError("invalid pending comment fields")
                comments.append(
                    PendingComment(
                        question_id=qid,
                        post_id=pid,
                        text=text,
                        saved_at=saved_at,
                    )
                )
            except (OSError, ValueError):
                unreadable.append(entry.name)

        comments.sort(key=lambda c: (_to_utc(c.saved_at), c.question_id))
        return comments, unreadable

    def refuse(self, comment: PendingComment, reason: str, *, now: datetime) -> None:
        """Move `comment` into `comments_refused/` with `refused_at` and `reason`."""
        payload = {
            "schema_version": _SCHEMA_VERSION,
            "question_id": comment.question_id,
            "post_id": comment.post_id,
            "text": redact(comment.text),
            "saved_at": _to_utc(comment.saved_at).isoformat(),
            "refused_at": _to_utc(now).isoformat(),
            "reason": redact(reason),
        }
        _atomic_write_json(self.refused_dir / f"{comment.question_id}.json", payload)
        self.remove(comment.question_id)

    def refuse_unreadable(self, name: str, *, now: datetime) -> None:
        """Move raw unreadable file `name` into `comments_refused/` and write `<name>.reason.json`."""
        self.refused_dir.mkdir(parents=True, exist_ok=True)
        src = self.pending_dir / name
        dst = self.refused_dir / name
        if src.exists():
            os.replace(src, dst)
        reason_payload = {
            "schema_version": _SCHEMA_VERSION,
            "file": name,
            "refused_at": _to_utc(now).isoformat(),
            "reason": "unreadable pending comment file",
        }
        _atomic_write_json(self.refused_dir / f"{name}.reason.json", reason_payload)

    def refused_since(self, since: datetime) -> list[str]:
        """Return filenames in `comments_refused/` whose `refused_at` is at or after `since`."""
        if not self.refused_dir.exists() or not self.refused_dir.is_dir():
            return []
        since_utc = _to_utc(since)
        found: list[str] = []
        for entry in sorted(self.refused_dir.iterdir(), key=lambda p: p.name):
            if (
                not entry.is_file()
                or not entry.name.endswith(".json")
                or entry.name.startswith(".")
            ):
                continue
            try:
                raw = json.loads(entry.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(raw, Mapping):
                continue
            refused_dt = _parse_iso_utc(raw.get("refused_at"))
            if refused_dt is not None and refused_dt >= since_utc:
                found.append(entry.name)
        return found


@dataclass(frozen=True)
class SettleResult:
    """Question ids grouped by how each pending comment was resolved in one settle pass."""

    sent: tuple[int, ...]
    already_there: tuple[int, ...]
    dropped: tuple[int, ...]
    refused: tuple[int, ...]
    waiting: tuple[int, ...]


def _find_question_in_post(post: Mapping[str, Any], question_id: int) -> Mapping[str, Any] | None:
    single = post.get("question")
    if isinstance(single, Mapping) and single.get("id") == question_id:
        return single

    group = post.get("group_of_questions")
    if isinstance(group, Mapping):
        subs = group.get("questions")
        if isinstance(subs, list):
            for sub in subs:
                if isinstance(sub, Mapping) and sub.get("id") == question_id:
                    return sub

    cond = post.get("conditional")
    if isinstance(cond, Mapping):
        for key in ("question_yes", "question_no"):
            sub = cond.get(key)
            if isinstance(sub, Mapping) and sub.get("id") == question_id:
                return sub

    return None


def _http_get_json(
    get: Callable[..., Any],
    url: str,
    *,
    headers: Mapping[str, str],
    params: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    kwargs: dict[str, Any] = {"headers": dict(headers), "timeout": _READ_TIMEOUT_S}
    if params is not None:
        kwargs["params"] = dict(params)
    resp = get(url, **kwargs)
    status = getattr(resp, "status_code", None)
    if not isinstance(status, int) or status < 200 or status >= 300:
        raise RuntimeError(f"HTTP {status}")
    body = resp.json()
    if not isinstance(body, Mapping):
        raise ValueError("invalid JSON object")
    return body


def settle_comments(
    client: MetaculusClient,
    pending: PendingComments,
    *,
    now: Callable[[], datetime],
    get: Callable[..., Any] = requests.get,
    clock: Callable[[], float] = time.monotonic,
) -> SettleResult:
    """Send what is left, oldest first. Logs the question id and error type of each file it could not settle. Never raises."""
    start_mono = clock()
    sent: list[int] = []
    already_there: list[int] = []
    dropped: list[int] = []
    refused: list[int] = []
    waiting: list[int] = []

    try:
        comments, unreadable_names = pending.read()
    except Exception as exc:  # noqa: BLE001 - settling must never raise
        logger.warning("Could not read pending comments (%s)", type(exc).__name__)
        return SettleResult((), (), (), (), ())

    for bad_name in unreadable_names:
        try:
            pending.refuse_unreadable(bad_name, now=_to_utc(now()))
        except Exception as exc:  # noqa: BLE001 - continue settling remaining files
            logger.warning(
                "Could not move unreadable pending comment %s (%s)", bad_name, type(exc).__name__
            )

    if not comments:
        return SettleResult((), (), (), (), ())

    base_url = getattr(client, "base_url", "https://www.metaculus.com/api").rstrip("/")
    token = getattr(client, "token", None) or os.environ.get("METACULUS_TOKEN", "")
    headers = {"Authorization": f"Token {token}", "Accept-Language": "en"}

    my_user_id: int | None = None
    user_id_failed = False

    for idx, comment in enumerate(comments):
        if idx > 0 and (clock() - start_mono) >= _SETTLE_BUDGET_S:
            waiting.extend(c.question_id for c in comments[idx:])
            break

        now_utc = _to_utc(now())
        age = now_utc - _to_utc(comment.saved_at)

        # 1. Give up after 24 hours without making any network request.
        if age > _GIVE_UP_AGE:
            try:
                pending.refuse(comment, "gave up after 24 hours", now=now_utc)
                refused.append(comment.question_id)
            except Exception as exc:  # noqa: BLE001 - never raise
                logger.warning(
                    "Could not refuse expired pending comment for question %s (%s)",
                    comment.question_id,
                    type(exc).__name__,
                )
                waiting.append(comment.question_id)
            continue

        # Fetch our own user id once lazily on the first active file.
        if my_user_id is None and not user_id_failed:
            try:
                me = _http_get_json(get, f"{base_url}/users/me/", headers=headers)
                uid = me.get("id")
                if not _is_strict_int(uid):
                    raise ValueError("missing integer id in /users/me/")
                my_user_id = uid
            except Exception as exc:  # noqa: BLE001 - never raise
                logger.warning(
                    "Could not read /users/me/ while settling question %s (%s)",
                    comment.question_id,
                    type(exc).__name__,
                )
                user_id_failed = True

        if my_user_id is None:
            waiting.append(comment.question_id)
            continue

        # 2. Read the post and confirm our forecast exists for this question.
        try:
            post_data = _http_get_json(get, f"{base_url}/posts/{comment.post_id}/", headers=headers)
            q_data = _find_question_in_post(post_data, comment.question_id)
            if q_data is None:
                raise ValueError("question not found in post")
            my_fc = q_data.get("my_forecasts")
            history = my_fc.get("history") if isinstance(my_fc, Mapping) else None
            if not isinstance(history, list):
                raise ValueError("unreadable my_forecasts.history")
        except Exception as exc:  # noqa: BLE001 - leave file on read failure
            logger.warning(
                "Could not verify forecast for question %s (%s)",
                comment.question_id,
                type(exc).__name__,
            )
            waiting.append(comment.question_id)
            continue

        if not _has_matching_forecast(history, comment.saved_at):
            if age > _DROP_NO_FORECAST_AGE:
                pending.remove(comment.question_id)
                dropped.append(comment.question_id)
            else:
                waiting.append(comment.question_id)
            continue

        # 3. Read our private comments on the post to avoid double-posting.
        try:
            comments_data = _http_get_json(
                get,
                f"{base_url}/comments/",
                headers=headers,
                params={
                    "post": comment.post_id,
                    "author": my_user_id,
                    "is_private": "true",
                    "limit": 20,
                },
            )
            results = comments_data.get("results")
            if not isinstance(results, list):
                raise ValueError("invalid comments payload")
        except Exception as exc:  # noqa: BLE001 - leave file on read failure
            logger.warning(
                "Could not read comments for question %s (%s)",
                comment.question_id,
                type(exc).__name__,
            )
            waiting.append(comment.question_id)
            continue

        cutoff = _to_utc(comment.saved_at) - _COMMENT_CLOCK_SKEW
        found_existing = False
        for item in results:
            if not isinstance(item, Mapping):
                continue
            created = _parse_iso_utc(item.get("created_at"))
            if created is not None and created >= cutoff:
                found_existing = True
                break

        if found_existing:
            pending.remove(comment.question_id)
            already_there.append(comment.question_id)
            continue

        # 4. Send once via MetaculusClient's unwrapped post_question_comment.
        try:
            MetaculusClient.post_question_comment.__wrapped__(client, comment.post_id, comment.text)
        except Exception as exc:  # noqa: BLE001 - classify HTTP 4xx vs retryable errors
            resp = getattr(exc, "response", None)
            status_code = getattr(resp, "status_code", None)
            if isinstance(status_code, int) and 400 <= status_code < 500 and status_code != 429:
                logger.warning(
                    "Comment refused for question %s (%s HTTP %s)",
                    comment.question_id,
                    type(exc).__name__,
                    status_code,
                )
                try:
                    pending.refuse(comment, f"HTTP {status_code}", now=_to_utc(now()))
                    refused.append(comment.question_id)
                except Exception as ref_exc:  # noqa: BLE001 - never raise
                    logger.warning(
                        "Could not move refused comment for question %s (%s)",
                        comment.question_id,
                        type(ref_exc).__name__,
                    )
                    waiting.append(comment.question_id)
            else:
                logger.warning(
                    "Could not send comment for question %s (%s)",
                    comment.question_id,
                    type(exc).__name__,
                )
                waiting.append(comment.question_id)
            continue

        pending.remove(comment.question_id)
        sent.append(comment.question_id)

    return SettleResult(
        sent=tuple(sent),
        already_there=tuple(already_there),
        dropped=tuple(dropped),
        refused=tuple(refused),
        waiting=tuple(waiting),
    )
