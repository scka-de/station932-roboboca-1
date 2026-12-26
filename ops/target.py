"""Load and validate `bot_target.toml` and check tournament status via the Metaculus API.

Called by `run_bot.py` (`--mode tournament`) and `ops.unattended` to decide
which tournaments the bot may publish to, enforce the separate MiniBench
opt-in, and detect ended or unknown tournaments before running the bot.
"""

from __future__ import annotations

import re
import time
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

from evaluation.records import parse_utc_datetime

DEFAULT_TARGET_PATH = Path(__file__).resolve().parents[1] / "bot_target.toml"

_TOURNAMENT_URL = "https://www.metaculus.com/api/projects/tournaments/{slug}/"
_REQUIRED_KEYS = frozenset({"tournaments", "minibench_allowed"})
_SLUG_RE = re.compile(r"^[a-z0-9-]+$")
_CHECK_TRIES = 3
_CHECK_SLEEP_S = 1.0
_CHECK_TIMEOUT_S = 10.0
_ENDED_QUIET_WINDOW = timedelta(days=7)


class TargetError(ValueError):
    """Raised when `bot_target.toml` is missing, unreadable, or violates schema rules."""


@dataclass(frozen=True)
class Target:
    """Validated publishing target loaded from `bot_target.toml`."""

    tournaments: tuple[str, ...]
    minibench_allowed: bool


@dataclass(frozen=True)
class TargetCheck:
    """Result of checking every configured tournament against the Metaculus API."""

    problems: tuple[str, ...]
    notes: tuple[str, ...]
    not_started: frozenset[str]


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _scrub(text: str, token: str) -> str:
    if token and token in text:
        return text.replace(token, "[REDACTED]")
    return text


def load_target(path: Path = DEFAULT_TARGET_PATH) -> Target:
    """Read and validate `bot_target.toml`. Raises `TargetError` for a missing or invalid file."""
    path = Path(path)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TargetError(f"Could not read target file {path}: {exc}") from exc

    try:
        data = tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as exc:
        raise TargetError(f"Invalid TOML in {path}: {exc}") from exc

    if not isinstance(data, Mapping):
        raise TargetError(f"Target file {path} must contain a TOML table")

    keys = set(data.keys())
    unknown = sorted(keys - _REQUIRED_KEYS)
    if unknown:
        raise TargetError(f"Unknown key(s) in {path}: {', '.join(unknown)}")
    missing = sorted(_REQUIRED_KEYS - keys)
    if missing:
        raise TargetError(f"Missing required key(s) in {path}: {', '.join(missing)}")

    minibench_allowed = data["minibench_allowed"]
    if not isinstance(minibench_allowed, bool):
        raise TargetError("minibench_allowed must be true or false")

    raw_tournaments = data["tournaments"]
    if not isinstance(raw_tournaments, list) or not raw_tournaments:
        raise TargetError("tournaments must be a non-empty list of slug strings")

    tournaments: list[str] = []
    seen: set[str] = set()
    for item in raw_tournaments:
        if not isinstance(item, str) or not _SLUG_RE.fullmatch(item):
            raise TargetError(f"Invalid tournament slug: {item!r} (expected [a-z0-9-]+)")
        if item in seen:
            raise TargetError(f"Duplicate tournament slug: {item!r}")
        if not minibench_allowed and item.startswith("minibench"):
            raise TargetError(f"Tournament {item!r} requires minibench_allowed = true in {path}")
        seen.add(item)
        tournaments.append(item)

    return Target(tournaments=tuple(tournaments), minibench_allowed=minibench_allowed)


def _safe_parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return parse_utc_datetime(value)
    except ValueError:
        return None


def check_target(
    target: Target,
    *,
    token: str,
    now: datetime,
    get: Callable[..., Any] = requests.get,
    sleep: Callable[[float], None] = time.sleep,
) -> TargetCheck:
    """Ask Metaculus about each tournament in `target`. Never raises; never shows `token`."""
    now_utc = _to_utc(now)
    headers = {"Authorization": f"Token {token}", "Accept-Language": "en"}
    problems: list[str] = []
    notes: list[str] = []
    not_started: set[str] = set()

    for slug in target.tournaments:
        url = _TOURNAMENT_URL.format(slug=slug)
        payload: Mapping[str, Any] | None = None
        not_found = False
        last_error = "unknown error"

        for attempt in range(1, _CHECK_TRIES + 1):
            if attempt > 1:
                sleep(_CHECK_SLEEP_S)
            try:
                resp = get(url, headers=headers, timeout=_CHECK_TIMEOUT_S)
                status = getattr(resp, "status_code", None)
                if status == 404:
                    not_found = True
                    break
                if not isinstance(status, int) or status < 200 or status >= 300:
                    last_error = f"HTTP {status}"
                    continue
                body = resp.json()
                if not isinstance(body, Mapping):
                    last_error = "invalid JSON payload"
                    continue
                payload = body
                break
            except Exception as exc:  # noqa: BLE001 - never raise or leak token
                last_error = _scrub(f"{type(exc).__name__}: {exc}", token)

        if not_found:
            problems.append(f"tournament {slug!r}: unknown name (HTTP 404)")
            continue
        if payload is None:
            notes.append(f"tournament {slug!r}: could not be asked ({last_error})")
            continue

        fc_count = payload.get("forecasts_count")
        if isinstance(fc_count, int) and not isinstance(fc_count, bool) and fc_count == 0:
            not_started.add(slug)

        end_raw = payload.get("forecasting_end_date")
        if end_raw is None:
            continue
        end_dt = _safe_parse_time(end_raw)
        if end_dt is None:
            notes.append(f"tournament {slug!r}: forecasting_end_date could not be read")
            continue
        if end_dt > now_utc:
            continue

        t_type = payload.get("type")
        if t_type == "question_series":
            notes.append(f"tournament {slug!r}: between rounds")
            continue

        start_dt = _safe_parse_time(payload.get("start_date"))
        quiet_since = max(start_dt, end_dt) if start_dt is not None else end_dt
        if (now_utc - quiet_since) >= _ENDED_QUIET_WINDOW:
            problems.append(
                f"tournament {slug!r}: ended (quiet since {quiet_since.strftime('%Y-%m-%dT%H:%M:%SZ')})"
            )
        else:
            notes.append(f"tournament {slug!r}: nothing open now")

    return TargetCheck(
        problems=tuple(problems),
        notes=tuple(notes),
        not_started=frozenset(not_started),
    )
