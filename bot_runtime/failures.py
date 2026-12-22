from __future__ import annotations

import asyncio
import math
import re
from enum import Enum
from typing import Any

import litellm

_RETRY_DELAY_RE = re.compile(r'"retryDelay"\s*:\s*"([^"]+)"')

_TRANSIENT_BACKOFF_KINDS = frozenset(
    {
        "rate_limit",
        "server",
        "timeout",
        "connection",
        "in_band_error",
    }
)


class FailureKind(str, Enum):
    RATE_LIMIT = "rate_limit"
    DAILY_QUOTA = "daily_quota"
    SERVER = "server"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    TRUNCATED = "truncated"
    EMPTY = "empty"
    IN_BAND_ERROR = "in_band_error"
    BLOCKED = "blocked"
    REJECTED = "rejected"
    UNEXPECTED = "unexpected"


class BadReply(RuntimeError):
    """Raised when an HTTP-200 LLM reply is unusable (empty, truncated, blocked, or in-band error)."""

    def __init__(self, kind: FailureKind, message: str = "") -> None:
        self.kind = kind
        super().__init__(message or kind.value)


def extract_http_status(error: BaseException) -> int | None:
    """Return an integer HTTP status code from an exception when available."""
    raw = getattr(error, "status_code", None)
    if raw is None:
        response = getattr(error, "response", None)
        if response is not None:
            raw = getattr(response, "status_code", None)
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return None


def classify(error: BaseException) -> FailureKind:
    """Classify a model call error into a FailureKind (first matching condition wins)."""
    if isinstance(error, BadReply):
        return error.kind

    message = str(error)
    if "Error converting to valid response block" in message:
        return FailureKind.IN_BAND_ERROR

    status = extract_http_status(error)
    msg_lower = message.lower()

    if status == 429 or isinstance(error, litellm.RateLimitError):
        if "perday" in msg_lower or "per-day" in msg_lower:
            return FailureKind.DAILY_QUOTA
        return FailureKind.RATE_LIMIT

    if status == 408 or isinstance(error, (TimeoutError, asyncio.TimeoutError, litellm.Timeout)):
        return FailureKind.TIMEOUT

    if isinstance(error, litellm.APIConnectionError):
        return FailureKind.CONNECTION

    if (status is not None and status >= 500) or isinstance(
        error, (litellm.InternalServerError, litellm.ServiceUnavailableError)
    ):
        return FailureKind.SERVER

    if status is not None and 400 <= status < 500:
        return FailureKind.REJECTED

    return FailureKind.UNEXPECTED


def native_finish_reason(choice: Any) -> str | None:
    """Return provider-specific native_finish_reason if present on a choice."""
    psf = getattr(choice, "provider_specific_fields", None)
    if isinstance(psf, dict):
        val = psf.get("native_finish_reason")
        if isinstance(val, str) and val:
            return val
    extra = getattr(choice, "model_extra", None)
    if isinstance(extra, dict):
        val = extra.get("native_finish_reason")
        if isinstance(val, str) and val:
            return val
    return None


def check_reply(response: Any) -> None:
    """Validate a raw ModelResponse before its finish reason is discarded; raises BadReply."""
    choices = getattr(response, "choices", None)
    if not choices:
        raise BadReply(FailureKind.EMPTY, "Model response had no choices")

    choice = choices[0]
    native_fr = native_finish_reason(choice)
    if native_fr is not None and native_fr.strip().lower() == "error":
        raise BadReply(
            FailureKind.IN_BAND_ERROR,
            f"Provider reported native_finish_reason={native_fr!r}",
        )

    finish = getattr(choice, "finish_reason", None)
    finish_norm = finish.strip().lower() if isinstance(finish, str) else None
    if finish_norm == "length":
        raise BadReply(FailureKind.TRUNCATED, "Reply truncated at token limit")
    if finish_norm == "content_filter":
        raise BadReply(FailureKind.BLOCKED, "Reply blocked by content_filter")

    message = getattr(choice, "message", None)
    content = getattr(message, "content", None) if message is not None else None
    if not isinstance(content, str) or not content.strip():
        raise BadReply(FailureKind.EMPTY, "Reply content is null or blank")


def _parse_nonnegative_seconds(raw: str) -> float | None:
    text = raw.strip()
    if text.endswith("s") or text.endswith("S"):
        text = text[:-1].strip()
    try:
        value = float(text)
    except ValueError:
        return None
    if math.isfinite(value) and value >= 0.0:
        return value
    return None


def server_retry_hint(error: BaseException) -> float | None:
    """Extract retry delay in seconds from '"retryDelay": "..."' or Retry-After header."""
    match = _RETRY_DELAY_RE.search(str(error))
    if match:
        parsed = _parse_nonnegative_seconds(match.group(1))
        if parsed is not None:
            return parsed

    headers = getattr(error, "headers", None)
    if headers is None:
        response = getattr(error, "response", None)
        if response is not None:
            headers = getattr(response, "headers", None)
    if headers is not None and hasattr(headers, "items"):
        for key, val in headers.items():
            if isinstance(key, str) and key.lower() == "retry-after" and isinstance(val, str):
                parsed = _parse_nonnegative_seconds(val)
                if parsed is not None:
                    return parsed
    return None


def wait_seconds(
    kind: FailureKind,
    attempt: int,
    hint: float | None,
    u: float,
) -> float | None:
    """Compute backoff delay before retrying on the same link, or None to move to the next link."""
    if kind.value in _TRANSIENT_BACKOFF_KINDS:
        valid_hint: float | None = None
        if (
            hint is not None
            and isinstance(hint, (int, float))
            and not isinstance(hint, bool)
            and math.isfinite(hint)
            and hint >= 0.0
        ):
            valid_hint = float(hint)

        if valid_hint is not None and valid_hint > 60.0:
            return None

        base = 20.0 if (kind == FailureKind.RATE_LIMIT and valid_hint is None) else 5.0
        cap = min(60.0, base * (2.0 ** (attempt - 1)))
        jittered = cap * (0.5 + 0.5 * u)
        if valid_hint is not None:
            return max(valid_hint + 5.0 * u, jittered)
        return jittered

    if kind in (FailureKind.TRUNCATED, FailureKind.EMPTY):
        return 0.0 if attempt == 1 else None

    return None
