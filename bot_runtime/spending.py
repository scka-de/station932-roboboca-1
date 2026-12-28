"""Caps on what paid models may cost, checked before every paid call.

`run_bot.main()` reads the OpenRouter key once with `read_key_status`, checks
it with `check_key`, and builds one `SpendingGate` for the run. The gate hangs
on the shared `ModelPool`; `ResilientLlm` asks it before each paid call and
tells it afterwards what the call cost. OpenRouter's own key limit and prepaid
balance are the outer wall; this gate keeps one runaway question or one bad
day from using all of it. Uses no LiteLLM, so importing it stays cheap.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests

from bot_runtime.settings import ModelLink

KEY_STATUS_URL = "https://openrouter.ai/api/v1/key"
_KEY_TIMEOUT_S = 10.0
_KEY_RETRY_WAITS_S: tuple[float, ...] = (5.0, 15.0)
_EXTRA_PROMPT_TOKENS = 200
_TOLERANCE_USD = 1e-9
_CALLS_KEPT_FOR_ANSWER = 3


class SpendingError(RuntimeError):
    """The key cannot be used for paid calls. The text never holds the key, its label or a reply body."""


@dataclass(frozen=True)
class SpendingCaps:
    """The owner's limits in USD, from `[spending]` in `bot_profiles.toml`.

    `key_limit` is the highest limit that the OpenRouter key itself may have.
    """

    per_question: float
    per_run: float
    per_day: float
    key_limit: float


@dataclass(frozen=True)
class KeyStatus:
    """What OpenRouter says about the key: its limit, what is left, and today's use (UTC)."""

    limit_usd: float
    remaining_usd: float
    used_today_usd: float


@dataclass(frozen=True)
class Refusal:
    """Which cap stops a call: `question`, `run`, `day` or `key`, with the needed and left USD."""

    cap: str
    needed_usd: float
    left_usd: float

    def describe(self) -> str:
        """Say in fixed words which limit was reached, so equal causes read the same in a report."""
        return {
            "question": "the money cap of the question is reached",
            "run": "the money cap of the run is reached",
            "day": "the money cap of the day is reached",
            "key": "no money left on the key",
        }[self.cap]


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _parse_key_status(body: Any) -> KeyStatus:
    """Turn the reply of the key address into a `KeyStatus`, or raise `SpendingError`."""
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, dict):
        raise SpendingError("OpenRouter's reply about the key has no data")
    if "limit" in data and data["limit"] is None:
        raise SpendingError("the key has no credit limit")
    if "limit_reset" not in data or data["limit_reset"] is not None:
        raise SpendingError("the key's limit resets or is unknown; set one that does not")
    for name in ("limit", "limit_remaining", "usage_daily"):
        if not _is_finite_number(data.get(name)):
            raise SpendingError(f"OpenRouter's reply about the key has no usable {name}")
    return KeyStatus(
        limit_usd=float(data["limit"]),
        remaining_usd=float(data["limit_remaining"]),
        used_today_usd=float(data["usage_daily"]),
    )


def read_key_status(
    api_key: str,
    *,
    get: Callable[..., Any] = requests.get,
    sleep: Callable[[float], None] = time.sleep,
) -> KeyStatus:
    """Read the key's limit and use from OpenRouter, with up to 3 tries of 10 seconds.

    Raises `SpendingError` at once when the key is refused (401, 403) or its
    limit is unsuitable, and after the third failed try for anything else.
    Error texts name only the status or the exception type.
    """
    problem = "no try was made"
    for attempt in range(len(_KEY_RETRY_WAITS_S) + 1):
        if attempt > 0:
            sleep(_KEY_RETRY_WAITS_S[attempt - 1])
        try:
            response = get(
                KEY_STATUS_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=_KEY_TIMEOUT_S,
            )
            status = response.status_code
            body = response.json() if status == 200 else None
        except Exception as exc:  # noqa: BLE001 - any transport or JSON problem is worth another try
            problem = type(exc).__name__
            continue
        if status in (401, 403):
            raise SpendingError(f"OpenRouter refused the key (HTTP {status})")
        if status != 200:
            problem = f"HTTP {status}"
            continue
        return _parse_key_status(body)
    raise SpendingError(f"could not read the key's limit from OpenRouter ({problem})")


def check_key(status: KeyStatus, caps: SpendingCaps) -> list[str]:
    """Return the reasons why this key may not pay; empty when it may."""
    reasons: list[str] = []
    if status.limit_usd > caps.key_limit:
        reasons.append("the key's limit is above max_key_limit_usd")
    if status.remaining_usd <= 0.0:
        reasons.append("no money left on the key")
    return reasons


def prompt_token_bound(prompt: Any) -> int:
    """Return at least as many tokens as `prompt` can have: one per UTF-8 byte, plus 200 for wrapping."""
    text = json.dumps(prompt, ensure_ascii=False, default=str)
    return len(text.encode("utf-8", "surrogatepass")) + _EXTRA_PROMPT_TOKENS


class SpendingGate:
    """Counts what one run spends and refuses a call that could pass a cap.

    Paid calls never overlap (one question and one member at a time), so a
    reservation is not held while its call runs. A run that passes midnight UTC
    counts fully on the old day, which is stricter, never looser. `repr()`
    hides the key.
    """

    def __init__(self, api_key: str, status: KeyStatus, caps: SpendingCaps) -> None:
        """Bind the key, its status and the caps; raises `ValueError` for an empty key or a cap <= 0."""
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("SpendingGate needs a key")
        for value in (caps.per_question, caps.per_run, caps.per_day, caps.key_limit):
            if not _is_finite_number(value) or value <= 0.0:
                raise ValueError("SpendingGate needs caps above 0")
        self.api_key = api_key.strip()
        self.status = status
        self.caps = caps
        self.reported_usd = 0.0
        self.reserved_usd = 0.0
        self._key_refused = False

    def __repr__(self) -> str:
        return f"SpendingGate(caps={self.caps!r}, status={self.status!r})"

    @property
    def spent_usd(self) -> float:
        """What this run counts as spent: reported costs plus full reservations without a report."""
        return self.reported_usd + self.reserved_usd

    def _left(self) -> dict[str, float]:
        """Return what is left under the caps of run, day and key, in the order they are checked."""
        spent = self.spent_usd
        return {
            "run": self.caps.per_run - spent,
            "day": self.caps.per_day - self.status.used_today_usd - spent,
            "key": 0.0 if self._key_refused else self.status.remaining_usd - spent,
        }

    def startable_questions(self) -> int:
        """Return how many questions can start with their whole cap still free."""
        free = min(self._left().values())
        return max(0, math.floor((free + _TOLERANCE_USD) / self.caps.per_question))

    def start_refusal(self) -> Refusal:
        """Name the tightest limit, for the message when no question can start."""
        left = self._left()
        cap = min(left, key=lambda name: left[name])
        return Refusal(cap, self.caps.per_question, max(0.0, left[cap]))

    def need_usd(self, link: ModelLink, prompt: Any) -> float:
        """Return the highest possible price of one call of `link` with `prompt`."""
        tokens_in = prompt_token_bound(prompt)
        tokens_out = link.max_output_tokens or 0
        return (tokens_in * link.max_input_usd_per_m + tokens_out * link.max_output_usd_per_m) / 1e6

    def money_short(self, link: ModelLink, prompt: Any, *, question_usd: float) -> bool:
        """Return True when the question's cap leaves fewer than 3 calls: two to answer, one to spare."""
        left = self.caps.per_question - question_usd
        return left < _CALLS_KEPT_FOR_ANSWER * self.need_usd(link, prompt)

    def reserve(self, link: ModelLink, prompt: Any, *, question_usd: float) -> float | Refusal:
        """Return the USD this call may cost at most, or the first cap that it could pass."""
        need = self.need_usd(link, prompt)
        left = {"question": self.caps.per_question - question_usd, **self._left()}
        for cap, usd in left.items():
            if need > usd + _TOLERANCE_USD:
                return Refusal(cap, need, max(0.0, usd))
        return need

    def settle(
        self, reservation_usd: float, *, reported_usd: float | None, not_charged: bool
    ) -> tuple[float, str]:
        """Add the cost of one finished call to the run and return `(usd, cost_source)`.

        Without a reported cost the whole reservation counts, unless the call is
        known not to be charged.
        """
        if reported_usd is not None:
            self.reported_usd += reported_usd
            return reported_usd, "reported"
        if not_charged:
            return 0.0, "not_charged"
        self.reserved_usd += reservation_usd
        return reservation_usd, "reserved"

    def key_refused(self) -> None:
        """Remember that OpenRouter answered 402, so this run makes no further paid call."""
        self._key_refused = True

    def describe(self) -> str:
        """Return the one-line spending report of the run; today and key include this run."""
        spent = self.spent_usd
        line = (
            f"SPENDING: run ${spent:.4f} of ${self.caps.per_run:.2f}, "
            f"today ${self.status.used_today_usd + spent:.4f} of ${self.caps.per_day:.2f}, "
            f"key ${self.status.remaining_usd - spent:.4f} left of ${self.status.limit_usd:.2f}"
        )
        if self.reserved_usd > 0.0:
            line += f"; ${self.reserved_usd:.4f} of it is reserved, not reported"
        return line
