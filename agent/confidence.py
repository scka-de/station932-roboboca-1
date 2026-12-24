"""Pure functions for reading agent starting points, validating market prices, and scoring confidence.

Called by `agent.loop`, `bot_runtime.agent_bot`, and offline regression scripts.
Never raises on untrusted model fields (`read_class`, `read_start`); verifies
that a claimed market price actually appears in a search or web-page note
alongside the market name and away from Metaculus text before using it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

START_KINDS: tuple[str, ...] = (
    "price",
    "odds",
    "poll",
    "consensus",
    "history",
    "count",
    "status",
    "none",
)
MARKETS: tuple[str, ...] = (
    "polymarket",
    "kalshi",
    "manifold",
    "predictit",
    "betfair",
    "smarkets",
    "fedwatch",
)

_MAX_SOURCE_CHARS = 200
_MAX_PRICE_AGE_DAYS = 14
_PRICE_MATCH_TOL = 0.0051
_METACULUS_WINDOW_CHARS = 200
_PRICE_NOTE_TOOLS = frozenset({"web_search", "open_page"})

_PLAIN_NUMBER_RE = re.compile(r"[+-]?\d+(?:\.\d+)?")
_ISO_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_PCT_OR_CENTS_RE = re.compile(
    r"(?<![0-9.])(\d+(?:\.\d+)?)\s*(?:%|¢|percent\b|cents?\b)",
    re.IGNORECASE,
)
_DEC_PROB_RE = re.compile(
    r"(?<![0-9.])(0\.\d{2,})(?![0-9]|\.\d)(?!\s*(?:%|¢|percent\b|cents?\b))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Note:
    """One cleaned tool result captured before context shortening for price checks and second opinions."""

    step: int
    tool: str
    text: str
    sha256: str | None


@dataclass(frozen=True)
class Start:
    """Structured starting point reported by the agent alongside its forecast."""

    kind: str
    value: float | None
    source: str
    day: date | None
    same_question: bool


@dataclass(frozen=True)
class PriceCheck:
    """Result of checking whether a reported `Start` provides a usable market price."""

    price: float | None
    age_days: int | None
    refused: str | None


@dataclass(frozen=True)
class Confidence:
    """Confidence level derived from the distance between a final forecast and a usable price."""

    level: str
    reason: str
    distance: float | None


def read_class(raw: Any, names: Sequence[str]) -> str | None:
    """Return the canonical class name matching `raw` (ignoring case and outer spaces), or None.

    Never raises on non-string or unexpected inputs.
    """
    if not isinstance(raw, str):
        return None
    needle = raw.strip().lower()
    if not needle:
        return None
    for name in names:
        if name.strip().lower() == needle:
            return name
    return None


def _read_optional_number(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    if isinstance(raw, str):
        trimmed = raw.strip()
        if _PLAIN_NUMBER_RE.fullmatch(trimmed) is None:
            return None
        try:
            val = float(trimmed)
        except (ValueError, OverflowError):
            return None
        return val if math.isfinite(val) else None
    return None


def _read_iso_day(raw: Any) -> date | None:
    if not isinstance(raw, str):
        return None
    trimmed = raw.strip()
    if _ISO_DAY_RE.fullmatch(trimmed) is None:
        return None
    try:
        return date.fromisoformat(trimmed)
    except ValueError:
        return None


def read_start(raw: Any) -> Start | None:
    """Parse the `start` object from a `finish` call into a `Start`, or None if invalid.

    Requires a mapping with a known `kind`. Non-finite or boolean `value`,
    non-ISO `date`, and non-`True` `same_question` degrade cleanly instead of
    raising.
    """
    if not isinstance(raw, Mapping):
        return None
    raw_kind = raw.get("kind")
    if not isinstance(raw_kind, str):
        return None
    kind = raw_kind.strip().lower()
    if kind not in START_KINDS:
        return None

    value = _read_optional_number(raw.get("value"))
    raw_source = raw.get("source")
    source = raw_source.strip()[:_MAX_SOURCE_CHARS] if isinstance(raw_source, str) else ""
    day = _read_iso_day(raw.get("date"))
    same_question = raw.get("same_question") is True
    return Start(kind=kind, value=value, source=source, day=day, same_question=same_question)


def _note_confirms_price(text: str, value: float, markets: Sequence[str]) -> bool:
    lower = text.lower()
    if not any(market in lower for market in markets):
        return False

    for regex, scale in ((_PCT_OR_CENTS_RE, 0.01), (_DEC_PROB_RE, 1.0)):
        for match in regex.finditer(text):
            try:
                cand = float(match.group(1)) * scale
            except ValueError:
                continue
            if abs(cand - value) > _PRICE_MATCH_TOL:
                continue
            lo = max(0, match.start() - _METACULUS_WINDOW_CHARS)
            hi = min(len(lower), match.end() + _METACULUS_WINDOW_CHARS)
            if "metaculus" not in lower[lo:hi]:
                return True
    return False


def check_price(start: Start | None, notes: Sequence[Note], today: date) -> PriceCheck:
    """Apply the usable-price validation rules in order and return a `PriceCheck`.

    Refusal codes in evaluation order: `no_start`, `kind`, `not_same`, `value`,
    `day`, `market`, `metaculus`, `not_in_sources`. Only `web_search` and
    `open_page` notes can confirm a price.
    """
    if start is None:
        return PriceCheck(price=None, age_days=None, refused="no_start")
    if start.kind != "price":
        return PriceCheck(price=None, age_days=None, refused="kind")
    if not start.same_question:
        return PriceCheck(price=None, age_days=None, refused="not_same")
    if start.value is None or not math.isfinite(start.value) or not (0.01 <= start.value <= 0.99):
        return PriceCheck(price=None, age_days=None, refused="value")
    if start.day is None:
        return PriceCheck(price=None, age_days=None, refused="day")
    age = (today - start.day).days
    if age < 0 or age > _MAX_PRICE_AGE_DAYS:
        return PriceCheck(price=None, age_days=None, refused="day")

    src_lower = start.source.lower()
    matched_markets = [m for m in MARKETS if m in src_lower]
    if not matched_markets:
        return PriceCheck(price=None, age_days=None, refused="market")
    if "metaculus" in src_lower:
        return PriceCheck(price=None, age_days=None, refused="metaculus")

    for note in notes:
        if note.tool not in _PRICE_NOTE_TOOLS:
            continue
        if _note_confirms_price(note.text, start.value, matched_markets):
            return PriceCheck(price=start.value, age_days=age, refused=None)

    return PriceCheck(price=None, age_days=None, refused="not_in_sources")


def price_level(probability: float, price: float) -> tuple[str, float]:
    """Return `(level, rounded_distance)` from `round(|probability - price|, 4)`.

    Thresholds: `<= 0.10` is `high`, `<= 0.20` is `medium`, above `0.20` is `low`.
    """
    distance = round(abs(float(probability) - float(price)), 4)
    if distance <= 0.10:
        return "high", distance
    if distance <= 0.20:
        return "medium", distance
    return "low", distance
