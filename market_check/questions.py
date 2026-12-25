"""Series list, round generation, yardstick calculation, question formatting, and JSONL storage.

Base module of `market_check`: defines the 12 public-domain FRED series,
builds immutable weekly rounds with calibrated thresholds, computes the same-day
calculator yardstick matching `agent.tools.fred_series`, converts round items
into `BinaryQuestion` objects, hashes the check code, and reads/appends
`rounds.jsonl` and `results.jsonl`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from forecasting_tools.data_models.questions import BinaryQuestion

from agent.calc import series_range, steps_between
from agent.fred import FredClient, FredError, FredSeries
from forecast_log.records import UnsupportedSchemaError
from forecast_log.store import ReadResult, append_jsonl, read_jsonl

SCHEMA_VERSION = 1
CHANCES: tuple[float, ...] = (0.10, 0.40, 0.75, 0.25, 0.60, 0.90)
HORIZON_DAYS = 7
SERIES: tuple[str, ...] = (
    "DGS2",
    "DGS3",
    "DGS10",
    "DFII10",
    "DTB1YR",
    "DTB4WK",
    "ECBESTRVOLWGTTRMDMNRT",
    "ICSA",
    "DCOILBRENTEU",
    "DEXCAUS",
    "DEXKOUS",
    "GASREGW",
)
FRESHER_WEB_SERIES: frozenset[str] = frozenset({"DCOILBRENTEU", "DEXCAUS", "DEXKOUS", "GASREGW"})

_MAX_SERIES_TAIL = 1300
_DECIMALS_LOOKBACK = 60
_MAX_DECIMALS = 4
_HASHED_MODULES: tuple[str, ...] = ("questions.py", "runner.py")
_VALID_STATUSES = frozenset({"ok", "agent_failed", "service_failed", "stale", "expired"})
_VALID_USES = frozenset({"asked", "ranged", "read", "none"})


class CheckError(RuntimeError):
    """A problem to show in one line. Its text never holds an address or a key."""


@dataclass(frozen=True)
class Version:
    """Identity of one agent profile and code revision under test."""

    profile: str
    config_hash: str
    source_hash: str
    check_hash: str


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_str(data: Mapping[str, Any], field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    return value


def _require_opt_str(data: Mapping[str, Any], field: str) -> str | None:
    value = data.get(field)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{field} must be a string or None")
    return value


def _require_finite_float(data: Mapping[str, Any], field: str) -> float:
    value = data.get(field)
    if not _is_finite_number(value):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def _require_opt_finite_float(data: Mapping[str, Any], field: str) -> float | None:
    value = data.get(field)
    if value is None:
        return None
    if not _is_finite_number(value):
        raise ValueError(f"{field} must be a finite number or None")
    return float(value)


def _check_schema_version(data: Mapping[str, Any]) -> int:
    version = data.get("schema_version")
    if not _is_strict_int(version):
        raise ValueError("schema_version must be an integer")
    if version > SCHEMA_VERSION:
        raise UnsupportedSchemaError(f"Unsupported market_check schema_version {version}")
    if version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported market_check schema_version {version}")
    return version


@dataclass(frozen=True)
class RoundItem:
    """One question specification inside a `Round` (no raw FRED observations stored)."""

    series_id: str
    title: str
    units: str
    chance: float
    limit: float

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize this item to a plain JSON-safe dictionary."""
        return {
            "series_id": self.series_id,
            "title": self.title,
            "units": self.units,
            "chance": self.chance,
            "limit": self.limit,
        }

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> RoundItem:
        """Parse and validate a JSON mapping into a `RoundItem`."""
        if not isinstance(data, Mapping):
            raise ValueError("RoundItem must be a JSON object")
        chance = _require_finite_float(data, "chance")
        if not (0.0 < chance < 1.0):
            raise ValueError(f"chance must be in (0, 1), got {chance!r}")
        return cls(
            series_id=_require_str(data, "series_id"),
            title=_require_str(data, "title"),
            units=_require_str(data, "units"),
            chance=chance,
            limit=_require_finite_float(data, "limit"),
        )


@dataclass(frozen=True)
class Round:
    """One immutable round of binary threshold questions sharing a single target date."""

    schema_version: int
    number: int
    created_at: str
    target_date: str
    items: tuple[RoundItem, ...]

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize this round to a plain JSON-safe dictionary."""
        return {
            "schema_version": self.schema_version,
            "number": self.number,
            "created_at": self.created_at,
            "target_date": self.target_date,
            "items": [item.to_json_dict() for item in self.items],
        }

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> Round:
        """Parse and validate a JSON mapping into a `Round`.

        Raises `UnsupportedSchemaError` when `schema_version > 1` and
        `ValueError` on missing or invalid fields.
        """
        if not isinstance(data, Mapping):
            raise ValueError("Round must be a JSON object")
        version = _check_schema_version(data)
        number = data.get("number")
        if not _is_strict_int(number) or number < 1:
            raise ValueError("number must be an integer >= 1")
        created_at = _require_str(data, "created_at")
        target_date = _require_str(data, "target_date")
        # Validate ISO date format strictly.
        date.fromisoformat(target_date)
        raw_items = data.get("items")
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError("items must be a non-empty list")
        items = tuple(RoundItem.from_json_dict(item) for item in raw_items)
        return cls(
            schema_version=version,
            number=number,
            created_at=created_at,
            target_date=target_date,
            items=items,
        )


@dataclass(frozen=True)
class Yardstick:
    """Same-day calculator reference probability, step count, and newest observation date."""

    chance: float
    steps: int
    last_date: date


@dataclass(frozen=True)
class CheckResult:
    """One persisted outcome line in `benchmarks/market_check/results.jsonl`."""

    schema_version: int
    round_number: int
    series_id: str
    target_date: str
    limit: float
    chance: float
    profile: str
    config_hash: str
    source_hash: str
    check_hash: str
    run_id: str | None
    at: str
    status: str
    error: str | None
    yardstick: float | None
    yardstick_steps: int | None
    yardstick_last_date: str | None
    answer: float | None
    use: str | None
    forced_by: str | None
    models: list[str]
    calls: int
    seconds: float

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize this result to a plain JSON-safe dictionary."""
        return {
            "schema_version": self.schema_version,
            "round_number": self.round_number,
            "series_id": self.series_id,
            "target_date": self.target_date,
            "limit": self.limit,
            "chance": self.chance,
            "profile": self.profile,
            "config_hash": self.config_hash,
            "source_hash": self.source_hash,
            "check_hash": self.check_hash,
            "run_id": self.run_id,
            "at": self.at,
            "status": self.status,
            "error": self.error,
            "yardstick": self.yardstick,
            "yardstick_steps": self.yardstick_steps,
            "yardstick_last_date": self.yardstick_last_date,
            "answer": self.answer,
            "use": self.use,
            "forced_by": self.forced_by,
            "models": list(self.models),
            "calls": self.calls,
            "seconds": self.seconds,
        }

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> CheckResult:
        """Parse and validate a JSON mapping into a `CheckResult`.

        Raises `UnsupportedSchemaError` when `schema_version > 1` and
        `ValueError` on missing or malformed fields.
        """
        if not isinstance(data, Mapping):
            raise ValueError("CheckResult must be a JSON object")
        version = _check_schema_version(data)
        round_number = data.get("round_number")
        if not _is_strict_int(round_number) or round_number < 1:
            raise ValueError("round_number must be an integer >= 1")
        target_date = _require_str(data, "target_date")
        date.fromisoformat(target_date)
        chance = _require_finite_float(data, "chance")
        if not (0.0 < chance < 1.0):
            raise ValueError(f"chance must be in (0, 1), got {chance!r}")

        status = _require_str(data, "status")
        if status not in _VALID_STATUSES:
            raise ValueError(f"Unknown status {status!r}")

        yardstick_val = _require_opt_finite_float(data, "yardstick")
        if yardstick_val is not None and not (0.0 <= yardstick_val <= 1.0):
            raise ValueError(f"yardstick must be in [0, 1], got {yardstick_val!r}")
        yardstick_steps = data.get("yardstick_steps")
        if yardstick_steps is not None and (
            not _is_strict_int(yardstick_steps) or yardstick_steps < 1
        ):
            raise ValueError("yardstick_steps must be an integer >= 1 or None")
        yardstick_last_date = _require_opt_str(data, "yardstick_last_date")
        if yardstick_last_date is not None:
            date.fromisoformat(yardstick_last_date)

        answer = _require_opt_finite_float(data, "answer")
        if answer is not None and not (0.0 <= answer <= 1.0):
            raise ValueError(f"answer must be in [0, 1], got {answer!r}")

        use = _require_opt_str(data, "use")
        if use is not None and use not in _VALID_USES:
            raise ValueError(f"Unknown use {use!r}")

        models = data.get("models")
        if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
            raise ValueError("models must be a list of strings")

        calls = data.get("calls")
        if not _is_strict_int(calls) or calls < 0:
            raise ValueError("calls must be an integer >= 0")
        seconds = _require_finite_float(data, "seconds")
        if seconds < 0.0:
            raise ValueError("seconds must be >= 0")

        return cls(
            schema_version=version,
            round_number=round_number,
            series_id=_require_str(data, "series_id"),
            target_date=target_date,
            limit=_require_finite_float(data, "limit"),
            chance=chance,
            profile=_require_str(data, "profile"),
            config_hash=_require_str(data, "config_hash"),
            source_hash=_require_str(data, "source_hash"),
            check_hash=_require_str(data, "check_hash"),
            run_id=_require_opt_str(data, "run_id"),
            at=_require_str(data, "at"),
            status=status,
            error=_require_opt_str(data, "error"),
            yardstick=yardstick_val,
            yardstick_steps=yardstick_steps,
            yardstick_last_date=yardstick_last_date,
            answer=answer,
            use=use,
            forced_by=_require_opt_str(data, "forced_by"),
            models=list(models),
            calls=calls,
            seconds=seconds,
        )


def read_series(fred: FredClient, series_id: str) -> FredSeries:
    """Read one series. Turns `FredError` into `CheckError` with `from None`, so no traceback can show the key."""
    try:
        return fred.series(series_id)
    except FredError as exc:
        raise CheckError(str(exc)) from None


def _series_params(series: FredSeries, target: date) -> tuple[int, str, bool]:
    """Return `(steps, scale, keep_trend)` matching `agent.tools.fred_series`."""
    if not series.dates or not series.values or len(series.dates) != len(series.values):
        raise ValueError(f"series {series.series_id} has missing or mismatched observations")
    steps = steps_between(series.dates[-1], target, series.frequency)
    keep_trend = not series.frequency.strip().startswith(("Daily", "Weekly"))
    scale = "level" if "percent" in series.units.lower() else "auto"
    return steps, scale, keep_trend


def yardstick(series: FredSeries, limit: float, target: date) -> Yardstick:
    """The chance that `fred_series` gives for these inputs. Raises ValueError like `steps_between` and `series_range`."""
    steps, scale, keep_trend = _series_params(series, target)
    sr = series_range(
        series.values[-_MAX_SERIES_TAIL:],
        steps,
        threshold=limit,
        scale=scale,
        keep_trend=keep_trend,
    )
    if sr.prob_above is None:
        raise ValueError("series_range returned no prob_above")
    return Yardstick(chance=sr.prob_above, steps=steps, last_date=series.dates[-1])


def _max_decimals(values: Sequence[float]) -> int:
    """Return the largest decimal precision among the last 60 values, clamped to `[0, 4]`."""
    best = 0
    for val in values[-_DECIMALS_LOOKBACK:]:
        exp = Decimal(repr(float(val))).normalize().as_tuple().exponent
        if isinstance(exp, int) and exp < 0:
            best = max(best, -exp)
    return min(_MAX_DECIMALS, max(0, best))


def _raw_limit(series: FredSeries, chance: float, target: date) -> float:
    """Compute the unrounded threshold targeting `chance` by interpolating `series_range` percentiles."""
    steps, scale, keep_trend = _series_params(series, target)
    sr = series_range(
        series.values[-_MAX_SERIES_TAIL:],
        steps,
        threshold=series.values[-1],
        scale=scale,
        keep_trend=keep_trend,
    )
    levels = sorted(sr.percentiles.keys())
    pct_values = [sr.percentiles[lv] for lv in levels]
    return float(np.interp(1.0 - chance, levels, pct_values))


def _rounded_limit(series: FredSeries, chance: float, target: date) -> float:
    """Compute the rounded threshold for `series`, nudged by one last-decimal unit if equal to the last value."""
    raw = _raw_limit(series, chance, target)
    decimals = _max_decimals(series.values)
    rounded = round(raw, decimals)
    last_val = float(series.values[-1])
    if rounded == last_val:
        step = 10.0 ** (-decimals)
        rounded = round(rounded + step, decimals)
    return float(rounded)


def make_round(number: int, series: Sequence[FredSeries], *, now: datetime) -> Round:
    """Build round `number` (>= 1) from freshly read series. Raises ValueError when a series cannot be projected."""
    if not _is_strict_int(number) or number < 1:
        raise ValueError(f"round number must be an integer >= 1, got {number!r}")
    if not series:
        raise ValueError("series must be non-empty")

    now_utc = now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)
    target_day = now_utc.date() + timedelta(days=HORIZON_DAYS)

    items: list[RoundItem] = []
    for position, fs in enumerate(series):
        chance = CHANCES[(position + number - 1) % len(CHANCES)]
        limit = _rounded_limit(fs, chance, target_day)
        items.append(
            RoundItem(
                series_id=fs.series_id,
                title=fs.title,
                units=fs.units,
                chance=chance,
                limit=limit,
            )
        )

    return Round(
        schema_version=SCHEMA_VERSION,
        number=number,
        created_at=now_utc.isoformat(),
        target_date=target_day.isoformat(),
        items=tuple(items),
    )


def _fmt_limit(value: float) -> str:
    """Format a threshold cleanly without scientific notation or redundant trailing zeros."""
    dec = Decimal(repr(float(value))).normalize()
    text = format(dec, "f")
    return "0" if text == "-0" else text


def to_question(round_: Round, item: RoundItem) -> BinaryQuestion:
    """The question the agent sees. Never the chance."""
    position: int | None = None
    for idx, candidate in enumerate(round_.items):
        if candidate == item:
            position = idx
            break
    if position is None:
        raise ValueError(f"Item {item.series_id!r} is not part of round {round_.number}")

    qid = 900_000_000 + 100 * round_.number + position
    target_day = date.fromisoformat(round_.target_date)
    close_dt = datetime(target_day.year, target_day.month, target_day.day, 0, 0, 0, tzinfo=UTC)
    limit_str = _fmt_limit(item.limit)

    question_text = (
        f'Will "{item.title}" (FRED series {item.series_id}) '
        f"be higher than {limit_str} on {round_.target_date}? Unit: {item.units}."
    )
    resolution_criteria = (
        f"Yes if the value of FRED series {item.series_id} for {round_.target_date} "
        f"is strictly higher than {limit_str}. If there is no value for that day, "
        "the most recent day before it counts. The first published value counts, "
        "not later revisions."
    )
    return BinaryQuestion(
        question_text=question_text,
        resolution_criteria=resolution_criteria,
        id_of_question=qid,
        id_of_post=qid,
        page_url=f"https://market-check.example/{round_.number}/{item.series_id}",
        close_time=close_dt,
        scheduled_resolution_time=close_dt,
        already_forecasted=False,
        tournament_slugs=[],
    )


def check_hash(folder: Path = Path(__file__).parent) -> str:
    """12 hex digits over the bytes of `questions.py` and `runner.py`."""
    folder = Path(folder)
    hasher = hashlib.sha256()
    for name in sorted(_HASHED_MODULES):
        raw = (folder / name).read_bytes()
        hasher.update(name.encode("utf-8") + b"\x00" + raw + b"\x00")
    return hasher.hexdigest()[:12]


class RoundStore:
    """Reads and appends `rounds.jsonl` and `results.jsonl` under one folder."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.rounds_path = self.root / "rounds.jsonl"
        self.results_path = self.root / "results.jsonl"

    def append_round(self, round_: Round) -> None:
        """Append one `Round` line to `rounds.jsonl`."""
        append_jsonl(self.rounds_path, round_.to_json_dict())

    def append_result(self, result: CheckResult) -> None:
        """Redact and append one `CheckResult` line to `results.jsonl`."""
        append_jsonl(self.results_path, result.to_json_dict())

    def rounds(self) -> ReadResult[Round]:
        """Read all valid `Round` lines, isolating corrupt or unsupported schema lines."""
        return read_jsonl(self.rounds_path, Round.from_json_dict)

    def results(self) -> ReadResult[CheckResult]:
        """Read all valid `CheckResult` lines, isolating corrupt or unsupported schema lines."""
        return read_jsonl(self.results_path, CheckResult.from_json_dict)
