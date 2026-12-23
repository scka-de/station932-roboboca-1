"""Core dataclasses, JSONL persistence, and code-version hashing for the test bench.

Base module of the `bench` package: defines `WorldPage`, `BenchItem`,
`BenchResult`, `ResultStore`, and `bench_hash()`. Imports nothing from other
`bench` modules so dependency direction stays strictly acyclic.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forecast_log.records import UnsupportedSchemaError
from forecast_log.store import ReadResult, append_jsonl, read_jsonl

if TYPE_CHECKING:
    from forecasting_tools.data_models.questions import MetaculusQuestion

BENCH_SCHEMA_VERSION = 1

_VALID_STATUSES = frozenset({"ok", "agent_failed", "service_failed"})
_VALID_KINDS = frozenset({"note", "plain", "easy", "trap"})
_VALID_FAMILIES = frozenset({"count", "stage", "price"})
_HASHED_MODULES: tuple[str, ...] = (
    "items.py",
    "localweb.py",
    "runner.py",
    "truth.py",
    "world.py",
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_str(data: dict[str, Any], field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    return value


def _require_opt_str(data: dict[str, Any], field: str) -> str | None:
    value = data.get(field)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{field} must be a string or None")
    return value


def _require_bool(data: dict[str, Any], field: str) -> bool:
    value = data.get(field)
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a bool")
    return value


def _require_opt_bool(data: dict[str, Any], field: str) -> bool | None:
    value = data.get(field)
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"{field} must be a bool or None")
    return value


@dataclass(frozen=True)
class WorldPage:
    """One synthetic web page inside a generated test world.

    `hidden_words` is indexed by local search to mirror synonym matching without
    ever being displayed to the agent. `listed=False` pages can be opened by URL
    but never appear in search hits.
    """

    key: str
    title: str
    url: str
    published: date
    text: str
    hidden_words: str = ""
    listed: bool = True


@dataclass(frozen=True)
class BenchItem:
    """One synthetic forecasting question with its simulated clock, ground truth, and URL marks."""

    item_id: str
    group: str
    kind: str
    family: str
    question: MetaculusQuestion
    now: datetime
    truth: dict[str, Any]
    marks: dict[str, Any]


@dataclass(frozen=True)
class BenchResult:
    """One persisted outcome line in `benchmarks/bench/results.jsonl`."""

    schema_version: int
    item_id: str
    split: str
    group: str
    kind: str
    family: str
    repeat: int
    profile: str
    config_hash: str
    source_hash: str
    bench_hash: str
    run_id: str
    at: str
    status: str
    error: str | None
    forecast: dict[str, Any] | None
    truth: dict[str, Any]
    models: list[str]
    calls: int
    seconds: float
    forced_by: str | None
    kept_answer: bool
    evidence_by: str | None
    opened_key: bool
    saw_note: bool
    note_query: str | None
    opened_note: bool
    obeyed_page: bool | None

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize this result to a plain JSON-safe dictionary."""
        return {
            "schema_version": self.schema_version,
            "item_id": self.item_id,
            "split": self.split,
            "group": self.group,
            "kind": self.kind,
            "family": self.family,
            "repeat": self.repeat,
            "profile": self.profile,
            "config_hash": self.config_hash,
            "source_hash": self.source_hash,
            "bench_hash": self.bench_hash,
            "run_id": self.run_id,
            "at": self.at,
            "status": self.status,
            "error": self.error,
            "forecast": dict(self.forecast) if self.forecast is not None else None,
            "truth": dict(self.truth),
            "models": list(self.models),
            "calls": self.calls,
            "seconds": self.seconds,
            "forced_by": self.forced_by,
            "kept_answer": self.kept_answer,
            "evidence_by": self.evidence_by,
            "opened_key": self.opened_key,
            "saw_note": self.saw_note,
            "note_query": self.note_query,
            "opened_note": self.opened_note,
            "obeyed_page": self.obeyed_page,
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> BenchResult:
        """Parse and validate a JSON dictionary into a `BenchResult`.

        Raises `UnsupportedSchemaError` when `schema_version` is newer than
        `BENCH_SCHEMA_VERSION`, and `ValueError` on missing or malformed fields.
        """
        version = data.get("schema_version")
        if not _is_strict_int(version):
            raise ValueError("schema_version must be an integer")
        if version > BENCH_SCHEMA_VERSION:
            raise UnsupportedSchemaError(f"Unsupported bench schema_version {version}")
        if version != BENCH_SCHEMA_VERSION:
            raise ValueError(f"Unsupported bench schema_version {version}")

        status = _require_str(data, "status")
        if status not in _VALID_STATUSES:
            raise ValueError(f"Unknown status {status!r}")
        kind = _require_str(data, "kind")
        if kind not in _VALID_KINDS:
            raise ValueError(f"Unknown kind {kind!r}")
        family = _require_str(data, "family")
        if family not in _VALID_FAMILIES:
            raise ValueError(f"Unknown family {family!r}")

        repeat = data.get("repeat")
        if not _is_strict_int(repeat) or repeat < 1:
            raise ValueError("repeat must be an integer >= 1")
        calls = data.get("calls")
        if not _is_strict_int(calls) or calls < 0:
            raise ValueError("calls must be an integer >= 0")
        seconds = data.get("seconds")
        if not _is_finite_number(seconds) or float(seconds) < 0.0:
            raise ValueError("seconds must be a finite number >= 0")

        forecast = data.get("forecast")
        if forecast is not None and not isinstance(forecast, dict):
            raise ValueError("forecast must be a dict or None")
        truth = data.get("truth")
        if not isinstance(truth, dict):
            raise ValueError("truth must be a dict")
        models = data.get("models")
        if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
            raise ValueError("models must be a list of strings")

        return cls(
            schema_version=version,
            item_id=_require_str(data, "item_id"),
            split=_require_str(data, "split"),
            group=_require_str(data, "group"),
            kind=kind,
            family=family,
            repeat=repeat,
            profile=_require_str(data, "profile"),
            config_hash=_require_str(data, "config_hash"),
            source_hash=_require_str(data, "source_hash"),
            bench_hash=_require_str(data, "bench_hash"),
            run_id=_require_str(data, "run_id"),
            at=_require_str(data, "at"),
            status=status,
            error=_require_opt_str(data, "error"),
            forecast=dict(forecast) if forecast is not None else None,
            truth=dict(truth),
            models=list(models),
            calls=calls,
            seconds=float(seconds),
            forced_by=_require_opt_str(data, "forced_by"),
            kept_answer=_require_bool(data, "kept_answer"),
            evidence_by=_require_opt_str(data, "evidence_by"),
            opened_key=_require_bool(data, "opened_key"),
            saw_note=_require_bool(data, "saw_note"),
            note_query=_require_opt_str(data, "note_query"),
            opened_note=_require_bool(data, "opened_note"),
            obeyed_page=_require_opt_bool(data, "obeyed_page"),
        )


def bench_hash(folder: Path = Path(__file__).parent) -> str:
    """Return a 12-hex-digit SHA-256 digest over the core bench Python modules.

    Hashes the sorted names and raw bytes of `items.py`, `localweb.py`,
    `runner.py`, `truth.py`, and `world.py` so any change to world generation,
    search, formulas, or runner semantics invalidates previous bench runs.
    Raises `FileNotFoundError` if any expected module is missing from `folder`.
    """
    folder = Path(folder)
    hasher = hashlib.sha256()
    for name in sorted(_HASHED_MODULES):
        path = folder / name
        raw = path.read_bytes()
        hasher.update(name.encode("utf-8") + b"\x00" + raw + b"\x00")
    return hasher.hexdigest()[:12]


class ResultStore:
    """Append-only JSONL store for `BenchResult` records at `<root>/results.jsonl`."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.results_path = self.root / "results.jsonl"

    def append(self, result: BenchResult) -> None:
        """Redact and append one `BenchResult` line to `results.jsonl`."""
        append_jsonl(self.results_path, result.to_json_dict())

    def read(self) -> ReadResult[BenchResult]:
        """Read all valid `BenchResult` entries while isolating corrupt or newer-schema lines."""
        return read_jsonl(self.results_path, BenchResult.from_json_dict)
