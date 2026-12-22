from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
import urllib.parse
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

from forecast_log.records import (
    SCHEMA_VERSION,
    ForecastRecord,
    LogEvent,
    UnsupportedSchemaError,
)

T = TypeVar("T")

_SECRET_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_CLIENT_ID")
_MIN_SECRET_LEN = 8


@dataclass(frozen=True)
class ReadResult(Generic[T]):
    records: list[T]
    corrupt_lines: list[int]
    unsupported_lines: list[int]


def _secret_replacements(environ: Mapping[str, str]) -> list[tuple[str, str]]:
    candidates: dict[str, str] = {}
    for name, value in sorted(environ.items()):
        if not name.endswith(_SECRET_SUFFIXES):
            continue
        if not isinstance(value, str) or len(value) < _MIN_SECRET_LEN:
            continue
        placeholder = f"[REDACTED:{name}]"
        variants = {
            value,
            urllib.parse.quote(value, safe=""),
            urllib.parse.quote_plus(value),
        }
        for variant in variants:
            if len(variant) >= _MIN_SECRET_LEN and variant not in candidates:
                candidates[variant] = placeholder
    return sorted(candidates.items(), key=lambda item: (-len(item[0]), item[1], item[0]))


def redact(text: str, environ: Mapping[str, str] = os.environ) -> str:
    """Replace values of secret environment variables (length >= 8) with [REDACTED:<NAME>]."""
    if not text:
        return text
    result = text
    for needle, placeholder in _secret_replacements(environ):
        if needle in result:
            result = result.replace(needle, placeholder)
    return result


def redact_json(obj: Any, environ: Mapping[str, str] = os.environ) -> Any:
    """Apply redact to every string value and key, recursively. Numbers are never touched."""
    replacements = _secret_replacements(environ)
    if not replacements:
        return obj

    def _redact_str(s: str) -> str:
        out = s
        for needle, placeholder in replacements:
            if needle in out:
                out = out.replace(needle, placeholder)
        return out

    def _walk(value: Any) -> Any:
        if isinstance(value, str):
            return _redact_str(value)
        if isinstance(value, dict):
            return {
                (_redact_str(k) if isinstance(k, str) else k): _walk(v) for k, v in value.items()
            }
        if isinstance(value, list):
            return [_walk(item) for item in value]
        if isinstance(value, tuple):
            return tuple(_walk(item) for item in value)
        return value

    return _walk(obj)


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    """Redact, serialize as one JSON line, and append atomically under an exclusive flock."""
    redacted = redact_json(obj)
    line = json.dumps(redacted, ensure_ascii=False, allow_nan=False) + "\n"
    line_bytes = line.encode("utf-8")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "a+b", buffering=0) as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            prefix = b""
            if size > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    prefix = b"\n"
            payload = prefix + line_bytes
            f.seek(0, os.SEEK_END)
            written = os.write(f.fileno(), payload)
            if written != len(payload):
                raise OSError(f"Short write to {path}: wrote {written} of {len(payload)} bytes")
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def read_jsonl(path: Path, parse: Callable[[dict[str, Any]], T]) -> ReadResult[T]:
    """Read a JSONL file, collecting valid records, corrupt line numbers, and unsupported schema lines."""
    path = Path(path)
    if not path.exists():
        return ReadResult(records=[], corrupt_lines=[], unsupported_lines=[])

    records: list[T] = []
    corrupt_lines: list[int] = []
    unsupported_lines: list[int] = []

    with open(path, "rb") as f:
        for lineno, raw_line in enumerate(f, start=1):
            if not raw_line.strip():
                continue
            try:
                text = raw_line.decode("utf-8")
                obj = json.loads(text)
            except (UnicodeDecodeError, json.JSONDecodeError):
                corrupt_lines.append(lineno)
                continue
            if not isinstance(obj, dict):
                corrupt_lines.append(lineno)
                continue
            version = obj.get("schema_version")
            if (
                isinstance(version, int)
                and not isinstance(version, bool)
                and version > SCHEMA_VERSION
            ):
                unsupported_lines.append(lineno)
                continue
            try:
                record = parse(obj)
            except UnsupportedSchemaError:
                unsupported_lines.append(lineno)
            except Exception:  # noqa: BLE001 - treat any malformed JSONL line as corrupt
                corrupt_lines.append(lineno)
            else:
                records.append(record)

    return ReadResult(
        records=records,
        corrupt_lines=corrupt_lines,
        unsupported_lines=unsupported_lines,
    )


class ForecastLogStore:
    def __init__(self, root: Path = Path("benchmarks/forecast_log")) -> None:
        self.root = Path(root)
        self.forecasts_path = self.root / "forecasts.jsonl"
        self.events_path = self.root / "events.jsonl"
        self.texts_dir = self.root / "texts"

    def append_forecast(self, record: ForecastRecord) -> None:
        append_jsonl(self.forecasts_path, record.to_json_dict())

    def append_event(self, event: LogEvent) -> None:
        append_jsonl(self.events_path, event.to_json_dict())

    def save_text(self, text: str) -> str:
        """Redact, write texts/<sha256>.txt if absent, return sha256 of stored UTF-8 text."""
        redacted = redact(text)
        data = redacted.encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        target = self.texts_dir / f"{digest}.txt"
        if target.exists():
            return digest

        self.texts_dir.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.texts_dir,
                prefix=f".{digest}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                written = tmp.write(data)
                if written != len(data):
                    raise OSError(
                        f"Short write to {tmp_path}: wrote {written} of {len(data)} bytes"
                    )
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                with suppress(OSError):
                    tmp_path.unlink()
        return digest

    def load_text(self, sha256: str) -> str:
        """Load archived text by sha256; raises FileNotFoundError when absent."""
        if not sha256 or Path(sha256).name != sha256:
            raise FileNotFoundError(f"Invalid text digest: {sha256!r}")
        target = self.texts_dir / f"{sha256}.txt"
        return target.read_text(encoding="utf-8")

    def read_forecasts(self) -> ReadResult[ForecastRecord]:
        return read_jsonl(self.forecasts_path, ForecastRecord.from_json_dict)

    def read_events(self) -> ReadResult[LogEvent]:
        return read_jsonl(self.events_path, LogEvent.from_json_dict)
