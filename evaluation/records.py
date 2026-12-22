"""Resolution log record dataclass and UTC timestamp parsing helpers.

Imported by `evaluation.resolutions`, `evaluation.scores`,
`evaluation.report`, and `evaluation.__main__`. Defines the versioned
`ResolutionRecord` schema stored in `resolutions.jsonl`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from forecast_log.records import UnsupportedSchemaError

SCHEMA_VERSION: int = 1


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_utc_datetime(value: str | datetime | None) -> datetime | None:
    """Parse an ISO-8601 string or `datetime` into a UTC-aware `datetime`, or None.

    Accepts trailing `"Z"` and treats naive datetimes as UTC. Returns None for
    None or blank strings. Raises `ValueError` on invalid strings or other types.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
    else:
        raise ValueError(f"Expected ISO-8601 string or datetime, got {type(value).__name__}")
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def format_utc_iso(value: str | datetime | None) -> str | None:
    """Normalize a timestamp string or `datetime` into a UTC ISO-8601 string, or None.

    Raises `ValueError` if `value` cannot be parsed by `parse_utc_datetime`.
    """
    dt = parse_utc_datetime(value)
    return dt.isoformat() if dt is not None else None


@dataclass(frozen=True)
class ResolutionRecord:
    """Snapshot of one Metaculus question's resolution and official score data.

    Appended to `resolutions.jsonl` per `(question_id, account)` each time
    `fetch_resolutions` checks a post; later entries supersede earlier ones.
    """

    schema_version: int
    question_id: int
    post_id: int
    account: str
    status: str
    resolution: str | None
    range_lower: float | None
    range_upper: float | None
    actual_close_time: str | None
    spot_scoring_time: str | None
    cp_reveal_time: str | None
    resolved_at: str | None
    score_data: dict[str, Any]
    pulled_at: str

    def to_json_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> ResolutionRecord:
        """Parse and validate a `ResolutionRecord` from a JSON dict.

        Ignores unknown future keys on supported schema versions. Raises
        `UnsupportedSchemaError` for newer versions, `KeyError` for missing
        required fields, or `ValueError` for invalid types.
        """
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for ResolutionRecord, got {type(data).__name__}")
        if "schema_version" not in data:
            raise KeyError("Missing required field 'schema_version'")
        version = data["schema_version"]
        if not _is_strict_int(version):
            raise ValueError(f"Invalid schema_version: {version!r}")
        if version > SCHEMA_VERSION:
            raise UnsupportedSchemaError(
                f"Unsupported schema_version {version} (max supported is {SCHEMA_VERSION})"
            )
        if version < 1:
            raise ValueError(f"Invalid schema_version: {version!r}")

        kwargs: dict[str, Any] = {}
        for field in dataclasses.fields(cls):
            if field.name in data:
                kwargs[field.name] = data[field.name]
            elif field.default is not dataclasses.MISSING:
                kwargs[field.name] = field.default
            elif field.default_factory is not dataclasses.MISSING:
                kwargs[field.name] = field.default_factory()
            else:
                raise KeyError(f"Missing required field '{field.name}' for ResolutionRecord")

        if not _is_strict_int(kwargs["question_id"]):
            raise ValueError("ResolutionRecord.question_id must be an int")
        if not _is_strict_int(kwargs["post_id"]):
            raise ValueError("ResolutionRecord.post_id must be an int")
        if not isinstance(kwargs["account"], str) or not kwargs["account"]:
            raise ValueError("ResolutionRecord.account must be a non-empty string")
        if not isinstance(kwargs["status"], str) or not kwargs["status"]:
            raise ValueError("ResolutionRecord.status must be a non-empty string")
        if not isinstance(kwargs["score_data"], dict):
            raise ValueError("ResolutionRecord.score_data must be a dict")
        if not isinstance(kwargs["pulled_at"], str) or not kwargs["pulled_at"]:
            raise ValueError("ResolutionRecord.pulled_at must be a non-empty string")
        return cls(**kwargs)
