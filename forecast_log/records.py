"""Log record dataclasses, JSON serialization, and Metaculus payload checks.

Imported by `forecast_log.store`, `forecast_log.recorder`, `bot_runtime`,
`run_bot.py`, and `evaluation`. Defines the versioned schema written to
`forecasts.jsonl` and `events.jsonl` plus pure helpers that snapshot questions
and validate outgoing payloads against Metaculus rules.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from forecasting_tools.data_models.conditional_models import (
    ConditionalPrediction,
    PredictionAffirmed,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOptionList
from forecasting_tools.data_models.numeric_report import NumericDistribution
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    ConditionalQuestion,
    DateQuestion,
    DiscreteQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)

SCHEMA_VERSION: int = 1

_PAYLOAD_TOL = 1e-9
_MC_SUM_TOL = 1e-6


class UnsupportedSchemaError(ValueError):
    """Raised when reading a record whose `schema_version` is newer than `SCHEMA_VERSION`."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _format_utc_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    value = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    return value.isoformat()


def _extract_fields(
    cls: type[Any],
    data: Mapping[str, Any],
    *,
    converters: Mapping[str, Any] = (),
) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected mapping for {cls.__name__}, got {type(data).__name__}")
    kwargs: dict[str, Any] = {}
    conv_map = dict(converters)
    for field in dataclasses.fields(cls):
        if field.name in data:
            val = data[field.name]
            if field.name in conv_map:
                val = conv_map[field.name](val)
            kwargs[field.name] = val
        elif field.default is not dataclasses.MISSING:
            kwargs[field.name] = field.default
        elif field.default_factory is not dataclasses.MISSING:
            kwargs[field.name] = field.default_factory()
        else:
            raise KeyError(f"Missing required field '{field.name}' for {cls.__name__}")
    return kwargs


def _check_schema_version(data: Mapping[str, Any]) -> None:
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


@dataclass(frozen=True)
class ResearchEntry:
    """Outcome of one research call for a question (status, timing, and text hash)."""

    researcher: str
    status: str
    text_sha256: str | None
    chars: int
    seconds: float
    error: str | None

    def to_json_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> ResearchEntry:
        """Build a `ResearchEntry` from a JSON dict; raises `KeyError` or `ValueError`."""
        kwargs = _extract_fields(cls, data)
        if not isinstance(kwargs["researcher"], str) or not isinstance(kwargs["status"], str):
            raise ValueError("ResearchEntry requires string researcher and status")
        if not _is_strict_int(kwargs["chars"]):
            raise ValueError("ResearchEntry.chars must be an int")
        if not _is_finite_number(kwargs["seconds"]):
            raise ValueError("ResearchEntry.seconds must be a finite number")
        return cls(**kwargs)


@dataclass(frozen=True)
class LlmCall:
    """Telemetry for one LLM attempt, or one skipped call, inside a forecast.

    `cost_source` says how far `cost_usd` can be trusted: `reported`, `free`,
    `assumed_free`, `not_charged`, or `reserved` (the highest possible price of
    a paid call that reported no cost).
    """

    role: str
    member: int | None
    member_try: int | None
    model: str
    response_model: str | None
    provider: str | None
    link: int
    attempt: int
    started_at: str
    seconds: float
    outcome: str
    finish_reason: str | None
    http_status: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
    reply_sha256: str | None
    error: str | None
    cost_usd: float | None = None
    cost_source: str | None = None
    reasoning_tokens: int | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> LlmCall:
        """Build an `LlmCall` from a JSON dict; raises `KeyError` or `ValueError`."""
        kwargs = _extract_fields(cls, data)
        if not isinstance(kwargs["role"], str) or not isinstance(kwargs["model"], str):
            raise ValueError("LlmCall requires string role and model")
        if not _is_strict_int(kwargs["link"]) or not _is_strict_int(kwargs["attempt"]):
            raise ValueError("LlmCall.link and attempt must be ints")
        if not _is_finite_number(kwargs["seconds"]):
            raise ValueError("LlmCall.seconds must be a finite number")
        if not isinstance(kwargs["outcome"], str):
            raise ValueError("LlmCall.outcome must be a string")
        if kwargs["cost_usd"] is not None and not _is_finite_number(kwargs["cost_usd"]):
            raise ValueError("LlmCall.cost_usd must be a finite number or None")
        if kwargs["cost_source"] is not None and not isinstance(kwargs["cost_source"], str):
            raise ValueError("LlmCall.cost_source must be a string or None")
        if kwargs["reasoning_tokens"] is not None and not _is_strict_int(
            kwargs["reasoning_tokens"]
        ):
            raise ValueError("LlmCall.reasoning_tokens must be an int or None")
        return cls(**kwargs)


@dataclass(frozen=True)
class MemberEntry:
    """Outcome of one ensemble member's forecast (value, model, retries, and errors)."""

    status: str
    value: dict[str, Any] | None
    research_sha256: str | None
    reasoning_sha256: str | None
    seconds: float
    error_stage: str | None
    error: str | None
    member: int | None = None
    model: str | None = None
    link: int | None = None
    tries: int | None = None
    earlier_errors: list[str] | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> MemberEntry:
        """Build a `MemberEntry` from a JSON dict; raises `KeyError` or `ValueError`."""
        kwargs = _extract_fields(cls, data)
        if not isinstance(kwargs["status"], str):
            raise ValueError("MemberEntry.status must be a string")
        if not _is_finite_number(kwargs["seconds"]):
            raise ValueError("MemberEntry.seconds must be a finite number")
        return cls(**kwargs)


@dataclass(frozen=True)
class ForecastRecord:
    """Complete append-only log record for one attempted question forecast.

    Written as one JSON line in `forecasts.jsonl` whether the forecast
    succeeded, failed, or ran in dry-run mode. Holds the question snapshot,
    research/member/LLM traces, outgoing payload, and submission status.
    """

    schema_version: int
    record_id: str
    run_id: str
    variant: str
    account: str
    config_hash: str
    source_hash: str | None
    question_id: int
    post_id: int | None
    question_type: str
    question: dict[str, Any]
    already_forecasted: bool | None
    started_at: str
    predicted_at: str | None
    finished_at: str
    status: str
    error: str | None
    research: list[ResearchEntry]
    members: list[MemberEntry]
    members_configured: int
    members_used: int
    aggregation: str | None
    payload: dict[str, Any] | None
    payload_problems: list[str] | None
    publish: bool
    submit_status: str
    submitted_at: str | None
    submit_error: str | None
    comment_status: str
    cost_usd: float | None
    llm_calls: list[LlmCall] | None

    def to_json_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> ForecastRecord:
        """Parse and validate a `ForecastRecord` from a JSON dict.

        Ignores unknown future keys on supported schema versions. Raises
        `UnsupportedSchemaError` for newer versions, `KeyError` for missing
        required fields, or `ValueError` for invalid types.
        """
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for ForecastRecord, got {type(data).__name__}")
        _check_schema_version(data)

        def _parse_research(items: Any) -> list[ResearchEntry]:
            if not isinstance(items, list):
                raise ValueError("ForecastRecord.research must be a list")
            return [ResearchEntry.from_json_dict(item) for item in items]

        def _parse_members(items: Any) -> list[MemberEntry]:
            if not isinstance(items, list):
                raise ValueError("ForecastRecord.members must be a list")
            return [MemberEntry.from_json_dict(item) for item in items]

        def _parse_llm_calls(items: Any) -> list[LlmCall] | None:
            if items is None:
                return None
            if not isinstance(items, list):
                raise ValueError("ForecastRecord.llm_calls must be a list or None")
            return [LlmCall.from_json_dict(item) for item in items]

        kwargs = _extract_fields(
            cls,
            data,
            converters={
                "research": _parse_research,
                "members": _parse_members,
                "llm_calls": _parse_llm_calls,
            },
        )
        if not _is_strict_int(kwargs["question_id"]):
            raise ValueError("ForecastRecord.question_id must be an int")
        if not isinstance(kwargs["question"], dict):
            raise ValueError("ForecastRecord.question must be a dict")
        if not isinstance(kwargs["publish"], bool):
            raise ValueError("ForecastRecord.publish must be a bool")
        return cls(**kwargs)


@dataclass(frozen=True)
class LogEvent:
    """Lifecycle event written to `events.jsonl` (run start/finish, fetch, or submit)."""

    schema_version: int
    event: str
    run_id: str
    at: str
    question_id: int | None
    data: dict[str, Any]

    def to_json_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> LogEvent:
        """Parse a `LogEvent` from a JSON dict; raises `UnsupportedSchemaError`, `KeyError`, or `ValueError`."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for LogEvent, got {type(data).__name__}")
        _check_schema_version(data)
        kwargs = _extract_fields(cls, data)
        if not isinstance(kwargs["event"], str) or not isinstance(kwargs["run_id"], str):
            raise ValueError("LogEvent.event and run_id must be strings")
        if not isinstance(kwargs["data"], dict):
            raise ValueError("LogEvent.data must be a dict")
        return cls(**kwargs)


def question_snapshot(question: MetaculusQuestion) -> dict[str, Any]:
    """Extract a whitelisted, JSON-safe snapshot of `question` for logging and scoring.

    Never copies `api_json` or `previous_forecasts` so logs stay compact and
    avoid unredacted extras. Returns a dict with common metadata plus type-
    specific fields (multiple-choice options or numeric/date bounds).
    """
    snapshot: dict[str, Any] = {
        "title": question.question_text,
        "resolution_criteria": question.resolution_criteria,
        "fine_print": question.fine_print,
        "background": question.background_info,
        "page_url": question.page_url,
        "tournament_slugs": list(question.tournament_slugs),
        "default_project_id": question.default_project_id,
        "group_option": question.group_question_option,
        "group_question_ids": (
            list(question.question_ids_of_group)
            if question.question_ids_of_group is not None
            else None
        ),
        "question_weight": question.question_weight,
        "open_time": _format_utc_iso(question.open_time),
        "close_time": _format_utc_iso(question.close_time),
        "cp_reveal_time": _format_utc_iso(question.cp_reveal_time),
        "scheduled_resolution_time": _format_utc_iso(question.scheduled_resolution_time),
        "unit": question.unit_of_measure,
    }

    if isinstance(question, MultipleChoiceQuestion):
        snapshot["options"] = list(question.options)
    elif isinstance(question, NumericQuestion):
        snapshot["lower_bound"] = float(question.lower_bound)
        snapshot["upper_bound"] = float(question.upper_bound)
        snapshot["open_lower_bound"] = bool(question.open_lower_bound)
        snapshot["open_upper_bound"] = bool(question.open_upper_bound)
        snapshot["zero_point"] = question.zero_point
        snapshot["cdf_size"] = question.cdf_size
        snapshot["nominal_lower_bound"] = question.nominal_lower_bound
        snapshot["nominal_upper_bound"] = question.nominal_upper_bound
    elif isinstance(question, DateQuestion):
        snapshot["lower_bound"] = float(question.lower_bound.timestamp())
        snapshot["upper_bound"] = float(question.upper_bound.timestamp())
        snapshot["open_lower_bound"] = bool(question.open_lower_bound)
        snapshot["open_upper_bound"] = bool(question.open_upper_bound)
        snapshot["zero_point"] = question.zero_point
        snapshot["cdf_size"] = question.cdf_size

    return snapshot


def prediction_to_payload(prediction: Any, question: MetaculusQuestion) -> dict[str, Any] | None:
    """Convert `prediction` into the exact JSON payload Metaculus expects.

    Matches what `forecasting_tools` posts for binary, multiple-choice,
    numeric, discrete, and date questions. Returns None for conditional
    questions (whose sub-questions post separately). Raises `TypeError` when
    the prediction or question type is unsupported or mismatched.
    """
    if isinstance(question, ConditionalQuestion) or isinstance(prediction, ConditionalPrediction):
        return None

    if isinstance(question, BinaryQuestion):
        return {"probability_yes": float(prediction)}

    if isinstance(question, MultipleChoiceQuestion):
        if not isinstance(prediction, PredictedOptionList):
            raise TypeError(
                f"Expected PredictedOptionList for MultipleChoiceQuestion, got {type(prediction).__name__}"
            )
        return {
            "probability_yes_per_category": {
                option.option_name: float(option.probability)
                for option in prediction.predicted_options
            }
        }

    if isinstance(question, (NumericQuestion, DiscreteQuestion, DateQuestion)):
        if not isinstance(prediction, NumericDistribution):
            raise TypeError(
                f"Expected NumericDistribution for {type(question).__name__}, got {type(prediction).__name__}"
            )
        dist = prediction
        if dist.cdf_size is None:
            dist = NumericDistribution.from_question(dist.declared_percentiles, question)
        cdf_probabilities = [float(p.percentile) for p in dist.get_cdf()]
        return {"continuous_cdf": cdf_probabilities}

    raise TypeError(f"Unsupported question type: {type(question).__name__}")


def member_value(prediction: Any) -> dict[str, Any] | None:
    """Convert one ensemble member's prediction into a compact JSON-safe dict.

    Returns None for conditional predictions and raises `TypeError` on
    unsupported prediction types.
    """
    if isinstance(prediction, (ConditionalPrediction, PredictionAffirmed)):
        return None
    if isinstance(prediction, (int, float)) and not isinstance(prediction, bool):
        return {"probability_yes": float(prediction)}
    if isinstance(prediction, PredictedOptionList):
        return {
            "options": {
                option.option_name: float(option.probability)
                for option in prediction.predicted_options
            }
        }
    if isinstance(prediction, NumericDistribution):
        percentiles: list[list[float]] = []
        for p in prediction.declared_percentiles:
            raw_val = p.value
            val = float(raw_val.timestamp()) if isinstance(raw_val, datetime) else float(raw_val)
            percentiles.append([float(p.percentile), val])
        return {"percentiles": percentiles}
    raise TypeError(f"Unsupported member prediction type: {type(prediction).__name__}")


def payload_problems(payload: dict[str, Any], question: dict[str, Any]) -> list[str]:
    """Validate a forecast payload against Metaculus API rules and return any problems.

    Checks binary bounds (`[0.001, 0.999]`), multiple-choice option sets and
    sum-to-1, and continuous CDF length, endpoint rules, and min/max step size.
    Returns an empty list when valid; never raises or blocks submission itself.
    """
    problems: list[str] = []
    if not isinstance(payload, dict):
        return ["payload must be a dict"]

    if "probability_yes" in payload:
        val = payload["probability_yes"]
        if not _is_finite_number(val):
            problems.append(f"probability_yes is not a finite number: {val!r}")
        elif val < 0.001 - _PAYLOAD_TOL or val > 0.999 + _PAYLOAD_TOL:
            problems.append(f"probability_yes {val} is outside [0.001, 0.999]")
        return problems

    if "probability_yes_per_category" in payload:
        probs = payload["probability_yes_per_category"]
        if not isinstance(probs, dict):
            problems.append("probability_yes_per_category must be a dict")
            return problems
        expected_options = question.get("options")
        if expected_options is not None and set(probs.keys()) != set(expected_options):
            problems.append(
                f"multiple choice options {sorted(probs.keys())} do not match question options {sorted(expected_options)}"
            )
        all_finite = True
        for name, val in probs.items():
            if not _is_finite_number(val):
                problems.append(f"option {name!r} probability is not a finite number: {val!r}")
                all_finite = False
            elif val < 0.001 - _PAYLOAD_TOL or val > 0.999 + _PAYLOAD_TOL:
                problems.append(f"option {name!r} probability {val} is outside [0.001, 0.999]")
        if all_finite:
            total = sum(float(v) for v in probs.values())
            if abs(total - 1.0) > _MC_SUM_TOL:
                problems.append(f"multiple choice probabilities sum to {total}, expected 1.0")
        return problems

    if "continuous_cdf" in payload:
        cdf = payload["continuous_cdf"]
        if not isinstance(cdf, list):
            problems.append("continuous_cdf must be a list")
            return problems
        raw_cdf_size = question.get("cdf_size")
        cdf_size = 201 if raw_cdf_size is None else raw_cdf_size
        if not _is_strict_int(cdf_size) or cdf_size < 2:
            problems.append(f"invalid cdf_size in question snapshot: {cdf_size!r}")
            return problems
        n_steps = cdf_size - 1
        if len(cdf) != n_steps + 1:
            problems.append(f"continuous_cdf has length {len(cdf)}, expected {n_steps + 1}")
        non_finite = [i for i, v in enumerate(cdf) if not _is_finite_number(v)]
        if non_finite:
            problems.append(
                f"continuous_cdf has {len(non_finite)} non-finite value(s) (first at index {non_finite[0]})"
            )
            return problems
        if not cdf:
            return problems

        values = [float(v) for v in cdf]
        open_lower = question.get("open_lower_bound")
        open_upper = question.get("open_upper_bound")
        if open_lower is False:
            if abs(values[0] - 0.0) > _PAYLOAD_TOL:
                problems.append(f"closed lower bound requires cdf[0] == 0.0, got {values[0]}")
        elif open_lower is True and values[0] < 0.001 - _PAYLOAD_TOL:
            problems.append(f"open lower bound requires cdf[0] >= 0.001, got {values[0]}")

        if open_upper is False:
            if abs(values[-1] - 1.0) > _PAYLOAD_TOL:
                problems.append(f"closed upper bound requires cdf[-1] == 1.0, got {values[-1]}")
        elif open_upper is True and values[-1] > 0.999 + _PAYLOAD_TOL:
            problems.append(f"open upper bound requires cdf[-1] <= 0.999, got {values[-1]}")

        min_step = 0.01 / n_steps
        max_step = 0.2 * 200.0 / n_steps
        too_small: list[tuple[int, float]] = []
        too_large: list[tuple[int, float]] = []
        for idx in range(len(values) - 1):
            step = values[idx + 1] - values[idx]
            if step < min_step - _PAYLOAD_TOL:
                too_small.append((idx, step))
            if step > max_step + _PAYLOAD_TOL:
                too_large.append((idx, step))
        if too_small:
            idx, step = min(too_small, key=lambda item: item[1])
            problems.append(
                f"{len(too_small)} cdf step(s) below minimum {min_step:.6g} (worst at index {idx}: {step:.6g})"
            )
        if too_large:
            idx, step = max(too_large, key=lambda item: item[1])
            problems.append(
                f"{len(too_large)} cdf step(s) above maximum {max_step:.6g} (worst at index {idx}: {step:.6g})"
            )
        return problems

    problems.append("unknown payload shape")
    return problems


def config_hash(config: dict[str, Any]) -> str:
    """Return the first 12 hex digits of SHA-256 over canonical sorted JSON."""
    serialized = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:12]


def degraded_reasons(record: ForecastRecord) -> list[str]:
    """Return ordered degradation flags for `record`, or an empty list when healthy.

    Flags are `fallback_model`, `research_error`, `missing_members`, and
    `budget_exhausted` (a money cap stopped at least one call).
    """
    reasons: list[str] = []
    if any(m.status == "ok" and m.link is not None and m.link > 0 for m in record.members):
        reasons.append("fallback_model")
    if any(r.status == "error" for r in record.research):
        reasons.append("research_error")
    if record.members_used < record.members_configured:
        reasons.append("missing_members")
    if any(c.outcome == "skipped_budget" for c in record.llm_calls or ()):
        reasons.append("budget_exhausted")
    return reasons
