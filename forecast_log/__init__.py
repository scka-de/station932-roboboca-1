"""Structured, append-only forecast logging package.

Imported by `bot_runtime`, `run_bot.py`, and `evaluation`. Re-exports record
dataclasses and payload validators (`records.py`), redacted JSONL and text
storage (`store.py`), and bot/client/LLM recording hooks (`recorder.py`).
"""

from forecast_log.checks import (
    RunCounts,
    describe_checks,
    describe_run,
    evidence_status,
)
from forecast_log.display import (
    RunTotals,
    clean_for_terminal,
    describe_forecast,
    describe_reasoning,
    fit_lines,
    run_totals,
    wrap_line,
)
from forecast_log.recorder import (
    ForecastLogMixin,
    RecordingLlm,
    RecordingMetaculusClient,
    current_question,
    note_held,
    note_member_retry,
    read_already_forecasted,
    record_event,
    record_llm_call,
)
from forecast_log.records import (
    SCHEMA_VERSION,
    ForecastRecord,
    LlmCall,
    LogEvent,
    MemberEntry,
    ResearchEntry,
    UnsupportedSchemaError,
    config_hash,
    degraded_reasons,
    member_value,
    payload_problems,
    prediction_to_payload,
    question_snapshot,
)
from forecast_log.releases import (
    Postponed,
    ReleaseHistory,
    read_release_history,
)
from forecast_log.store import (
    ForecastLogStore,
    ReadResult,
    append_jsonl,
    read_jsonl,
    redact,
    redact_json,
)

__all__ = [
    "SCHEMA_VERSION",
    "ForecastLogMixin",
    "ForecastLogStore",
    "ForecastRecord",
    "LlmCall",
    "LogEvent",
    "MemberEntry",
    "Postponed",
    "ReadResult",
    "RecordingLlm",
    "RecordingMetaculusClient",
    "ReleaseHistory",
    "ResearchEntry",
    "RunCounts",
    "RunTotals",
    "UnsupportedSchemaError",
    "append_jsonl",
    "clean_for_terminal",
    "config_hash",
    "current_question",
    "degraded_reasons",
    "describe_checks",
    "describe_forecast",
    "describe_reasoning",
    "describe_run",
    "evidence_status",
    "fit_lines",
    "member_value",
    "note_held",
    "note_member_retry",
    "payload_problems",
    "prediction_to_payload",
    "question_snapshot",
    "read_already_forecasted",
    "read_jsonl",
    "read_release_history",
    "record_event",
    "record_llm_call",
    "redact",
    "redact_json",
    "run_totals",
    "wrap_line",
]
