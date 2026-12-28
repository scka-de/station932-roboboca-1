"""Bot, Metaculus client, and LLM hooks that record forecasts without breaking runs.

Used by `bot_runtime.bot` (via `ForecastLogMixin`, `RecordingMetaculusClient`,
and `RecordingLlm`). Any error inside logging is caught, counted in
`log_failures`, and written to `logger.error` so logging never aborts a
forecast.

Async context and scopes:
    Ensemble members (and potentially multiple questions) run concurrently as
    `async` coroutines on one event loop. Instead of passing a logger through
    third-party framework methods, this module keeps four `ContextVar` scopes
    that travel automatically with each `asyncio` task:
    - `_current_tournament`: links `forecast_on_tournament` and `forecast_questions`.
    - `_current_run`: counts ok, failed, and cancelled records for one run.
    - `_current_question_capture`: collects research, members, LLM calls, and
      submissions for the active question.
    - `_current_member_capture`: isolates raw replies and retry state for one
      ensemble member so concurrent sibling members never collide.

    Every scope is set on entry and restored with `.reset(token)` in `finally`.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib.metadata
import inspect
import json
import logging
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, overload

from forecasting_tools.ai_models.general_llm import GeneralLlm
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (
    MonetaryCostManager,
)
from forecasting_tools.data_models.forecast_report import (
    ForecastReport,
    ReasonedPrediction,
)
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    ConditionalQuestion,
    DateQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from forecast_log.records import (
    SCHEMA_VERSION,
    ForecastRecord,
    LlmCall,
    LogEvent,
    MemberEntry,
    ResearchEntry,
    config_hash,
    member_value,
    payload_problems,
    prediction_to_payload,
    question_snapshot,
)
from forecast_log.store import ForecastLogStore, redact, redact_json

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"[a-z0-9-]+")
_MAX_ERROR_CHARS = 2000
_MAX_CALL_ERROR_CHARS = 500


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _format_error(exc: BaseException, *, max_chars: int = _MAX_ERROR_CHARS) -> str:
    text = redact(f"{type(exc).__name__}: {exc}")
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def _truncate_redacted(text: str | None, max_chars: int) -> str | None:
    if text is None:
        return None
    cleaned = redact(text)
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3] + "..."
    return cleaned


def _get_library_version() -> str | None:
    try:
        return importlib.metadata.version("forecasting-tools")
    except Exception:
        return None


def _run_git(args: list[str], cwd: Path, *, strip: bool = True) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() if strip else completed.stdout


def read_already_forecasted(question: MetaculusQuestion) -> bool | None:
    """Return whether the account already forecasted `question`, or None if unreadable.

    Checks `api_json["question"]["my_forecasts"]["history"]` first (the raw API
    source of truth) and logs a warning before returning None if that structure
    is missing or malformed. Called by `ForecastLogMixin` and `MemberGuardMixin`.
    """
    api_json = question.api_json
    if isinstance(api_json, dict) and api_json:
        q_json = api_json.get("question")
        if isinstance(q_json, dict) and "my_forecasts" in q_json:
            my_forecasts = q_json["my_forecasts"]
            if isinstance(my_forecasts, dict) and "history" in my_forecasts:
                history = my_forecasts["history"]
                if isinstance(history, list):
                    return len(history) > 0
        logger.warning(
            "my_forecasts is unreadable in api_json for question_id=%s; "
            "recording already_forecasted as null",
            question.id_of_question,
        )
        return None
    if question.already_forecasted is None:
        logger.warning(
            "already_forecasted is unknown for question_id=%s",
            question.id_of_question,
        )
        return None
    return bool(question.already_forecasted)


def _aggregation_label(
    question: MetaculusQuestion,
    used: int,
    configured: int,
) -> str | None:
    if isinstance(question, ConditionalQuestion):
        return None
    if isinstance(question, BinaryQuestion):
        method = "median"
    elif isinstance(question, MultipleChoiceQuestion):
        method = "mean"
    elif isinstance(question, (NumericQuestion, DateQuestion)):
        method = "cdf_median"
    else:
        return None
    if used == configured:
        return f"{method}({used})"
    return f"{method}({used} of {configured})"


@dataclass
class _TournamentContext:
    run_id: str
    tournament_id: int | str


@dataclass
class _RunContext:
    run_id: str
    config_hash: str
    source_hash: str | None
    log_failures_start: int
    emit_event: Callable[[LogEvent], bool] | None = None
    record_failure: Callable[..., None] | None = None
    ok: int = 0
    failed: int = 0
    cancelled: int = 0


@dataclass
class _QuestionCapture:
    run_id: str
    question: MetaculusQuestion
    emit_event: Callable[[LogEvent], bool]
    record_failure: Callable[..., None]
    save_text_fn: Callable[[str], str | None]
    research: list[ResearchEntry] = field(default_factory=list)
    members: list[MemberEntry] = field(default_factory=list)
    llm_calls: list[LlmCall] = field(default_factory=list)
    next_member_index: int = 0
    aggregated_prediction: Any = None
    aggregated_count: int = 0
    predicted_at: str | None = None
    submit_attempted: bool = False
    submit_failed: bool = False
    submit_error: str | None = None
    submitted_at: str | None = None
    held_status: str | None = None
    posted_payloads: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    submitted_question_ids: list[int] = field(default_factory=list)
    comment_attempted: bool = False
    comment_succeeded: bool = False
    comment_failed: bool = False
    comment_error: str | None = None


@dataclass
class _MemberCapture:
    default_llm: Any
    save_text_fn: Callable[[str], str | None]
    record_failure: Callable[..., None]
    member_index: int = 0
    member_try: int = 1
    earlier_errors: list[str] = field(default_factory=list)
    last_ok_default_model: str | None = None
    last_ok_default_link: int | None = None
    got_llm_reply: bool = False
    last_reply: str | None = None
    last_reply_sha256: str | None = None


_current_tournament: ContextVar[_TournamentContext | None] = ContextVar(
    "_current_tournament", default=None
)
_current_run: ContextVar[_RunContext | None] = ContextVar("_current_run", default=None)
_current_question_capture: ContextVar[_QuestionCapture | None] = ContextVar(
    "_current_question_capture", default=None
)
_current_member_capture: ContextVar[_MemberCapture | None] = ContextVar(
    "_current_member_capture", default=None
)


def current_question() -> MetaculusQuestion | None:
    """Return the `MetaculusQuestion` in the active `_current_question_capture` ContextVar, or None."""
    capture = _current_question_capture.get()
    return capture.question if capture is not None else None


def record_llm_call(call: LlmCall, reply_text: str | None = None) -> None:
    """Append an `LlmCall` to the active question capture, filling member context from ContextVars.

    Called by `bot_runtime.resilient_llm` after every model attempt or skip.
    Archives `reply_text` by SHA-256 when provided and records the last
    successful `default` model/link on the active member capture. Swallows and
    logs any internal logging error so forecasting is never interrupted.
    """
    q_capture = _current_question_capture.get()
    if q_capture is None:
        return
    try:
        reply_sha = call.reply_sha256
        if reply_sha is None and reply_text:
            reply_sha = q_capture.save_text_fn(reply_text)

        m_capture = _current_member_capture.get()
        member_idx = call.member
        member_try = call.member_try
        if m_capture is not None:
            if member_idx is None:
                member_idx = m_capture.member_index
            if member_try is None:
                member_try = m_capture.member_try
            if call.role == "default" and call.outcome == "ok":
                m_capture.last_ok_default_model = call.model
                m_capture.last_ok_default_link = call.link

        cleaned_error = _truncate_redacted(call.error, _MAX_CALL_ERROR_CHARS)
        entry = replace(
            call,
            member=member_idx,
            member_try=member_try,
            reply_sha256=reply_sha,
            error=cleaned_error,
        )
        q_capture.llm_calls.append(entry)
    except Exception as exc:
        q_capture.record_failure(
            run_id=q_capture.run_id,
            question_id=q_capture.question.id_of_question,
            submit_status=None,
            payload=None,
            error=exc,
        )


def note_held(status: str) -> None:
    """Mark the active question as `postponed` or `withheld` in `_current_question_capture`.

    Raises `ValueError` for any value other than `"postponed"` or `"withheld"`.
    Does nothing when no question capture is active.
    """
    if status not in ("postponed", "withheld"):
        raise ValueError(f"status must be 'postponed' or 'withheld', got {status!r}")
    q_capture = _current_question_capture.get()
    if q_capture is not None:
        q_capture.held_status = status


def record_event(event: str, data: Mapping[str, Any]) -> bool:
    """Append a `LogEvent` to `events.jsonl` using the active question or run ContextVar.

    Called by runtime guards to record events without threading the log store
    through LLM layers. Returns True only if the event was written; returns
    False without an active capture or run, or after a write error.
    """
    q_capture = _current_question_capture.get()
    if q_capture is not None:
        try:
            return bool(
                q_capture.emit_event(
                    LogEvent(
                        schema_version=SCHEMA_VERSION,
                        event=event,
                        run_id=q_capture.run_id,
                        at=_utc_now_iso(),
                        question_id=q_capture.question.id_of_question,
                        data=dict(data),
                    )
                )
            )
        except Exception as exc:
            q_capture.record_failure(
                run_id=q_capture.run_id,
                question_id=q_capture.question.id_of_question,
                submit_status=None,
                payload=None,
                error=exc,
            )
            return False

    run_ctx = _current_run.get()
    if run_ctx is not None and run_ctx.emit_event is not None:
        try:
            return bool(
                run_ctx.emit_event(
                    LogEvent(
                        schema_version=SCHEMA_VERSION,
                        event=event,
                        run_id=run_ctx.run_id,
                        at=_utc_now_iso(),
                        question_id=None,
                        data=dict(data),
                    )
                )
            )
        except Exception as exc:
            if run_ctx.record_failure is not None:
                run_ctx.record_failure(
                    run_id=run_ctx.run_id,
                    question_id=None,
                    submit_status=None,
                    payload=None,
                    error=exc,
                )
            return False

    return False


def note_member_retry(error: BaseException) -> None:
    """Record a failed try on the active member capture and prepare for the next retry.

    Called by `MemberGuardMixin._make_prediction` before retrying an ensemble
    member. Reads `_current_member_capture` (`ContextVar`), saves the redacted
    error, increments `member_try`, and resets per-try reply flags.
    """
    m_capture = _current_member_capture.get()
    if m_capture is None:
        return
    try:
        m_capture.earlier_errors.append(_format_error(error))
        m_capture.member_try += 1
        m_capture.got_llm_reply = False
        m_capture.last_reply = None
        m_capture.last_reply_sha256 = None
    except Exception as exc:
        q_capture = _current_question_capture.get()
        m_capture.record_failure(
            run_id=q_capture.run_id if q_capture is not None else None,
            question_id=q_capture.question.id_of_question if q_capture is not None else None,
            submit_status=None,
            payload=None,
            error=exc,
        )


class RecordingMetaculusClient(MetaculusClient):
    """`MetaculusClient` subclass that records forecast and comment posts in the active capture.

    Reads `_current_question_capture` (`ContextVar`) so submission payloads,
    timestamps, and `submit_started`/`submit_succeeded` events are attached to
    the exact question being forecast without altering client signatures.
    """

    def _post_question_prediction(self, question_id: int, forecast_payload: dict) -> None:
        """Record the outgoing payload and submit events around Metaculus submission.

        Logs `submit_started` before calling `super()`, logs `submit_succeeded`
        on success, or records `submit_error` and re-raises on any failure.
        """
        capture = _current_question_capture.get()
        if capture is None:
            super()._post_question_prediction(question_id, forecast_payload)
            return

        payload_copy: Any = forecast_payload
        try:
            payload_copy = copy.deepcopy(forecast_payload)
        except Exception as exc:
            capture.record_failure(
                run_id=capture.run_id,
                question_id=question_id,
                submit_status=None,
                payload=forecast_payload,
                error=exc,
            )
        capture.submit_attempted = True
        capture.posted_payloads.append((question_id, payload_copy))
        try:
            capture.emit_event(
                LogEvent(
                    schema_version=SCHEMA_VERSION,
                    event="submit_started",
                    run_id=capture.run_id,
                    at=_utc_now_iso(),
                    question_id=question_id,
                    data={"payload": payload_copy},
                )
            )
        except Exception as exc:
            capture.record_failure(
                run_id=capture.run_id,
                question_id=question_id,
                submit_status=None,
                payload=payload_copy,
                error=exc,
            )
        try:
            super()._post_question_prediction(question_id, forecast_payload)
        except BaseException as exc:
            capture.submit_failed = True
            try:
                capture.submit_error = _format_error(exc)
            except Exception as log_exc:
                capture.record_failure(
                    run_id=capture.run_id,
                    question_id=question_id,
                    submit_status="failed",
                    payload=payload_copy,
                    error=log_exc,
                )
            raise
        else:
            capture.submitted_at = _utc_now_iso()
            capture.submitted_question_ids.append(question_id)
            try:
                capture.emit_event(
                    LogEvent(
                        schema_version=SCHEMA_VERSION,
                        event="submit_succeeded",
                        run_id=capture.run_id,
                        at=_utc_now_iso(),
                        question_id=question_id,
                        data={},
                    )
                )
            except Exception as exc:
                capture.record_failure(
                    run_id=capture.run_id,
                    question_id=question_id,
                    submit_status="submitted",
                    payload=payload_copy,
                    error=exc,
                )

    def post_question_comment(
        self,
        post_id: int,
        comment_text: str,
        is_private: bool = True,
        included_forecast: bool = True,
    ) -> None:
        """Record whether posting the rationale comment succeeded or failed, then re-raise errors."""
        capture = _current_question_capture.get()
        if capture is None:
            super().post_question_comment(
                post_id,
                comment_text,
                is_private=is_private,
                included_forecast=included_forecast,
            )
            return

        capture.comment_attempted = True
        try:
            super().post_question_comment(
                post_id,
                comment_text,
                is_private=is_private,
                included_forecast=included_forecast,
            )
        except BaseException as exc:
            capture.comment_failed = True
            try:
                capture.comment_error = _format_error(exc)
            except Exception as log_exc:
                capture.record_failure(
                    run_id=capture.run_id,
                    question_id=capture.question.id_of_question,
                    submit_status=None,
                    payload=None,
                    error=log_exc,
                )
            raise
        else:
            capture.comment_succeeded = True


class RecordingLlm(GeneralLlm):
    """`GeneralLlm` subclass that archives raw replies into the active member capture.

    Exists so that if downstream JSON/number parsing fails after the model has
    already answered, the forecast log still preserves the raw reply text and
    knows the failure happened in the `after_llm` stage.
    """

    async def invoke(self, prompt: Any, system_prompt: str | None = None) -> str:
        """Call the underlying LLM asynchronously and save the reply into `_current_member_capture`."""
        reply = await super().invoke(prompt, system_prompt=system_prompt)
        capture = _current_member_capture.get()
        if capture is not None and (capture.default_llm is None or self is capture.default_llm):
            capture.got_llm_reply = True
            capture.last_reply = reply
            try:
                capture.last_reply_sha256 = capture.save_text_fn(reply)
            except Exception as exc:
                capture.last_reply_sha256 = None
                capture.record_failure(
                    run_id=None,
                    question_id=None,
                    submit_status=None,
                    payload=None,
                    error=exc,
                )
        return reply


class ForecastLogMixin:
    """Mixin for `ForecastBot` subclasses that records runs, questions, and members to a store.

    Must be enabled via `enable_forecast_log()` before forecasting. Logging
    errors are isolated and counted in `log_failures` so a broken log never
    stops a forecast from running or submitting.
    """

    log_failures: int = 0
    last_run_id: str | None = None
    deferred_question_ids: Sequence[int] = ()
    run_metadata: Mapping[str, Any] = MappingProxyType({})
    _forecast_log_enabled: bool = False
    _forecast_log_store: ForecastLogStore | None = None
    _forecast_log_variant: str | None = None
    _forecast_log_run_label: str | None = None
    _forecast_log_account: str = "main"
    _forecast_log_extra_sources: tuple[Path, ...] = ()

    def enable_forecast_log(
        self,
        store: ForecastLogStore,
        *,
        variant: str,
        run_label: str,
        account: str = "main",
        extra_sources: Sequence[Path] = (),
    ) -> None:
        """Attach `store` and validate slugs and recording hooks before a run.

        Raises `ValueError` if `variant` or `account` is not a lowercase slug
        (`[a-z0-9-]+`), or `TypeError` if the `default` LLM is not a
        `RecordingLlm` or publishing is enabled without a
        `RecordingMetaculusClient`.
        """
        if not isinstance(variant, str) or not _SLUG_RE.fullmatch(variant):
            raise ValueError(f"Invalid variant slug {variant!r}: must match [a-z0-9-]+")
        if not isinstance(account, str) or not _SLUG_RE.fullmatch(account):
            raise ValueError(f"Invalid account slug {account!r}: must match [a-z0-9-]+")
        default_llm = self._llms.get("default")  # type: ignore[attr-defined]
        if not isinstance(default_llm, RecordingLlm):
            raise TypeError(
                "The 'default' LLM must be a RecordingLlm instance to enable forecast logging"
            )
        if self.publish_reports_to_metaculus and not isinstance(  # type: ignore[attr-defined]
            self.metaculus_client,
            RecordingMetaculusClient,  # type: ignore[attr-defined]
        ):
            raise TypeError(
                "metaculus_client must be a RecordingMetaculusClient when publishing is enabled"
            )

        self._forecast_log_store = store
        self._forecast_log_variant = variant
        self._forecast_log_run_label = run_label
        self._forecast_log_account = account
        self._forecast_log_extra_sources = tuple(Path(p) for p in extra_sources)
        self._forecast_log_enabled = True
        self.log_failures = 0
        self.last_run_id = None

    def _require_log_enabled(self) -> ForecastLogStore:
        if not self._forecast_log_enabled or self._forecast_log_store is None:
            raise RuntimeError(
                "Forecast log is not enabled. Call enable_forecast_log() before forecasting."
            )
        return self._forecast_log_store

    def _record_log_failure(
        self,
        *,
        run_id: str | None,
        question_id: int | None,
        submit_status: str | None,
        payload: Any,
        error: BaseException | str,
    ) -> None:
        """Increment `log_failures` and log a redacted fallback line to `logger.error`."""
        self.log_failures += 1
        try:
            payload_str = json.dumps(redact_json(payload), ensure_ascii=False, allow_nan=False)
        except Exception:
            payload_str = redact(repr(payload))
        err_str = _format_error(error) if isinstance(error, BaseException) else redact(str(error))
        logger.error(
            "FORECAST_LOG_FAILURE run_id=%s question_id=%s submit_status=%s payload=%s error=%s",
            run_id,
            question_id,
            submit_status,
            payload_str,
            err_str,
        )

    def _safe_append_event(self, event: LogEvent) -> bool:
        """Append `event` to the log store; return True if written, False otherwise."""
        store = self._forecast_log_store
        if store is None:
            return False
        try:
            store.append_event(event)
            return True
        except Exception as exc:
            payload = event.data.get("payload") if isinstance(event.data, dict) else None
            self._record_log_failure(
                run_id=event.run_id,
                question_id=event.question_id,
                submit_status=None,
                payload=payload,
                error=exc,
            )
            return False

    def _safe_save_text(self, text: str) -> str | None:
        store = self._forecast_log_store
        if store is None:
            return None
        try:
            return store.save_text(text)
        except Exception as exc:
            q_cap = _current_question_capture.get()
            run_ctx = _current_run.get()
            run_id = q_cap.run_id if q_cap else (run_ctx.run_id if run_ctx else None)
            qid = q_cap.question.id_of_question if q_cap else None
            self._record_log_failure(
                run_id=run_id,
                question_id=qid,
                submit_status=None,
                payload=None,
                error=exc,
            )
            return None

    def _build_log_config(self) -> dict[str, Any]:
        return {
            "bot_class": type(self).__name__,
            "research_reports_per_question": self.research_reports_per_question,  # type: ignore[attr-defined]
            "predictions_per_research_report": self.predictions_per_research_report,  # type: ignore[attr-defined]
            "use_research_summary_to_forecast": self.use_research_summary_to_forecast,  # type: ignore[attr-defined]
            "enable_summarize_research": self.enable_summarize_research,  # type: ignore[attr-defined]
            "required_successful_predictions": self.required_successful_predictions,  # type: ignore[attr-defined]
            "structure_output_validation_samples": getattr(
                self, "_structure_output_validation_samples", None
            ),
            "llms": self.make_llm_dict(),  # type: ignore[attr-defined]
        }

    def _safe_build_config_and_hash(self, run_id: str | None) -> tuple[dict[str, Any], str]:
        try:
            config = self._build_log_config()
            cfg_hash = config_hash(config)
            return config, cfg_hash
        except Exception as exc:
            self._record_log_failure(
                run_id=run_id,
                question_id=None,
                submit_status=None,
                payload=None,
                error=exc,
            )
            return {"error": _format_error(exc)}, "unknown"

    def _compute_code_identity(
        self, run_id: str | None = None
    ) -> tuple[str | None, bool | None, str | None, dict[str, str]]:
        """Capture git revision and hash/archive bot source files for run reproducibility.

        Collects source files from the bot's MRO, `integrations/`, and
        `extra_sources` (excluding `.venv`, `forecast_log/`, and `__main__`),
        archives each file into `store`, and returns `(code_version,
        code_dirty, source_hash, sources_by_rel_path)`.
        """
        pkg_dir = Path(__file__).resolve().parent
        toplevel = _run_git(["rev-parse", "--show-toplevel"], pkg_dir)
        if not toplevel:
            return None, None, None, {}
        repo_root = Path(toplevel).resolve()
        code_version = _run_git(["rev-parse", "HEAD"], repo_root)
        status_raw = _run_git(["status", "--porcelain"], repo_root, strip=False)
        code_dirty = bool(status_raw.strip()) if status_raw is not None else None

        try:
            main_mod = sys.modules.get("__main__")
            main_file_attr = getattr(main_mod, "__file__", None) if main_mod else None
            main_file = Path(main_file_attr).resolve() if main_file_attr else None

            candidate_paths: set[Path] = set()
            for cls in type(self).__mro__:
                try:
                    sf = inspect.getsourcefile(cls)
                except Exception:
                    sf = None
                if sf:
                    candidate_paths.add(Path(sf).resolve())

            integrations_dir = repo_root / "integrations"
            if integrations_dir.is_dir():
                for path in integrations_dir.glob("*.py"):
                    if path.is_file():
                        candidate_paths.add(path.resolve())

            for extra in self._forecast_log_extra_sources:
                resolved = extra.resolve() if extra.is_absolute() else (repo_root / extra).resolve()
                candidate_paths.add(resolved)

            selected: dict[str, Path] = {}
            for path in candidate_paths:
                if not path.is_file():
                    continue
                if main_file is not None and path == main_file:
                    continue
                try:
                    rel = path.relative_to(repo_root)
                except ValueError:
                    continue
                if not rel.parts:
                    continue
                if ".venv" in rel.parts or rel.parts[0] == "forecast_log":
                    continue
                selected[rel.as_posix()] = path

            if not selected:
                return code_version, code_dirty, None, {}

            hasher = hashlib.sha256()
            sources: dict[str, str] = {}
            for rel_posix in sorted(selected.keys()):
                raw_bytes = selected[rel_posix].read_bytes()
                hasher.update(rel_posix.encode("utf-8") + b"\x00" + raw_bytes + b"\x00")
                sha = self._safe_save_text(raw_bytes.decode("utf-8", errors="replace"))
                if sha is not None:
                    sources[rel_posix] = sha
            return code_version, code_dirty, hasher.hexdigest()[:12], sources
        except Exception as exc:
            self._record_log_failure(
                run_id=run_id,
                question_id=None,
                submit_status=None,
                payload=None,
                error=exc,
            )
            return code_version, code_dirty, None, {}

    def log_identity(self) -> tuple[str, str | None]:
        """Return `(config_hash, source_hash)` that the next run of this bot would log.

        Archives the source files into the forecast log store, just as a run
        does. Raises `RuntimeError` if `enable_forecast_log()` was not called.
        """
        self._require_log_enabled()
        _, cfg_hash = self._safe_build_config_and_hash(None)
        _, _, src_hash, _ = self._compute_code_identity(None)
        return cfg_hash, src_hash

    @overload
    async def forecast_on_tournament(
        self,
        tournament_id: int | str,
        return_exceptions: Literal[False] = False,
    ) -> list[ForecastReport]: ...

    @overload
    async def forecast_on_tournament(
        self,
        tournament_id: int | str,
        return_exceptions: Literal[True] = True,
    ) -> list[ForecastReport | BaseException]: ...

    @overload
    async def forecast_on_tournament(
        self,
        tournament_id: int | str,
        return_exceptions: bool = False,
    ) -> list[ForecastReport] | list[ForecastReport | BaseException]: ...

    async def forecast_on_tournament(
        self,
        tournament_id: int | str,
        return_exceptions: bool = False,
    ) -> list[ForecastReport] | list[ForecastReport | BaseException]:
        """Fetch open tournament questions, bind `_current_tournament`, and forecast them.

        Emits a `fetch_failed` event and re-raises if fetching questions fails.
        Stores `run_id` and `tournament_id` in the `_current_tournament`
        `ContextVar` so `forecast_questions` reuses the same `run_id`. Raises
        `RuntimeError` if `enable_forecast_log()` was not called first.
        """
        self._require_log_enabled()
        run_id = uuid.uuid4().hex
        self.last_run_id = run_id
        try:
            questions = self.metaculus_client.get_all_open_questions_from_tournament(  # type: ignore[attr-defined]
                tournament_id
            )
        except BaseException as exc:
            self._safe_append_event(
                LogEvent(
                    schema_version=SCHEMA_VERSION,
                    event="fetch_failed",
                    run_id=run_id,
                    at=_utc_now_iso(),
                    question_id=None,
                    data={
                        "tournament_id": tournament_id,
                        "error": _format_error(exc),
                    },
                )
            )
            raise

        token = _current_tournament.set(
            _TournamentContext(run_id=run_id, tournament_id=tournament_id)
        )
        try:
            return await self.forecast_questions(questions, return_exceptions=return_exceptions)
        finally:
            _current_tournament.reset(token)

    @overload
    async def forecast_questions(
        self,
        questions: Sequence[MetaculusQuestion],
        return_exceptions: Literal[False] = False,
    ) -> list[ForecastReport]: ...

    @overload
    async def forecast_questions(
        self,
        questions: Sequence[MetaculusQuestion],
        return_exceptions: Literal[True] = True,
    ) -> list[ForecastReport | BaseException]: ...

    @overload
    async def forecast_questions(
        self,
        questions: Sequence[MetaculusQuestion],
        return_exceptions: bool = False,
    ) -> list[ForecastReport] | list[ForecastReport | BaseException]: ...

    async def forecast_questions(
        self,
        questions: Sequence[MetaculusQuestion],
        return_exceptions: bool = False,
    ) -> list[ForecastReport] | list[ForecastReport | BaseException]:
        """Log `run_started`/`run_finished` around forecasting a batch of questions.

        Sets `_current_run` (`ContextVar`) and calls `super()` with
        `return_exceptions=True` so slow sibling questions finish writing their
        records even if one question fails; resets the `ContextVar` and writes
        `run_finished` in `finally`, then re-raises the first error when
        `return_exceptions=False`. Raises `RuntimeError` if logging is disabled.
        """
        self._require_log_enabled()
        tournament_ctx = _current_tournament.get()
        if tournament_ctx is not None:
            run_id = tournament_ctx.run_id
            tournament_id: int | str | None = tournament_ctx.tournament_id
        else:
            run_id = uuid.uuid4().hex
            tournament_id = None
        self.last_run_id = run_id

        log_failures_start = self.log_failures

        config, cfg_hash = self._safe_build_config_and_hash(run_id)
        code_version, code_dirty, src_hash, sources = self._compute_code_identity(run_id)
        lib_version = _get_library_version()

        if self.skip_previously_forecasted_questions:  # type: ignore[attr-defined]
            skipped_questions = [q for q in questions if q.already_forecasted]
            attempted_questions = [q for q in questions if not q.already_forecasted]
        else:
            skipped_questions = []
            attempted_questions = list(questions)

        question_ids = [q.id_of_question for q in attempted_questions]
        skipped_question_ids = [q.id_of_question for q in skipped_questions]
        deferred_ids = list(getattr(self, "deferred_question_ids", ()))
        profile_meta = dict(getattr(self, "run_metadata", None) or {})

        self._safe_append_event(
            LogEvent(
                schema_version=SCHEMA_VERSION,
                event="run_started",
                run_id=run_id,
                at=_utc_now_iso(),
                question_id=None,
                data={
                    "run_label": self._forecast_log_run_label,
                    "tournament_id": tournament_id,
                    "variant": self._forecast_log_variant,
                    "account": self._forecast_log_account,
                    "publish": bool(self.publish_reports_to_metaculus),  # type: ignore[attr-defined]
                    "config": config,
                    "config_hash": cfg_hash,
                    "source_hash": src_hash,
                    "sources": sources,
                    "code_version": code_version,
                    "code_dirty": code_dirty,
                    "library_version": lib_version,
                    "question_ids": question_ids,
                    "skipped_question_ids": skipped_question_ids,
                    "deferred_question_ids": deferred_ids,
                    "profile": profile_meta,
                },
            )
        )

        run_ctx = _RunContext(
            run_id=run_id,
            config_hash=cfg_hash,
            source_hash=src_hash,
            log_failures_start=log_failures_start,
            emit_event=self._safe_append_event,
            record_failure=self._record_log_failure,
        )
        token = _current_run.set(run_ctx)
        try:
            results = await super().forecast_questions(  # type: ignore[misc]
                questions, return_exceptions=True
            )
        finally:
            _current_run.reset(token)
            recorded = run_ctx.ok + run_ctx.failed + run_ctx.cancelled
            no_record = max(0, len(attempted_questions) - recorded)
            self._safe_append_event(
                LogEvent(
                    schema_version=SCHEMA_VERSION,
                    event="run_finished",
                    run_id=run_id,
                    at=_utc_now_iso(),
                    question_id=None,
                    data={
                        "ok": run_ctx.ok,
                        "failed": run_ctx.failed,
                        "cancelled": run_ctx.cancelled,
                        "no_record": no_record,
                        "log_failures": self.log_failures - run_ctx.log_failures_start,
                    },
                )
            )

        if not return_exceptions:
            for item in results:
                if isinstance(item, BaseException):
                    raise item
        return results

    async def _run_individual_question(self, question: MetaculusQuestion) -> ForecastReport:
        """Capture research, members, LLM calls, cost, and submission for one question.

        Binds a fresh `_QuestionCapture` to `_current_question_capture`
        (`ContextVar`) so nested `async` tasks (research, ensemble members,
        client posts) attach their telemetry to this question. Always writes a
        `ForecastRecord` (even on failure or `asyncio.CancelledError`), then
        re-raises any error from `super()`.
        """
        if not self._forecast_log_enabled or self._forecast_log_store is None:
            return await super()._run_individual_question(question)  # type: ignore[misc]

        run_ctx = _current_run.get()
        if run_ctx is None:
            fallback_run_id = uuid.uuid4().hex
            _, fallback_cfg_hash = self._safe_build_config_and_hash(fallback_run_id)
            run_ctx = _RunContext(
                run_id=fallback_run_id,
                config_hash=fallback_cfg_hash,
                source_hash=None,
                log_failures_start=self.log_failures,
            )

        if question.id_of_question is None:
            self._record_log_failure(
                run_id=run_ctx.run_id,
                question_id=None,
                submit_status=None,
                payload=None,
                error="Question has no id_of_question; skipping forecast record",
            )
            return await super()._run_individual_question(question)  # type: ignore[misc]

        started_at = _utc_now_iso()
        snapshot_ok = True
        try:
            snapshot = question_snapshot(question)
        except Exception as exc:
            snapshot_ok = False
            snapshot = {}
            self._record_log_failure(
                run_id=run_ctx.run_id,
                question_id=question.id_of_question,
                submit_status=None,
                payload=None,
                error=exc,
            )

        try:
            already_forecasted = read_already_forecasted(question)
        except Exception as exc:
            already_forecasted = None
            self._record_log_failure(
                run_id=run_ctx.run_id,
                question_id=question.id_of_question,
                submit_status=None,
                payload=None,
                error=exc,
            )

        q_capture = _QuestionCapture(
            run_id=run_ctx.run_id,
            question=question,
            emit_event=self._safe_append_event,
            record_failure=self._record_log_failure,
            save_text_fn=self._safe_save_text,
        )
        token = _current_question_capture.set(q_capture)
        status = "ok"
        error_str: str | None = None
        caught_exc: BaseException | None = None
        report: ForecastReport | None = None

        with MonetaryCostManager() as cost_manager:
            try:
                report = await super()._run_individual_question(question)  # type: ignore[misc]
            except asyncio.CancelledError as exc:
                status = "cancelled"
                error_str = _format_error(exc)
                caught_exc = exc
            except BaseException as exc:
                status = "failed"
                error_str = _format_error(exc)
                caught_exc = exc
            finally:
                _current_question_capture.reset(token)

        finished_at = _utc_now_iso()
        # A reserved cost is an upper bound, not a charge, so the record's cost leaves it out.
        call_costs = [
            c.cost_usd
            for c in q_capture.llm_calls
            if c.cost_usd is not None and c.cost_source != "reserved"
        ]
        cost_usd: float | None
        if call_costs:
            cost_usd = float(sum(call_costs))
        elif any(c.cost_source == "reserved" for c in q_capture.llm_calls):
            cost_usd = None
        else:
            cost_usd = float(cost_manager.current_usage) if cost_manager.current_usage > 0 else None

        publish = bool(self.publish_reports_to_metaculus)  # type: ignore[attr-defined]
        is_conditional = isinstance(question, ConditionalQuestion)

        payload: dict[str, Any] | None = None
        if not is_conditional:
            if q_capture.posted_payloads:
                payload = q_capture.posted_payloads[-1][1]
            elif q_capture.aggregated_prediction is not None:
                try:
                    payload = prediction_to_payload(q_capture.aggregated_prediction, question)
                except Exception as exc:
                    self._record_log_failure(
                        run_id=run_ctx.run_id,
                        question_id=question.id_of_question,
                        submit_status=None,
                        payload=None,
                        error=exc,
                    )
                    payload = None

        try:
            submit_status, submitted_at, submit_error = self._resolve_submit_status(
                question=question,
                q_capture=q_capture,
                publish=publish,
                attempt_error=error_str,
            )
        except Exception as exc:
            submit_status = "failed" if publish else "not_attempted"
            submitted_at = None
            submit_error = error_str
            self._record_log_failure(
                run_id=run_ctx.run_id,
                question_id=question.id_of_question,
                submit_status=submit_status,
                payload=payload,
                error=exc,
            )

        problems: list[str] | None = None
        if not is_conditional and payload is not None and snapshot_ok:
            try:
                problems = payload_problems(payload, snapshot)
            except Exception as exc:
                self._record_log_failure(
                    run_id=run_ctx.run_id,
                    question_id=question.id_of_question,
                    submit_status=submit_status,
                    payload=payload,
                    error=exc,
                )
                problems = None

        try:
            if q_capture.comment_failed:
                comment_status = "failed"
            elif q_capture.comment_succeeded:
                comment_status = "posted"
            else:
                comment_status = "not_attempted"

            members_configured = (
                self.research_reports_per_question  # type: ignore[attr-defined]
                * self.predictions_per_research_report  # type: ignore[attr-defined]
            )
            members_used = sum(1 for m in q_capture.members if m.status == "ok")
            aggregation = (
                _aggregation_label(question, members_used, members_configured)
                if q_capture.aggregated_prediction is not None
                else None
            )

            record = ForecastRecord(
                schema_version=SCHEMA_VERSION,
                record_id=uuid.uuid4().hex,
                run_id=run_ctx.run_id,
                variant=self._forecast_log_variant or "",
                account=self._forecast_log_account,
                config_hash=run_ctx.config_hash,
                source_hash=run_ctx.source_hash,
                question_id=question.id_of_question,
                post_id=question.id_of_post,
                question_type=question.get_api_type_name(),
                question=snapshot,
                already_forecasted=already_forecasted,
                started_at=started_at,
                predicted_at=q_capture.predicted_at,
                finished_at=finished_at,
                status=status,
                error=error_str,
                research=q_capture.research,
                members=q_capture.members,
                members_configured=members_configured,
                members_used=members_used,
                aggregation=aggregation,
                payload=payload,
                payload_problems=problems,
                publish=publish,
                submit_status=submit_status,
                submitted_at=submitted_at,
                submit_error=submit_error,
                comment_status=comment_status,
                cost_usd=cost_usd,
                llm_calls=q_capture.llm_calls if q_capture.llm_calls else None,
            )
            self._forecast_log_store.append_forecast(record)
        except Exception as log_exc:
            self._record_log_failure(
                run_id=run_ctx.run_id,
                question_id=question.id_of_question,
                submit_status=submit_status,
                payload=payload,
                error=log_exc,
            )
        else:
            if status == "ok":
                run_ctx.ok += 1
            elif status == "cancelled":
                run_ctx.cancelled += 1
            else:
                run_ctx.failed += 1

        if caught_exc is not None:
            raise caught_exc
        assert report is not None
        return report

    @staticmethod
    def _resolve_submit_status(
        *,
        question: MetaculusQuestion,
        q_capture: _QuestionCapture,
        publish: bool,
        attempt_error: str | None,
    ) -> tuple[str, str | None, str | None]:
        """Derive `(submit_status, submitted_at, submit_error)` for standard or conditional posts."""
        if isinstance(question, ConditionalQuestion):
            expected_ids = {
                question.question_yes.id_of_question,
                question.question_no.id_of_question,
            }
            all_expected_posted = (
                not q_capture.submit_failed
                and None not in expected_ids
                and len(q_capture.submitted_question_ids) >= 2
                and expected_ids.issubset(set(q_capture.submitted_question_ids))
            )
            if publish:
                if all_expected_posted:
                    return "submitted", q_capture.submitted_at, None
                if q_capture.submit_failed or q_capture.aggregated_prediction is not None:
                    return "failed", None, q_capture.submit_error or attempt_error
                return "not_attempted", None, None
            if q_capture.aggregated_prediction is not None:
                return "dry_run", None, None
            return "not_attempted", None, None

        if q_capture.submitted_question_ids and not q_capture.submit_failed:
            return "submitted", q_capture.submitted_at, None
        if q_capture.submit_failed:
            return "failed", None, q_capture.submit_error
        if publish and q_capture.held_status in ("postponed", "withheld"):
            return q_capture.held_status, None, None
        if publish and q_capture.aggregated_prediction is not None:
            return "failed", None, attempt_error
        if not publish and q_capture.aggregated_prediction is not None:
            return "dry_run", None, None
        return "not_attempted", None, None

    async def run_research(self, question: MetaculusQuestion) -> str:
        """Time `super().run_research`, archive non-empty output, and append a `ResearchEntry`.

        Records status as `ok`, `empty`, or `error` on the active question
        capture and re-raises any research exception unchanged.
        """
        q_capture = _current_question_capture.get()
        if q_capture is None:
            return await super().run_research(question)  # type: ignore[misc]

        try:
            raw_researcher = self.get_llm("researcher")  # type: ignore[attr-defined]
            researcher_name = (
                GeneralLlm.to_model_name(raw_researcher) if raw_researcher is not None else "None"
            )
        except Exception as exc:
            researcher_name = "unknown"
            self._record_log_failure(
                run_id=q_capture.run_id,
                question_id=q_capture.question.id_of_question,
                submit_status=None,
                payload=None,
                error=exc,
            )

        t0 = time.monotonic()
        try:
            text = await super().run_research(question)  # type: ignore[misc]
        except BaseException as exc:
            elapsed = time.monotonic() - t0
            try:
                q_capture.research.append(
                    ResearchEntry(
                        researcher=researcher_name,
                        status="error",
                        text_sha256=None,
                        chars=0,
                        seconds=elapsed,
                        error=_format_error(exc),
                    )
                )
            except Exception as log_exc:
                self._record_log_failure(
                    run_id=q_capture.run_id,
                    question_id=q_capture.question.id_of_question,
                    submit_status=None,
                    payload=None,
                    error=log_exc,
                )
            raise
        else:
            elapsed = time.monotonic() - t0
            try:
                if text == "":
                    q_capture.research.append(
                        ResearchEntry(
                            researcher=researcher_name,
                            status="empty",
                            text_sha256=None,
                            chars=0,
                            seconds=elapsed,
                            error=None,
                        )
                    )
                else:
                    text_sha = self._safe_save_text(text)
                    q_capture.research.append(
                        ResearchEntry(
                            researcher=researcher_name,
                            status="ok",
                            text_sha256=text_sha,
                            chars=len(text),
                            seconds=elapsed,
                            error=None,
                        )
                    )
            except Exception as log_exc:
                self._record_log_failure(
                    run_id=q_capture.run_id,
                    question_id=q_capture.question.id_of_question,
                    submit_status=None,
                    payload=None,
                    error=log_exc,
                )
            return text

    async def _make_prediction(
        self, question: MetaculusQuestion, research: str
    ) -> ReasonedPrediction[Any]:
        """Capture timing, reply text, retries, and outcome for one ensemble member.

        Sets a per-task `_current_member_capture` `ContextVar` so concurrent
        ensemble members stay isolated (and passes nested conditional
        sub-questions through without creating a duplicate member entry).
        Records `error_stage` as `"llm"` or `"after_llm"` on failure, resets
        the `ContextVar` in `finally`, and re-raises any error from `super()`.
        """
        q_capture = _current_question_capture.get()
        if q_capture is None or _current_member_capture.get() is not None:
            return await super()._make_prediction(question, research)  # type: ignore[misc]

        research_sha = self._safe_save_text(research) if research else None
        member_idx = q_capture.next_member_index
        q_capture.next_member_index += 1
        m_capture = _MemberCapture(
            default_llm=self._llms.get("default"),  # type: ignore[attr-defined]
            save_text_fn=self._safe_save_text,
            record_failure=self._record_log_failure,
            member_index=member_idx,
        )
        token = _current_member_capture.set(m_capture)
        t0 = time.monotonic()
        try:
            result: ReasonedPrediction[Any] = await super()._make_prediction(  # type: ignore[misc]
                question, research
            )
        except BaseException as exc:
            elapsed = time.monotonic() - t0
            try:
                error_stage = "after_llm" if m_capture.got_llm_reply else "llm"
                reasoning_sha = m_capture.last_reply_sha256 if m_capture.got_llm_reply else None
                q_capture.members.append(
                    MemberEntry(
                        status="error",
                        value=None,
                        research_sha256=research_sha,
                        reasoning_sha256=reasoning_sha,
                        seconds=elapsed,
                        error_stage=error_stage,
                        error=_format_error(exc),
                        member=m_capture.member_index,
                        model=m_capture.last_ok_default_model,
                        link=m_capture.last_ok_default_link,
                        tries=m_capture.member_try,
                        earlier_errors=list(m_capture.earlier_errors),
                    )
                )
            except Exception as log_exc:
                self._record_log_failure(
                    run_id=q_capture.run_id,
                    question_id=q_capture.question.id_of_question,
                    submit_status=None,
                    payload=None,
                    error=log_exc,
                )
            raise
        else:
            elapsed = time.monotonic() - t0
            try:
                val = member_value(result.prediction_value)
            except Exception as exc:
                self._record_log_failure(
                    run_id=q_capture.run_id,
                    question_id=q_capture.question.id_of_question,
                    submit_status=None,
                    payload=None,
                    error=exc,
                )
                val = None

            try:
                if result.reasoning:
                    if (
                        m_capture.got_llm_reply
                        and result.reasoning == m_capture.last_reply
                        and m_capture.last_reply_sha256 is not None
                    ):
                        reasoning_sha = m_capture.last_reply_sha256
                    else:
                        reasoning_sha = self._safe_save_text(result.reasoning)
                else:
                    reasoning_sha = m_capture.last_reply_sha256

                q_capture.members.append(
                    MemberEntry(
                        status="ok",
                        value=val,
                        research_sha256=research_sha,
                        reasoning_sha256=reasoning_sha,
                        seconds=elapsed,
                        error_stage=None,
                        error=None,
                        member=m_capture.member_index,
                        model=m_capture.last_ok_default_model,
                        link=m_capture.last_ok_default_link,
                        tries=m_capture.member_try,
                        earlier_errors=list(m_capture.earlier_errors),
                    )
                )
            except Exception as log_exc:
                self._record_log_failure(
                    run_id=q_capture.run_id,
                    question_id=q_capture.question.id_of_question,
                    submit_status=None,
                    payload=None,
                    error=log_exc,
                )
            return result
        finally:
            _current_member_capture.reset(token)

    async def _aggregate_predictions(
        self,
        predictions: list[Any],
        question: MetaculusQuestion,
    ) -> Any:
        """Await `super()._aggregate_predictions` and record the final aggregate and timestamp."""
        aggregate = await super()._aggregate_predictions(predictions, question)  # type: ignore[misc]
        q_capture = _current_question_capture.get()
        if q_capture is not None:
            try:
                q_capture.aggregated_prediction = aggregate
                q_capture.predicted_at = _utc_now_iso()
                q_capture.aggregated_count = len(predictions)
            except Exception as log_exc:
                self._record_log_failure(
                    run_id=q_capture.run_id,
                    question_id=q_capture.question.id_of_question,
                    submit_status=None,
                    payload=None,
                    error=log_exc,
                )
        return aggregate
