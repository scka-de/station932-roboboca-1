"""Production bots (`RoboBot`, `AgentBot`) and runtime safety guards.

Called by `run_bot.py` via `build_bot()`. Wraps `FallTemplateBot2026` (or
`AgentForecaster` for agent profiles) with two mixins around `ForecastLogMixin`:
- `QuestionGuardMixin` (outer): orders and caps the question queue, runs one
  question at a time with an `asyncio.Lock`, and falls back to empty research.
- `MemberGuardMixin` (inner): enforces pre-flight safety checks, opens the
  per-question and per-member `ContextVar` scopes, caps research time, retries
  invalid ensemble member forecasts, and exposes runtime configuration.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forecasting_tools.data_models.forecast_report import (
    ForecastReport,
    ReasonedPrediction,
)
from forecasting_tools.data_models.questions import (
    ConditionalQuestion,
    MetaculusQuestion,
)

from bot_runtime.posting import PendingComment, PendingComments
from bot_runtime.profiles import Profile, required_members
from bot_runtime.release import (
    ReleaseDecision,
    current_release_slot,
    decide,
    is_held,
    release_scope,
    score_deadline,
)
from bot_runtime.resilient_llm import (
    ModelPool,
    ResilientLlm,
    member_scope,
    note_last_try,
    note_member_succeeded,
    question_scope,
    terminal_failure,
    time_left,
)
from bot_runtime.settings import (
    ALLOWED_TOURNAMENT_SLUG,
    MEMBER_TRIES,
    MIN_WORKING_TIME_S,
    PUBLISH_MARGIN_S,
    QUESTION_BUDGET_S,
    REQUIRED_SUCCESSFUL_PREDICTIONS,
    RESEARCH_BUDGET_S,
)
from bot_runtime.spending import SpendingGate
from forecast_log import (
    ForecastLogMixin,
    ForecastLogStore,
    RecordingMetaculusClient,
    ReleaseHistory,
    current_question,
    note_held,
    note_member_retry,
    payload_problems,
    prediction_to_payload,
    question_snapshot,
    read_already_forecasted,
    record_event,
)
from main import FallTemplateBot2026

if TYPE_CHECKING:
    from bot_runtime.agent_bot import AgentBot

logger = logging.getLogger(__name__)

_MAX_UTC = datetime.max.replace(tzinfo=UTC)
_in_member_guard: ContextVar[bool] = ContextVar("_in_member_guard", default=False)
_REQUIRED_PROJECT_KEYS: tuple[str, ...] = ("tournament", "question_series", "default_project")


def tournament_labels(question: MetaculusQuestion) -> tuple[frozenset[str], bool]:
    """Return `(labels, readable)` from `tournament_slugs` and `api_json['projects']`.

    Collects every slug in `question.tournament_slugs` and under any key of
    `api_json['projects']` (each value being a dict or list of dicts). Marks
    `readable=True` only when `projects` is a dict and every present entry under
    `tournament`, `question_series`, and `default_project` has a text `slug`.
    """
    labels: set[str] = set()
    for slug in question.tournament_slugs or ():
        if isinstance(slug, str) and slug.strip():
            labels.add(slug.strip())

    api_json = getattr(question, "api_json", None)
    projects = api_json.get("projects") if isinstance(api_json, Mapping) else None
    if not isinstance(projects, Mapping):
        return frozenset(labels), False

    readable = True
    for key, val in projects.items():
        is_required = key in _REQUIRED_PROJECT_KEYS
        if isinstance(val, Mapping):
            raw_slug = val.get("slug")
            if isinstance(raw_slug, str) and raw_slug.strip():
                labels.add(raw_slug.strip())
            elif is_required:
                readable = False
        elif isinstance(val, list):
            for entry in val:
                if isinstance(entry, Mapping):
                    raw_slug = entry.get("slug")
                    if isinstance(raw_slug, str) and raw_slug.strip():
                        labels.add(raw_slug.strip())
                    elif is_required:
                        readable = False
                elif is_required:
                    readable = False
        elif is_required:
            readable = False

    return frozenset(labels), readable


def may_repeat(question: MetaculusQuestion) -> bool:
    """Return True if `question` has readable labels containing the testing area and no `minibench` label."""
    labels, readable = tournament_labels(question)
    return (
        readable
        and ALLOWED_TOURNAMENT_SLUG in labels
        and not any(lbl.startswith("minibench") for lbl in labels)
    )


def _read_last_forecast_time(question: MetaculusQuestion) -> datetime | None:
    try:
        raw = question.timestamp_of_my_last_forecast
    except Exception:  # noqa: BLE001 - unreadable timestamp counts as unknown
        return None
    if isinstance(raw, datetime):
        return _to_utc(raw)
    return None


class QuestionNotAttempted(RuntimeError):
    """Raised before any model call when a question fails a pre-flight safety check."""


class UnknownForecastState(QuestionNotAttempted):
    """Raised when publishing with skip enabled and my_forecasts could not be read."""


class PublishNotAllowed(QuestionNotAttempted):
    """Raised when publishing is attempted outside the allowed testing tournament."""


class ClosesTooSoon(QuestionNotAttempted):
    """Raised when a question does not leave enough time before close_time."""


class InvalidForecast(ValueError):
    """Raised when a member prediction or outgoing payload fails validation checks."""


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _queue_sort_key(question: MetaculusQuestion) -> tuple[int, datetime, int]:
    qid = question.id_of_question if question.id_of_question is not None else 2**62
    if question.close_time is None:
        return (1, _MAX_UTC, qid)
    return (0, _to_utc(question.close_time), qid)


class GuardedMetaculusClient(RecordingMetaculusClient):
    """`RecordingMetaculusClient` that blocks any invalid outgoing forecast payload.

    Acts as the final safety gate before posting to Metaculus. Reads the active
    question from `forecast_log.current_question()` (a `ContextVar`) and raises
    `InvalidForecast` if the target question does not match or the payload
    fails structural validation. Deletes any saved pending comment file after
    `post_question_comment` succeeds.
    """

    pending_comments: PendingComments | None = None

    def post_question_comment(
        self,
        post_id: int,
        comment_text: str,
        is_private: bool = True,
        included_forecast: bool = True,
    ) -> None:
        """Post the comment via `super()`, then delete the active question's pending file.

        Returns early before `super()` when the active question's forecast is held.
        """
        if is_held():
            return
        super().post_question_comment(
            post_id,
            comment_text,
            is_private=is_private,
            included_forecast=included_forecast,
        )
        if self.pending_comments is not None:
            active = current_question()
            qid = active.id_of_question if active is not None else None
            if isinstance(qid, int) and not isinstance(qid, bool):
                self.pending_comments.remove(qid)

    def _post_question_prediction(self, question_id: int, forecast_payload: dict) -> None:
        """Validate `forecast_payload` against the active question before posting.

        Returns early before `super()` when the active question's forecast is held.
        Raises `InvalidForecast` if no question is active in context, if
        `question_id` does not match the active question (or one of its
        conditional sub-questions), or if `payload_problems` reports issues.
        """
        if is_held():
            return
        active = current_question()
        if active is None:
            raise InvalidForecast(
                f"Refusing to post for question {question_id}: no active question in context"
            )

        target: MetaculusQuestion
        if isinstance(active, ConditionalQuestion):
            if active.question_yes.id_of_question == question_id:
                target = active.question_yes
            elif active.question_no.id_of_question == question_id:
                target = active.question_no
            else:
                raise InvalidForecast(
                    f"Refusing to post for unknown conditional subquestion {question_id}"
                )
        else:
            if active.id_of_question != question_id:
                raise InvalidForecast(
                    f"Refusing to post for question {question_id}: active question is {active.id_of_question}"
                )
            target = active

        problems = payload_problems(forecast_payload, question_snapshot(target))
        if problems:
            raise InvalidForecast(
                f"Refusing to post invalid payload for question {question_id}: {'; '.join(problems)}"
            )

        super()._post_question_prediction(question_id, forecast_payload)


class QuestionGuardMixin:
    """Outer mixin (outside `ForecastLogMixin`) for queueing, locking, and research fallback.

    Sits outside `ForecastLogMixin` so queue slicing happens before the run
    starts logging and research errors degrade cleanly to an empty string.
    """

    max_questions: int | None = None
    queue_rank: Callable[[int], int | None] | None = None
    repeat_rank: Callable[[int, datetime | None], int | None] | None = None
    answered_question_ids: Sequence[int] = ()
    unknown_time_ids: Sequence[int] = ()
    _question_lock: asyncio.Lock | None = None
    _question_lock_loop: asyncio.AbstractEventLoop | None = None

    def _get_question_lock(self) -> asyncio.Lock:
        """Return an `asyncio.Lock` bound to the currently running event loop.

        Creates a fresh lock whenever the event loop changes (for example,
        across separate `asyncio.run()` calls) because an `asyncio.Lock` cannot
        be shared across different loops.
        """
        loop = asyncio.get_running_loop()
        if self._question_lock is None or self._question_lock_loop is not loop:
            self._question_lock = asyncio.Lock()
            self._question_lock_loop = loop
        return self._question_lock

    async def forecast_questions(
        self,
        questions: Sequence[MetaculusQuestion],
        return_exceptions: bool = False,
    ) -> list[ForecastReport] | list[ForecastReport | BaseException]:
        """Sort eligible and optional repeatable questions by rank and close time, apply `max_questions`, and forecast.

        New questions are ranked with `self.queue_rank` (or rank 0 when unset).
        Answered questions that satisfy `may_repeat()`, `read_already_forecasted() is True`,
        and are not `ConditionalQuestion` are recorded in `self.answered_question_ids`
        (and `self.unknown_time_ids` when their last forecast time cannot be read).
        When `self.repeat_rank` is set, candidates with a non-None rank are copied
        with `already_forecasted=False` and sorted alongside new questions; those
        past `max_questions` go to `deferred_question_ids`, while candidates with
        rank None stay in `skipped`.
        """
        answered_ids: list[int] = []
        unknown_ids: list[int] = []
        skipped: list[MetaculusQuestion] = []
        eligible_new: list[MetaculusQuestion] = []
        ranked: list[tuple[int, tuple[int, datetime, int], MetaculusQuestion]] = []
        held_back: list[MetaculusQuestion] = []

        repeat_fn = self.repeat_rank
        if self.skip_previously_forecasted_questions:  # type: ignore[attr-defined]
            for q in questions:
                if not q.already_forecasted:
                    eligible_new.append(q)
                    continue
                is_candidate = (
                    not isinstance(q, ConditionalQuestion)
                    and read_already_forecasted(q) is True
                    and may_repeat(q)
                )
                if not is_candidate:
                    skipped.append(q)
                    continue
                qid = q.id_of_question
                last_at = _read_last_forecast_time(q)
                if qid is not None:
                    answered_ids.append(qid)
                    if last_at is None:
                        unknown_ids.append(qid)
                if repeat_fn is None or qid is None:
                    skipped.append(q)
                    continue
                r_rank = repeat_fn(qid, last_at)
                if r_rank is None:
                    skipped.append(q)
                else:
                    q_copy = q.model_copy(update={"already_forecasted": False})
                    ranked.append((r_rank, _queue_sort_key(q), q_copy))
        else:
            eligible_new = list(questions)

        self.answered_question_ids = tuple(answered_ids)
        self.unknown_time_ids = tuple(unknown_ids)

        rank_fn = self.queue_rank
        if rank_fn is None:
            for q in eligible_new:
                ranked.append((0, _queue_sort_key(q), q))
        else:
            for q in eligible_new:
                rank = 0 if q.id_of_question is None else rank_fn(q.id_of_question)
                if rank is None:
                    held_back.append(q)
                else:
                    ranked.append((rank, _queue_sort_key(q), q))

        ranked.sort(key=lambda item: (item[0], item[1]))
        ordered = [item[2] for item in ranked]
        held_back.sort(key=_queue_sort_key)

        if self.max_questions is not None:
            selected = ordered[: self.max_questions]
            deferred = ordered[self.max_questions :] + held_back
        else:
            selected = ordered
            deferred = held_back

        self.deferred_question_ids = [  # type: ignore[attr-defined]
            q.id_of_question for q in deferred if q.id_of_question is not None
        ]
        return await super().forecast_questions(  # type: ignore[misc]
            selected + skipped, return_exceptions=return_exceptions
        )

    async def _run_individual_question(self, question: MetaculusQuestion) -> ForecastReport:
        """Run one question at a time using an `asyncio.Lock` to avoid overlapping bursts."""
        async with self._get_question_lock():
            return await super()._run_individual_question(question)  # type: ignore[misc]

    async def run_research(self, question: MetaculusQuestion) -> str:
        """Run research and degrade to `""` on any non-cancellation error.

        Re-raises `asyncio.CancelledError` so task cancellation still works,
        and logs a warning before returning an empty string on any other error.
        """
        try:
            return await super().run_research(question)  # type: ignore[misc]
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - degrade gracefully to empty research
            logger.warning(
                "Research failed for question %s; continuing with empty research: %s",
                question.id_of_question,
                exc,
            )
            return ""


class MemberGuardMixin:
    """Inner mixin (inside `ForecastLogMixin`) for pre-checks, scopes, and member retries.

    Placed inside `ForecastLogMixin` so pre-flight rejections (`ClosesTooSoon`,
    `UnknownForecastState`, `PublishNotAllowed`) are still logged as failed
    question records instead of disappearing silently.
    """

    _model_pool: ModelPool | None = None
    _max_calls_per_question: int = 150
    _members_to_stop_rounds: int = 3
    _research_budget_s: float = RESEARCH_BUDGET_S
    _question_budget_s: float = QUESTION_BUDGET_S
    _clock_fn: Callable[[], float] | None = None
    _utc_now_fn: Callable[[], datetime] | None = None
    _allowed_tournaments: frozenset[str] = frozenset({ALLOWED_TOURNAMENT_SLUG})
    _minibench_allowed: bool = False
    _pending_comments: PendingComments | None = None
    _withholding_enabled: bool = False
    _release_history: ReleaseHistory | None = None
    _limit_history: ReleaseHistory | None = None
    _withheld_this_run: list[tuple[int, datetime]] | None = None

    def enable_withholding(self) -> None:
        """Switch the low-confidence withholding rule on for this bot."""
        self._withholding_enabled = True
        if self._withheld_this_run is None:
            self._withheld_this_run = []

    def set_release_history(
        self,
        history: ReleaseHistory | None,
        *,
        limit_history: ReleaseHistory | None = None,
    ) -> None:
        """Attach earlier publishing release decisions so retries and daily caps carry over.

        `limit_history` (default: `history`) feeds only the count of withheld
        questions in the last 24 hours.
        """
        self._release_history = history
        self._limit_history = limit_history if limit_history is not None else history
        self._withheld_this_run = []

    def configure_publishing(
        self,
        *,
        tournaments: Collection[str],
        minibench_allowed: bool,
        pending: PendingComments,
    ) -> None:
        """Replace the defaults (testing area, no MiniBench, nothing saved), here and in the client."""
        self._allowed_tournaments = frozenset(tournaments)
        self._minibench_allowed = bool(minibench_allowed)
        self._pending_comments = pending
        client = getattr(self, "metaculus_client", None)
        if isinstance(client, GuardedMetaculusClient):
            client.pending_comments = pending

    @staticmethod
    def _finite_or_none(value: Any) -> float | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            return float(value)
        return None

    def _apply_release_decision(self, question: MetaculusQuestion) -> bool:
        """Decide whether to hold `question`, log `release_decision`, and return True if held."""
        now_utc = self._get_utc_now()
        qid = question.id_of_question
        valid_qid = isinstance(qid, int) and not isinstance(qid, bool)
        slot = current_release_slot()
        raw_facts = slot.facts if slot is not None else None
        facts = raw_facts if (raw_facts is not None and raw_facts.question_id == qid) else None

        history = self._release_history
        earlier = history.postponed.get(qid) if (history is not None and valid_qid) else None

        cutoff_24h = now_utc - timedelta(hours=24)
        limit_hist = self._limit_history if self._limit_history is not None else history
        withheld_ids: set[int] = (
            set(limit_hist.withheld_since(cutoff_24h)) if limit_hist is not None else set()
        )
        for w_qid, w_at in self._withheld_this_run or ():
            if w_at > cutoff_24h:
                withheld_ids.add(w_qid)
        withheld_24h = len(withheld_ids)

        problem: str | None = None
        try:
            deadline = score_deadline(question, now_utc)
            minutes_left = (
                (deadline - now_utc).total_seconds() / 60.0 if deadline is not None else None
            )
            decision = decide(
                facts,
                earlier=earlier,
                minutes_left=minutes_left,
                withheld_24h=withheld_24h,
            )
        except Exception as exc:  # noqa: BLE001 - decision errors never block or crash a forecast
            logger.warning(
                "Release decision failed for question %s (%s); sending forecast",
                qid,
                type(exc).__name__,
            )
            decision = ReleaseDecision(
                action="send",
                reason="error",
                try_number=2 if earlier is not None else 1,
                minutes_left=None,
                distance=None,
            )
            problem = type(exc).__name__

        if decision.reason == "not_judged":
            if facts is None:
                problem = "missing_facts"
            elif facts.problem is not None:
                problem = facts.problem
            else:
                problem = "non_finite"
            logger.warning(
                "Release decision could not judge question %s (%s); sending forecast",
                qid,
                problem,
            )

        publish = bool(self.publish_reports_to_metaculus)  # type: ignore[attr-defined]
        mins_clean = self._finite_or_none(decision.minutes_left)
        event_data: dict[str, Any] = {
            "publish": publish,
            "action": decision.action,
            "reason": decision.reason,
            "try": decision.try_number,
            "minutes_left": round(mins_clean, 2) if mins_clean is not None else None,
            "agent_run": facts.agent_run if facts is not None else None,
            "final": self._finite_or_none(facts.final) if facts is not None else None,
            "price": self._finite_or_none(facts.price) if facts is not None else None,
            "price_age_days": facts.price_age_days if facts is not None else None,
            "distance": self._finite_or_none(decision.distance),
            "dropped_price": (
                self._finite_or_none(facts.dropped_price) if facts is not None else None
            ),
            "first_price": (self._finite_or_none(earlier.price) if earlier is not None else None),
            "problem": problem,
        }

        written = record_event("release_decision", event_data)
        if publish and decision.action in ("postpone", "withhold"):
            if not written:
                logger.warning(
                    "Could not write release_decision event for question %s; sending forecast",
                    qid,
                )
                return False
            if slot is not None:
                slot.held = True
            note_held("postponed" if decision.action == "postpone" else "withheld")
            if decision.action == "withhold" and valid_qid:
                if self._withheld_this_run is None:
                    self._withheld_this_run = []
                self._withheld_this_run.append((qid, now_utc))
            return True
        return False

    def _create_unified_explanation(
        self,
        question: MetaculusQuestion,
        research_prediction_collections: Any,
        aggregated_prediction: Any,
        final_cost: float,
        time_spent_in_minutes: float,
    ) -> str:
        """Build the explanation text, run the release decision, and save pending comment if not held."""
        explanation: str = super()._create_unified_explanation(  # type: ignore[misc]
            question,
            research_prediction_collections,
            aggregated_prediction,
            final_cost,
            time_spent_in_minutes,
        )
        held = False
        if self._withholding_enabled and not isinstance(question, ConditionalQuestion):
            held = self._apply_release_decision(question)
        if (
            not held
            and self.publish_reports_to_metaculus  # type: ignore[attr-defined]
            and self._pending_comments is not None
            and isinstance(question.id_of_question, int)
            and not isinstance(question.id_of_question, bool)
            and isinstance(question.id_of_post, int)
            and not isinstance(question.id_of_post, bool)
        ):
            try:
                self._pending_comments.save(
                    PendingComment(
                        question_id=question.id_of_question,
                        post_id=question.id_of_post,
                        text=explanation,
                        saved_at=self._get_utc_now(),
                    )
                )
            except OSError as exc:
                logger.warning(
                    "Could not save pending comment for question %s (%s); continuing to publish",
                    question.id_of_question,
                    type(exc).__name__,
                )
        return explanation

    def _get_clock(self) -> Callable[[], float]:
        if self._clock_fn is not None:
            return self._clock_fn
        if self._model_pool is not None:
            return self._model_pool.clock
        return time.monotonic

    def _get_utc_now(self) -> datetime:
        if self._utc_now_fn is not None:
            return _to_utc(self._utc_now_fn())
        return datetime.now(UTC)

    async def _run_individual_question(self, question: MetaculusQuestion) -> ForecastReport:
        """Run pre-flight checks, open `question_scope`, and forecast one question.

        Raises `ClosesTooSoon` when too little time remains before `close_time`,
        `UnknownForecastState` when publishing with skip enabled but prior
        forecast state cannot be read, or `PublishNotAllowed` when publishing
        outside `ALLOWED_TOURNAMENT_SLUG`. Enters `question_scope` so all
        nested `async` tasks share the computed deadline and call budget.
        """
        now_utc = self._get_utc_now()
        if question.close_time is not None:
            remaining = (_to_utc(question.close_time) - now_utc).total_seconds()
            min_required = PUBLISH_MARGIN_S + MIN_WORKING_TIME_S
            if remaining < min_required:
                raise ClosesTooSoon(
                    f"Question {question.id_of_question} closes in {remaining:.1f}s "
                    f"(minimum required is {min_required:.0f}s)"
                )
            deadline = min(self._question_budget_s, remaining - PUBLISH_MARGIN_S)
        else:
            deadline = self._question_budget_s

        if self.publish_reports_to_metaculus:  # type: ignore[attr-defined]
            if (
                self.skip_previously_forecasted_questions  # type: ignore[attr-defined]
                and read_already_forecasted(question) is None
            ):
                raise UnknownForecastState(
                    f"Cannot determine prior forecast state for question {question.id_of_question}"
                )
            labels, readable = tournament_labels(question)
            if not (labels & self._allowed_tournaments):
                raise PublishNotAllowed(
                    f"Publishing is only allowed in {sorted(self._allowed_tournaments)!r}; "
                    f"question {question.id_of_question} has labels {sorted(labels)!r}"
                )
            if not self._minibench_allowed and any(lbl.startswith("minibench") for lbl in labels):
                raise PublishNotAllowed(
                    f"Publishing to MiniBench is disabled; "
                    f"question {question.id_of_question} has labels {sorted(labels)!r}"
                )
            if (
                not self._minibench_allowed
                and not readable
                and ALLOWED_TOURNAMENT_SLUG not in labels
            ):
                raise PublishNotAllowed(
                    f"Cannot verify MiniBench labels for question {question.id_of_question}; "
                    f"refusing to publish while minibench_allowed is false"
                )
            if (
                self.skip_previously_forecasted_questions  # type: ignore[attr-defined]
                and read_already_forecasted(question) is True
                and not may_repeat(question)
            ):
                raise PublishNotAllowed(
                    f"Question {question.id_of_question} already has our forecast"
                )

        with (
            question_scope(
                deadline,
                self._max_calls_per_question,
                members_to_stop_rounds=self._members_to_stop_rounds,
                clock=self._get_clock(),
            ),
            release_scope(),
        ):
            return await super()._run_individual_question(question)  # type: ignore[misc]

    async def run_research(self, question: MetaculusQuestion) -> str:
        """Run research within the smaller of `_research_budget_s` and `time_left()`.

        Raises `TimeoutError` if the question deadline is already exhausted or
        research exceeds its time cap (caught by `QuestionGuardMixin` to fall
        back to empty research).
        """
        budget = min(self._research_budget_s, time_left())
        if budget <= 0.0:
            raise TimeoutError("Research timeout: question deadline exhausted")

        coro = super().run_research(question)  # type: ignore[misc]
        try:
            if self._model_pool is not None:
                return await self._model_pool.run_with_timeout(budget, coro)
            async with asyncio.timeout(budget):
                return await coro
        except TimeoutError as exc:
            raise TimeoutError(
                f"Research timed out after {budget:.1f}s for question {question.id_of_question}"
            ) from exc

    async def _make_prediction(
        self, question: MetaculusQuestion, research: str
    ) -> ReasonedPrediction[Any]:
        """Run and validate one ensemble member, retrying recoverable errors once.

        Uses the `_in_member_guard` `ContextVar` to detect nested calls (such
        as the yes/no sub-questions inside a `ConditionalQuestion`): nested
        calls validate their prediction without starting a second retry loop or
        double-counting the member. Top-level calls open a `member_scope`,
        retry up to `MEMBER_TRIES` times unless a terminal `ChainFailed` or
        `asyncio.CancelledError` occurred, and call `note_member_succeeded()`
        on success. Returns the validated `ReasonedPrediction`.
        """
        # Nested sub-forecast inside a conditional question: validate sub-forecast only.
        if _in_member_guard.get():
            result = await super()._make_prediction(question, research)  # type: ignore[misc]
            if not isinstance(question, ConditionalQuestion):
                self._validate_member_result(result, question)
            return result

        token = _in_member_guard.set(True)
        try:
            with member_scope():
                for attempt in range(1, MEMBER_TRIES + 1):
                    if attempt >= MEMBER_TRIES:
                        note_last_try()
                    try:
                        result = await super()._make_prediction(question, research)  # type: ignore[misc]
                        if not isinstance(question, ConditionalQuestion):
                            self._validate_member_result(result, question)
                        note_member_succeeded()
                        return result
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        if attempt >= MEMBER_TRIES or terminal_failure() is not None:
                            raise
                        note_member_retry(exc)
                raise RuntimeError("Unreachable member retry loop exit")
        finally:
            _in_member_guard.reset(token)

    @staticmethod
    def _validate_member_result(
        result: ReasonedPrediction[Any], question: MetaculusQuestion
    ) -> None:
        """Convert one member's prediction to a payload and raise `InvalidForecast` if invalid."""
        payload = prediction_to_payload(result.prediction_value, question)
        if payload is None:
            raise InvalidForecast("Member prediction produced no payload")
        problems = payload_problems(payload, question_snapshot(question))
        if problems:
            raise InvalidForecast("; ".join(problems))

    def configure_runtime(
        self,
        *,
        pool: ModelPool,
        max_questions: int | None = None,
        max_calls_per_question: int = 150,
        members_to_stop_rounds: int = 3,
        research_budget_s: float = RESEARCH_BUDGET_S,
        question_budget_s: float = QUESTION_BUDGET_S,
        utc_now: Callable[[], datetime] | None = None,
    ) -> None:
        """Attach the shared `ModelPool`, runtime budgets, and optional test clocks."""
        self._model_pool = pool
        self._clock_fn = pool.clock
        self._utc_now_fn = utc_now
        self.max_questions = max_questions
        self._max_calls_per_question = max_calls_per_question
        self._members_to_stop_rounds = members_to_stop_rounds
        self._research_budget_s = research_budget_s
        self._question_budget_s = question_budget_s

    def set_call_limit(self, max_calls: int) -> None:
        """Set the model calls allowed for each question from now on.

        Raises `ValueError` if `max_calls` is below 1.
        """
        if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 1:
            raise ValueError(f"max_calls must be an integer >= 1, got {max_calls!r}")
        self._max_calls_per_question = max_calls

    @property
    def money_alarms(self) -> list[dict[str, Any]]:
        """Return any money alarms recorded on the bot's shared `ModelPool`."""
        if self._model_pool is None:
            return []
        return list(self._model_pool.money_alarms)


class RoboBot(QuestionGuardMixin, ForecastLogMixin, MemberGuardMixin, FallTemplateBot2026):
    """Forecasting bot combining runtime guards, forecast logging, and the template bot.

    Mixin order matters: `QuestionGuardMixin` runs first (queueing, lock,
    research fallback), then `ForecastLogMixin` records the run and question,
    then `MemberGuardMixin` runs pre-checks, scopes, and member retries around
    `FallTemplateBot2026`.
    """


def _bot_runtime_sources() -> list[Path]:
    runtime_dir = Path(__file__).resolve().parent
    return sorted(p for p in runtime_dir.glob("*.py") if p.is_file())


def build_bot(
    *,
    profile: Profile,
    run_metadata: Mapping[str, Any],
    publish: bool,
    reforecast: bool,
    max_questions: int | None,
    store: ForecastLogStore,
    run_label: str,
    gate: SpendingGate | None = None,
) -> RoboBot | AgentBot:
    """Build a configured bot from a resolved `Profile` with guards and logging enabled.

    Called by `run_bot.main()`. Dispatches agent profiles to `build_agent_bot()`
    and template profiles to `RoboBot`. Wires a single shared `ModelPool`, a
    `GuardedMetaculusClient`, `ResilientLlm` instances for configured roles,
    sets `variant = profile.name`, and attaches `run_metadata` for `run_started`.
    `gate` allows paid models and works only with agent profiles; a template
    profile with a gate raises `ValueError`.
    """
    if profile.engine == "agent":
        from bot_runtime.agent_bot import build_agent_bot

        return build_agent_bot(
            profile=profile,
            run_metadata=run_metadata,
            publish=publish,
            reforecast=reforecast,
            max_questions=max_questions,
            store=store,
            run_label=run_label,
            gate=gate,
        )

    if gate is not None:
        raise ValueError("Paid models need an agent profile")
    pool = ModelPool()
    client = GuardedMetaculusClient()
    llms: dict[str, Any] = {
        "default": ResilientLlm(
            "default", profile.forecast, pool, temperature=profile.forecast_temperature
        ),
        "parser": ResilientLlm(
            "parser", profile.parser, pool, temperature=profile.parser_temperature
        ),
        "summarizer": ResilientLlm(
            "summarizer", profile.parser, pool, temperature=profile.parser_temperature
        ),
        "researcher": profile.researcher,
    }
    bot = RoboBot(
        research_reports_per_question=1,
        predictions_per_research_report=profile.members,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=not reforecast,
        enable_summarize_research=False,
        extra_metadata_in_explanation=False,
        required_successful_predictions=REQUIRED_SUCCESSFUL_PREDICTIONS,
        llms=llms,
        metaculus_client=client,
    )
    bot.configure_runtime(
        pool=pool,
        max_questions=max_questions,
        max_calls_per_question=30 * profile.members,
        members_to_stop_rounds=required_members(profile.members),
    )
    bot.run_metadata = dict(run_metadata)
    bot.enable_forecast_log(
        store,
        variant=profile.name,
        run_label=run_label,
        extra_sources=_bot_runtime_sources(),
    )
    return bot
