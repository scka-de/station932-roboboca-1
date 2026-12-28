"""Resilient LLM wrapper with fallback chains, rate pacing, and circuit breakers.

Called by `bot_runtime.bot` to build the `default`, `parser`, and `summarizer`
models passed to the forecasting framework.

Concurrency and scopes:
    Ensemble members run concurrently with Python's `asyncio`, where one event
    loop switches between `async` coroutines while they `await` network I/O or
    sleeps. Because concurrent coroutines share one process, module globals
    would collide. This module uses `ContextVar` (context-local variables):
    each `asyncio` task inherits its own isolated value.

    The `question_scope` and `member_scope` context managers set these
    `ContextVar` values on entry and always reset them in a `finally` block.
    Deeply nested LLM calls can then read the active question deadline, call
    budget, and member failure state without changing third-party signatures.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random as _random
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from forecasting_tools.ai_models.ai_utils.response_types import TextTokenCostResponse
from forecasting_tools.ai_models.general_llm import GeneralLlm, ModelInputType

from bot_runtime.failures import (
    BadReply,
    FailureKind,
    check_reply,
    classify,
    extract_http_status,
    native_finish_reason,
    server_retry_hint,
    wait_seconds,
)
from bot_runtime.settings import (
    BREAKER_COOLDOWN_S,
    BREAKER_THRESHOLD,
    DAILY_QUOTA_COOLDOWN_S,
    LINK_BUDGET_S,
    MIN_ATTEMPT_BUDGET_S,
    ROUND_MIN_TIME_AFTER_WAIT_S,
    ROUND_WAITS_S,
    TOKEN_WINDOW_S,
    ModelLink,
)
from bot_runtime.spending import Refusal, SpendingGate
from forecast_log.recorder import RecordingLlm, record_event, record_llm_call
from forecast_log.records import LlmCall

logger = logging.getLogger(__name__)

_BREAKER_KINDS = frozenset(
    {
        FailureKind.RATE_LIMIT,
        FailureKind.SERVER,
        FailureKind.TIMEOUT,
        FailureKind.CONNECTION,
        FailureKind.IN_BAND_ERROR,
    }
)


# A server failure with one of these statuses gave no output, and OpenRouter does not charge for it.
_UNCHARGED_SERVER_STATUS = frozenset({500, 502, 503, 529})
_UNCHARGED_KINDS = frozenset(
    {FailureKind.RATE_LIMIT, FailureKind.DAILY_QUOTA, FailureKind.REJECTED}
)
_ALARM_MARGIN_USD = 0.01


class ChainFailed(RuntimeError):
    """Base error for a terminal LLM chain failure within an ensemble member.

    Once raised inside a `member_scope`, the member stops retrying so follow-up
    steps (such as parsing) do not waste extra calls.
    """


class AllModelsFailed(ChainFailed):
    """Raised when every link in the model chain failed across all allowed rounds."""


class DeadlineExceeded(ChainFailed):
    """Raised when the active question's time deadline is exhausted."""


class CallBudgetExceeded(ChainFailed):
    """Raised when the active question's maximum LLM call count is reached."""


@dataclass
class _QuestionScope:
    deadline_at: float
    max_calls: int
    members_to_stop_rounds: int
    clock: Callable[[], float]
    calls_made: int = 0
    spent_usd: float = 0.0
    caps_reported: set[str] = field(default_factory=set)
    successful_members: int = 0
    _round_waiters: list[asyncio.Future[None]] = field(default_factory=list)


@dataclass
class _MemberScope:
    terminal: ChainFailed | None = None
    last_try: bool = False
    held_early: Any = None


@dataclass
class _AttemptMeta:
    response_model: str | None = None
    provider: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    reported_cost_usd: float | None = None
    reply_text: str | None = None


_current_question_scope: ContextVar[_QuestionScope | None] = ContextVar(
    "_current_question_scope", default=None
)
_current_member_scope: ContextVar[_MemberScope | None] = ContextVar(
    "_current_member_scope", default=None
)
_current_attempt_meta: ContextVar[_AttemptMeta | None] = ContextVar(
    "_current_attempt_meta", default=None
)


@contextmanager
def question_scope(
    deadline_s: float,
    max_calls: int,
    *,
    members_to_stop_rounds: int,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[None]:
    """Bind a question's time deadline, call cap, and round threshold to the current async context.

    Called by `MemberGuardMixin._run_individual_question` around one question.
    Stores a shared `_QuestionScope` in a `ContextVar` so every `async` task
    spawned for that question sees the same deadline, call counter, and
    succeeded-member count, then restores the prior context on exit.
    """
    scope = _QuestionScope(
        deadline_at=clock() + deadline_s,
        max_calls=max_calls,
        members_to_stop_rounds=members_to_stop_rounds,
        clock=clock,
    )
    token = _current_question_scope.set(scope)
    try:
        yield
    finally:
        _current_question_scope.reset(token)


@contextmanager
def member_scope() -> Iterator[None]:
    """Isolate terminal-failure tracking for one ensemble member.

    Called by `MemberGuardMixin._make_prediction`. Sets a per-task `ContextVar`
    so concurrent sibling members never overwrite each other's failure state,
    and resets the variable when the member exits.
    """
    token = _current_member_scope.set(_MemberScope())
    try:
        yield
    finally:
        _current_member_scope.reset(token)


def terminal_failure() -> ChainFailed | None:
    """Return the first `ChainFailed` recorded in the active member scope, or None."""
    scope = _current_member_scope.get()
    return scope.terminal if scope is not None else None


def note_last_try() -> None:
    """Mark the active member scope as being on its final attempt."""
    scope = _current_member_scope.get()
    if scope is not None:
        scope.last_try = True


def another_try_follows() -> bool:
    """Return True when inside a member scope that still has another attempt and no terminal failure."""
    scope = _current_member_scope.get()
    return scope is not None and not scope.last_try and scope.terminal is None


def hold_early(run: Any) -> None:
    """Store an early run in the active member scope for a later attempt; no-op outside a scope."""
    scope = _current_member_scope.get()
    if scope is not None:
        scope.held_early = run


def held_early() -> Any:
    """Return the early run stored by an earlier attempt in the active member scope, or None."""
    scope = _current_member_scope.get()
    return scope.held_early if scope is not None else None


def time_left() -> float:
    """Return seconds left before the active question deadline, or `inf` if unscoped."""
    scope = _current_question_scope.get()
    if scope is None:
        return math.inf
    return max(0.0, scope.deadline_at - scope.clock())


def question_spent_usd() -> float:
    """Return what the active question has cost so far in USD; 0.0 outside a question."""
    scope = _current_question_scope.get()
    return scope.spent_usd if scope is not None else 0.0


def _round_waits() -> Iterator[float]:
    """Yield outage-round wait times, repeating the last one while a deadline exists.

    Without an active question deadline (`time_left()` is infinite), stops after
    the finite `ROUND_WAITS_S` list so standalone calls cannot loop forever.
    """
    yield from ROUND_WAITS_S
    while math.isfinite(time_left()):
        yield ROUND_WAITS_S[-1]


def successful_members() -> int:
    """Return how many ensemble members have succeeded in the active question scope."""
    scope = _current_question_scope.get()
    return scope.successful_members if scope is not None else 0


def _enough_members_succeeded() -> bool:
    scope = _current_question_scope.get()
    return scope is not None and scope.successful_members >= scope.members_to_stop_rounds


def note_member_succeeded() -> None:
    """Record one succeeded ensemble member and wake siblings waiting for another round.

    Called by `MemberGuardMixin._make_prediction` after a member validates.
    Once the active scope's `members_to_stop_rounds` threshold is reached,
    resolves every pending `asyncio.Future` in the question scope so stalled
    siblings stop sleeping immediately instead of holding up aggregation.
    """
    scope = _current_question_scope.get()
    if scope is None:
        return
    scope.successful_members += 1
    if scope.successful_members >= scope.members_to_stop_rounds:
        waiters = list(scope._round_waiters)
        scope._round_waiters.clear()
        for fut in waiters:
            if not fut.done():
                fut.set_result(None)


def _record_terminal(exc: ChainFailed) -> ChainFailed:
    scope = _current_member_scope.get()
    if scope is not None and scope.terminal is None:
        scope.terminal = exc
    return exc


def estimate_prompt_tokens(prompt: ModelInputType) -> int:
    """Return a conservative input token estimate (`ceil(chars / 3)`) for `prompt`.

    Used before calling a model so `ModelPool` can enforce per-minute token
    windows and skip links whose budget is smaller than a single prompt.
    """
    if isinstance(prompt, str):
        chars = len(prompt)
    elif isinstance(prompt, list):
        chars = sum(len(str(item.get("content", ""))) for item in prompt if isinstance(item, dict))
    else:
        chars = len(str(prompt))
    return math.ceil(chars / 3)


@dataclass
class _GroupState:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_start: float | None = None
    token_window: deque[tuple[float, int]] = field(default_factory=deque)
    skip_until: float = 0.0
    probing: bool = False


@dataclass
class _ModelBreaker:
    consecutive_giveups: int = 0
    failed_turns: int = 0
    skip_until: float = 0.0
    probing: bool = False


@dataclass
class _TurnState:
    link_idx: int
    link: ModelLink
    chain_link: ChainLink
    attempt: int = 0
    link_used: float = 0.0
    ready_at: float | None = None


def turn_groups(links: Sequence[ModelLink]) -> list[list[int]]:
    """Positions of `links` grouped for taking turns.

    Free links at the start of the chain that are retried in rounds form one
    group when they have at least two different limit groups. Every other link
    is alone.
    """
    prefix: list[int] = []
    for idx, link in enumerate(links):
        if link.retry_in_rounds and link.access == "free":
            prefix.append(idx)
        else:
            break
    if len({links[i].limit_group for i in prefix}) >= 2:
        return [prefix, *([i] for i in range(len(prefix), len(links)))]
    return [[i] for i in range(len(links))]


class ModelPool:
    """Shared coordinator for rate pacing and circuit breakers across all roles.

    One `ModelPool` is shared by `default`, `parser`, and `summarizer` chains
    in a run. It spaces out the start of requests in each `limit_group`: an
    `asyncio.Lock` makes callers take turns to get a start slot, but once started,
    several requests can wait for their replies at the same time. It also tracks
    per-model and per-group cooldowns after outages or daily-quota hits. When
    the run may use paid models it also carries their `SpendingGate`.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        random: Callable[[], float] = _random.random,
        gate: SpendingGate | None = None,
    ) -> None:
        self.gate = gate
        self.paid_refusal_logged = False
        self.clock = clock
        self.sleep = sleep
        self.random = random
        self._groups: dict[str, _GroupState] = {}
        self._breakers: dict[str, _ModelBreaker] = {}
        self._cost_blocked_models: set[str] = set()
        self.money_alarms: list[dict[str, Any]] = []
        self._use_native_timeout = sleep is asyncio.sleep

    def is_cost_blocked(self, model: str) -> bool:
        """Return True if `model` triggered a money alarm and is blocked for this run."""
        return model in self._cost_blocked_models

    def record_money_alarm(self, model: str, *, usd: float, reason: str) -> None:
        """Block `model` for the rest of this run and record the alarm."""
        self._cost_blocked_models.add(model)
        self.money_alarms.append({"model": model, "usd": usd, "reason": reason})

    def _group(self, limit_group: str) -> _GroupState:
        state = self._groups.get(limit_group)
        if state is None:
            state = _GroupState()
            self._groups[limit_group] = state
        return state

    def _breaker(self, model: str) -> _ModelBreaker:
        state = self._breakers.get(model)
        if state is None:
            state = _ModelBreaker()
            self._breakers[model] = state
        return state

    def is_skipped(self, link: ModelLink) -> bool:
        """Return True if the link's model or limit group is cooling down or being probed."""
        now = self.clock()
        group = self._group(link.limit_group)
        if group.skip_until > 0.0 and (now < group.skip_until or group.probing):
            return True
        breaker = self._breaker(link.model)
        return breaker.skip_until > 0.0 and (now < breaker.skip_until or breaker.probing)

    def _try_claim_probe(self, link: ModelLink) -> tuple[bool, bool, bool]:
        """Atomically check cooldowns and claim a single half-open probe slot if due.

        Because this method contains no `await`, single-threaded `asyncio` runs
        it without interruption, ensuring at most one coroutine probes a
        cooled-down model or group at a time. Returns `(allowed, model_probe,
        group_probe)`.
        """
        now = self.clock()
        group = self._group(link.limit_group)
        breaker = self._breaker(link.model)

        group_probe = False
        if group.skip_until > 0.0:
            if now < group.skip_until or group.probing:
                return False, False, False
            group_probe = True

        model_probe = False
        if breaker.skip_until > 0.0:
            if now < breaker.skip_until or breaker.probing:
                return False, False, False
            model_probe = True

        if group_probe:
            group.probing = True
        if model_probe:
            breaker.probing = True
        return True, model_probe, group_probe

    def release_probe(self, link: ModelLink, *, model_probe: bool, group_probe: bool) -> None:
        if model_probe:
            self._breaker(link.model).probing = False
        if group_probe:
            self._group(link.limit_group).probing = False

    def record_success(self, link: ModelLink) -> None:
        """Reset failure counters and close any open circuit breaker for `link`."""
        breaker = self._breaker(link.model)
        breaker.consecutive_giveups = 0
        breaker.failed_turns = 0
        breaker.skip_until = 0.0
        breaker.probing = False
        group = self._group(link.limit_group)
        group.skip_until = 0.0
        group.probing = False

    def record_daily_quota(
        self, link: ModelLink, *, model_probe: bool = False, group_probe: bool = False
    ) -> None:
        """Put the entire `limit_group` into daily-quota cooldown after a per-day 429."""
        now = self.clock()
        group = self._group(link.limit_group)
        group.skip_until = now + DAILY_QUOTA_COOLDOWN_S
        group.probing = False
        if model_probe:
            self._breaker(link.model).probing = False

    def record_probe_failure(
        self,
        link: ModelLink,
        kind: FailureKind,
        *,
        model_probe: bool,
        group_probe: bool,
    ) -> None:
        """Finish a failed half-open probe and re-open the cooldown on outage errors."""
        now = self.clock()
        if kind == FailureKind.DAILY_QUOTA:
            self.record_daily_quota(link, model_probe=model_probe, group_probe=group_probe)
            return
        if group_probe:
            group = self._group(link.limit_group)
            group.probing = False
            if kind in _BREAKER_KINDS:
                group.skip_until = now + DAILY_QUOTA_COOLDOWN_S
        if model_probe:
            breaker = self._breaker(link.model)
            breaker.probing = False
            if kind in _BREAKER_KINDS:
                breaker.skip_until = now + BREAKER_COOLDOWN_S

    def record_link_giveup(self, link: ModelLink, kind: FailureKind) -> None:
        """Count a link give-up and open the model breaker after `BREAKER_THRESHOLD` in a row."""
        if kind == FailureKind.DAILY_QUOTA:
            self.record_daily_quota(link)
            return
        if kind not in _BREAKER_KINDS:
            return
        breaker = self._breaker(link.model)
        breaker.consecutive_giveups += 1
        if breaker.consecutive_giveups >= BREAKER_THRESHOLD:
            breaker.skip_until = self.clock() + BREAKER_COOLDOWN_S

    def record_failed_turn(
        self, link: ModelLink, kind: FailureKind, *, whole: bool = False
    ) -> None:
        """Count a failed attempt of a link that takes turns, also across calls, and put it aside after too many in a row."""
        if kind not in _BREAKER_KINDS:
            return
        step = link.attempts if (whole or kind == FailureKind.TIMEOUT) else 1
        breaker = self._breaker(link.model)
        breaker.failed_turns += step
        if breaker.failed_turns >= BREAKER_THRESHOLD * link.attempts:
            breaker.failed_turns = 0
            breaker.skip_until = self.clock() + BREAKER_COOLDOWN_S

    async def wait_for_pacing(
        self,
        link: ModelLink,
        est_tokens: int,
        *,
        check_breaker: bool,
    ) -> tuple[bool, bool, bool]:
        """Reserve a rate-limit slot for `link`, sleeping asynchronously if needed.

        Uses the group's `asyncio.Lock` so concurrent callers wait in line
        without blocking other limit groups. Waits until both `min_interval_s`
        and the 60-second `tokens_per_minute` window allow the call, then
        re-checks the circuit breaker when `check_breaker` is True.

        Returns `(proceed, model_probe, group_probe)`. When `proceed` is False,
        no pacing slot was consumed. Raises `DeadlineExceeded` if the wait
        would exceed the active question deadline.
        """
        group = self._group(link.limit_group)
        async with group.lock:
            while True:
                now = self.clock()
                while group.token_window and (now - group.token_window[0][0]) >= TOKEN_WINDOW_S:
                    group.token_window.popleft()

                wait_interval = 0.0
                if group.last_start is not None:
                    wait_interval = max(0.0, (group.last_start + link.min_interval_s) - now)

                wait_tokens = 0.0
                if link.tokens_per_minute is not None:
                    used = sum(tok for _, tok in group.token_window)
                    if used + est_tokens > link.tokens_per_minute:
                        remaining = used
                        expire_at = now
                        for started_t, tok in group.token_window:
                            remaining -= tok
                            expire_at = started_t + TOKEN_WINDOW_S
                            if remaining + est_tokens <= link.tokens_per_minute:
                                break
                        wait_tokens = max(0.0, expire_at - now)

                wait = max(wait_interval, wait_tokens)
                if wait <= 0.0:
                    if time_left() <= 0.0:
                        raise DeadlineExceeded("Question deadline reached during pacing")
                    if check_breaker:
                        allowed, model_probe, group_probe = self._try_claim_probe(link)
                        if not allowed:
                            return False, False, False
                    else:
                        model_probe = False
                        group_probe = False
                    group.last_start = now
                    if link.tokens_per_minute is not None:
                        group.token_window.append((now, est_tokens))
                    return True, model_probe, group_probe

                left = time_left()
                if wait >= left:
                    raise DeadlineExceeded(
                        f"Pacing wait ({wait:.1f}s) exceeds remaining question deadline ({left:.1f}s)"
                    )
                await self.sleep(wait)

    async def run_with_timeout(self, timeout_s: float, coro: Awaitable[Any]) -> Any:
        """Await `coro` with a hard limit of `timeout_s` seconds.

        Uses `asyncio.timeout` in production, or races `coro` against the
        injected `self.sleep` so tests can simulate timeouts on a fake clock.
        Cancels any unfinished task cleanly. Returns the coroutine's result, or
        raises `TimeoutError` if the budget expires.
        """
        if timeout_s <= 0.0:
            if asyncio.iscoroutine(coro):
                coro.close()
            raise TimeoutError("Attempt timeout budget is exhausted")

        if self._use_native_timeout:
            async with asyncio.timeout(timeout_s):
                return await coro

        call_task = asyncio.ensure_future(coro)
        timer_task = asyncio.ensure_future(self.sleep(timeout_s))
        try:
            done, _ = await asyncio.wait(
                {call_task, timer_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if call_task in done:
                timer_task.cancel()
                with suppress(BaseException):
                    await timer_task
                return call_task.result()
            call_task.cancel()
            with suppress(BaseException):
                await call_task
            raise TimeoutError(f"Attempt timed out after {timeout_s:.1f}s")
        except asyncio.CancelledError:
            call_task.cancel()
            timer_task.cancel()
            raise


class ChainLink(GeneralLlm):
    """Single-attempt `GeneralLlm` for one slot in a `ResilientLlm` fallback chain.

    Hooks into `_call_litellm` to capture provider metadata into the active
    `_current_attempt_meta` `ContextVar` and validate replies via `check_reply`
    before the base class discards finish reasons.
    """

    async def _call_litellm_dropping_deprecated_temperature(self, prompt: ModelInputType) -> Any:
        # Never mutate self.litellm_kwargs because concurrent calls share this link.
        return await self._call_litellm(prompt)

    async def _call_litellm(self, prompt: ModelInputType) -> Any:
        """Call LiteLLM, record reply metadata into the attempt ContextVar, and validate.

        Raises `BadReply` when `check_reply` rejects an empty, truncated,
        blocked, or in-band-error HTTP-200 response.
        """
        response = await super()._call_litellm(prompt)
        meta = _current_attempt_meta.get()
        if meta is not None:
            meta.response_model = getattr(response, "model", None)
            extra = getattr(response, "model_extra", None)
            if isinstance(extra, dict):
                prov = extra.get("provider")
                if isinstance(prov, str):
                    meta.provider = prov
            usage = getattr(response, "usage", None)
            if usage is not None:
                pt = getattr(usage, "prompt_tokens", None)
                ct = getattr(usage, "completion_tokens", None)
                meta.prompt_tokens = (
                    int(pt) if isinstance(pt, int) and not isinstance(pt, bool) else None
                )
                meta.completion_tokens = (
                    int(ct) if isinstance(ct, int) and not isinstance(ct, bool) else None
                )
                details = getattr(usage, "completion_tokens_details", None)
                if details is not None:
                    rt = (
                        details.get("reasoning_tokens")
                        if isinstance(details, dict)
                        else getattr(details, "reasoning_tokens", None)
                    )
                    if isinstance(rt, int) and not isinstance(rt, bool):
                        meta.reasoning_tokens = rt
                raw_cost = getattr(usage, "cost", None)
                if raw_cost is None:
                    usage_extra = getattr(usage, "model_extra", None)
                    if isinstance(usage_extra, dict):
                        raw_cost = usage_extra.get("cost")
                if (
                    isinstance(raw_cost, (int, float))
                    and not isinstance(raw_cost, bool)
                    and math.isfinite(raw_cost)
                    and raw_cost >= 0.0
                ):
                    meta.reported_cost_usd = float(raw_cost)
            choices = getattr(response, "choices", None)
            if choices:
                choice = choices[0]
                native_fr = native_finish_reason(choice)
                fr = getattr(choice, "finish_reason", None)
                meta.finish_reason = native_fr or (str(fr) if fr is not None else None)
                msg = getattr(choice, "message", None)
                content = getattr(msg, "content", None) if msg is not None else None
                if isinstance(content, str) and content:
                    meta.reply_text = content
        check_reply(response)
        return response


class ResilientLlm(RecordingLlm):
    """`RecordingLlm` backed by an ordered fallback chain with pacing and retries.

    Coordinates with a shared `ModelPool` to pace requests, skip unhealthy
    models, fall back across providers, retry Google links in rounds during
    outages, and log every attempt through `forecast_log.recorder.record_llm_call`.
    """

    def __init__(
        self,
        role: str,
        links: Sequence[ModelLink],
        pool: ModelPool,
        *,
        temperature: float,
        take_turns: bool = False,
    ) -> None:
        """Build a chain for `role` over `links`.

        Raises `ValueError` for an empty chain and for a paid link without a
        `SpendingGate` that holds a key: LiteLLM would otherwise silently pay
        with `OPENROUTER_API_KEY`, which none of our caps watches.
        """
        if not links:
            raise ValueError("ResilientLlm requires at least one ModelLink")
        for link in links:
            if link.access == "paid" and (pool.gate is None or not pool.gate.api_key):
                raise ValueError(f"Paid model link {link.model!r} needs a spending gate with a key")
        self.role = role
        self.links = tuple(links)
        self.pool = pool
        self.temperature = temperature
        self.take_turns = take_turns
        chain_links: list[ChainLink] = []
        for link in self.links:
            link_kwargs = self._request_options(link)
            eff_temp = temperature if link.send_temperature else None
            cl = ChainLink(
                model=link.model,
                temperature=eff_temp,
                timeout=link.timeout_s,
                allowed_tries=1,
                **link_kwargs,
            )
            if not link.send_temperature:
                cl.litellm_kwargs.pop("temperature", None)
            chain_links.append(cl)
        self._chain_links = tuple(chain_links)
        first = self.links[0]
        super().__init__(
            model=first.model,
            temperature=temperature if first.send_temperature else None,
            timeout=first.timeout_s,
            allowed_tries=1,
        )

    def _request_options(self, link: ModelLink) -> dict[str, Any]:
        """Return the request fields of `link` beyond model, temperature and timeout.

        A paid request always carries the gate's own key, the highest prices we
        accept, and the wish for services that do not keep or train on the data.
        """
        options: dict[str, Any] = {}
        extra_body: dict[str, Any] = {}
        if link.max_output_tokens is not None:
            options["max_tokens"] = link.max_output_tokens
        if link.access == "paid":
            assert self.pool.gate is not None
            options["api_key"] = self.pool.gate.api_key
            extra_body["provider"] = {
                "max_price": {
                    "prompt": link.max_input_usd_per_m,
                    "completion": link.max_output_usd_per_m,
                },
                "data_collection": "deny",
            }
        if link.reasoning_effort is not None:
            extra_body["reasoning"] = {"effort": link.reasoning_effort}
        if extra_body:
            options["extra_body"] = extra_body
        return options

    def _link_to_dict(self, link: ModelLink) -> dict[str, Any]:
        out: dict[str, Any] = {
            "original_model": link.model,
            "temperature": self.temperature if link.send_temperature else None,
            "max_tokens": link.max_output_tokens,
        }
        if link.reasoning_effort is not None:
            out["reasoning_effort"] = link.reasoning_effort
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize strategy-only fields of the primary link and all fallbacks for config hashing."""
        primary = self._link_to_dict(self.links[0])
        primary["fallbacks"] = [self._link_to_dict(link) for link in self.links[1:]]
        return primary

    def _log_skip(
        self, link_idx: int, link: ModelLink, outcome: str, *, error: str | None = None
    ) -> None:
        record_llm_call(
            LlmCall(
                role=self.role,
                member=None,
                member_try=None,
                model=link.model,
                response_model=None,
                provider=None,
                link=link_idx,
                attempt=0,
                started_at=datetime.now(UTC).isoformat(),
                seconds=0.0,
                outcome=outcome,
                finish_reason=None,
                http_status=None,
                prompt_tokens=None,
                completion_tokens=None,
                reply_sha256=None,
                error=error,
            ),
            reply_text=None,
        )

    def _reserve_money(self, link: ModelLink, prompt: ModelInputType) -> float | Refusal:
        """Ask the gate for the highest price of this call; free links need nothing.

        A refusal is written once per question and cap as `spending_stopped`.
        """
        gate = self.pool.gate
        if link.access != "paid" or gate is None:
            return 0.0
        result = gate.reserve(link, prompt, question_usd=question_spent_usd())
        if isinstance(result, Refusal):
            self._record_spending_stop(result, result.describe())
        return result

    def _record_spending_stop(self, refusal: Refusal, text: str) -> None:
        scope = _current_question_scope.get()
        if scope is not None:
            if refusal.cap in scope.caps_reported:
                return
            scope.caps_reported.add(refusal.cap)
        logger.warning("Paid call stopped: %s", text)
        record_event(
            "spending_stopped",
            {
                "stage": "call",
                "cap": refusal.cap,
                "needed_usd": refusal.needed_usd,
                "left_usd": refusal.left_usd,
                "text": text,
            },
        )

    def _log_refusal(
        self,
        link_idx: int,
        link: ModelLink,
        refusal: Refusal,
        link_failures: list[str],
        observed_kinds: set[FailureKind],
    ) -> None:
        """Log a paid call that the gate stopped, and make sure no outage round waits for it."""
        self._log_skip(
            link_idx,
            link,
            "skipped_budget",
            error=(
                f"{refusal.describe()}: needed ${refusal.needed_usd:.6f}, "
                f"left ${refusal.left_usd:.6f}"
            ),
        )
        link_failures.append(f"{link.model}:skipped_budget")
        observed_kinds.clear()

    def _settle_paid_cost(
        self,
        link: ModelLink,
        meta: _AttemptMeta,
        reservation: float,
        error: BaseException | None,
    ) -> tuple[float, str]:
        """Charge one finished paid call to the run and the question; returns `(usd, cost_source)`.

        Without a reported cost the whole reservation counts, except for
        failures that OpenRouter does not charge. Also handles its two special
        answers: 402 closes the gate for the run, and any other refusal of the
        request is written once per run as `paid_model_refused`.
        """
        gate = self.pool.gate
        assert gate is not None
        kind = classify(error) if isinstance(error, Exception) else None
        status = extract_http_status(error) if error is not None else None
        usd, source = gate.settle(
            reservation,
            reported_usd=meta.reported_cost_usd,
            not_charged=kind in _UNCHARGED_KINDS
            or (kind == FailureKind.SERVER and status in _UNCHARGED_SERVER_STATUS),
        )
        scope = _current_question_scope.get()
        if scope is not None:
            scope.spent_usd += usd

        if source == "reported" and usd > reservation + _ALARM_MARGIN_USD:
            reason = f"cost above the reservation of {reservation:.6f} USD"
            logger.error("MONEY_ALARM model=%s usd=%.6f reason=%s", link.model, usd, reason)
            self.pool.record_money_alarm(link.model, usd=usd, reason=reason)
            record_event("money_alarm", {"model": link.model, "usd": usd, "reason": reason})
        if status == 402:
            gate.key_refused()
            self._record_spending_stop(
                Refusal("key", reservation, 0.0),
                "OpenRouter answered 402: key limit or account balance",
            )
        elif kind == FailureKind.REJECTED and not self.pool.paid_refusal_logged:
            self.pool.paid_refusal_logged = True
            record_event("paid_model_refused", {"model": link.model, "http_status": status})
        return usd, source

    def _consume_call_budget(self) -> None:
        """Increment the question's call count or raise `CallBudgetExceeded` at the cap."""
        scope = _current_question_scope.get()
        if scope is None:
            return
        if scope.calls_made >= scope.max_calls:
            raise _record_terminal(
                CallBudgetExceeded(f"Question call budget exhausted ({scope.max_calls} calls)")
            )
        scope.calls_made += 1

    def _resolve_non_paid_cost(
        self,
        link: ModelLink,
        meta: _AttemptMeta,
        *,
        answered_or_http200: bool,
    ) -> tuple[float | None, str | None]:
        """Classify cost for a non-paid link and fire a money alarm if any cost > 0 was charged."""
        reported = meta.reported_cost_usd
        if reported is not None:
            if reported == 0.0:
                return 0.0, "free"
            reason = f"non-paid link ({link.access}) reported cost {reported:.6f} USD"
            logger.error("MONEY_ALARM model=%s usd=%.6f reason=%s", link.model, reported, reason)
            self.pool.record_money_alarm(link.model, usd=reported, reason=reason)
            record_event("money_alarm", {"model": link.model, "usd": reported, "reason": reason})
            return reported, "reported"
        if answered_or_http200:
            return None, "assumed_free"
        return None, None

    async def _run_single_attempt(
        self,
        *,
        link_idx: int,
        link: ModelLink,
        chain_link: ChainLink,
        attempt: int,
        prompt: ModelInputType,
        attempt_timeout: float,
        reservation: float,
    ) -> TextTokenCostResponse:
        """Execute one timed model attempt, capturing metadata and logging the call.

        Sets a fresh `_AttemptMeta` in a `ContextVar` for this attempt so
        concurrent coroutines never mix response metadata, resets it in
        `finally`, logs the call as `ok` or a `FailureKind`, and re-raises any
        error. A paid call is charged on every exit; one that is cancelled, as
        the agent's own time limit does, is logged as `cancelled` first.
        """
        paid = link.access == "paid"
        meta = _AttemptMeta()
        token = _current_attempt_meta.set(meta)
        started_at = datetime.now(UTC).isoformat()
        t0 = self.pool.clock()
        try:
            response: TextTokenCostResponse = await self.pool.run_with_timeout(
                attempt_timeout,
                chain_link._mockable_direct_call_to_model(prompt),
            )
        except asyncio.CancelledError as exc:
            if paid:
                cost_usd, cost_source = self._settle_paid_cost(link, meta, reservation, exc)
                record_llm_call(
                    LlmCall(
                        role=self.role,
                        member=None,
                        member_try=None,
                        model=link.model,
                        response_model=meta.response_model,
                        provider=meta.provider,
                        link=link_idx,
                        attempt=attempt,
                        started_at=started_at,
                        seconds=max(0.0, self.pool.clock() - t0),
                        outcome="cancelled",
                        finish_reason=meta.finish_reason,
                        http_status=None,
                        prompt_tokens=meta.prompt_tokens,
                        completion_tokens=meta.completion_tokens,
                        reply_sha256=None,
                        error="cancelled before the reply was used",
                        cost_usd=cost_usd,
                        cost_source=cost_source,
                        reasoning_tokens=meta.reasoning_tokens,
                    ),
                    reply_text=meta.reply_text,
                )
            raise
        except Exception as exc:
            elapsed = max(0.0, self.pool.clock() - t0)
            kind = classify(exc)
            http_status = extract_http_status(exc)
            if paid:
                cost_usd, cost_source = self._settle_paid_cost(link, meta, reservation, exc)
            else:
                cost_usd, cost_source = self._resolve_non_paid_cost(
                    link, meta, answered_or_http200=isinstance(exc, BadReply)
                )
            record_llm_call(
                LlmCall(
                    role=self.role,
                    member=None,
                    member_try=None,
                    model=link.model,
                    response_model=meta.response_model,
                    provider=meta.provider,
                    link=link_idx,
                    attempt=attempt,
                    started_at=started_at,
                    seconds=elapsed,
                    outcome=kind.value,
                    finish_reason=meta.finish_reason,
                    http_status=http_status,
                    prompt_tokens=meta.prompt_tokens,
                    completion_tokens=meta.completion_tokens,
                    reply_sha256=None,
                    error=f"{type(exc).__name__}: {exc}",
                    cost_usd=cost_usd,
                    cost_source=cost_source,
                    reasoning_tokens=meta.reasoning_tokens,
                ),
                reply_text=meta.reply_text,
            )
            raise
        else:
            elapsed = max(0.0, self.pool.clock() - t0)
            if paid:
                cost_usd, cost_source = self._settle_paid_cost(link, meta, reservation, None)
            else:
                cost_usd, cost_source = self._resolve_non_paid_cost(
                    link, meta, answered_or_http200=True
                )
            record_llm_call(
                LlmCall(
                    role=self.role,
                    member=None,
                    member_try=None,
                    model=link.model,
                    response_model=meta.response_model or response.model,
                    provider=meta.provider or response.serving_provider,
                    link=link_idx,
                    attempt=attempt,
                    started_at=started_at,
                    seconds=elapsed,
                    outcome="ok",
                    finish_reason=meta.finish_reason,
                    http_status=200,
                    prompt_tokens=meta.prompt_tokens
                    if meta.prompt_tokens is not None
                    else response.prompt_tokens_used,
                    completion_tokens=meta.completion_tokens
                    if meta.completion_tokens is not None
                    else response.completion_tokens_used,
                    reply_sha256=None,
                    error=None,
                    cost_usd=cost_usd,
                    cost_source=cost_source,
                    reasoning_tokens=meta.reasoning_tokens,
                ),
                reply_text=response.data or meta.reply_text,
            )
            return response
        finally:
            _current_attempt_meta.reset(token)

    async def _sleep_for_round(self, wait_s: float) -> None:
        """Sleep asynchronously before another outage round, waking early if enough members pass.

        Registers an `asyncio.Future` on the active question scope and races it
        against `self.pool.sleep(wait_s)` so `note_member_succeeded()` can wake
        this task immediately when `members_to_stop_rounds` is reached.
        """
        scope = _current_question_scope.get()
        if scope is None:
            await self.pool.sleep(wait_s)
            return
        if scope.successful_members >= scope.members_to_stop_rounds:
            return

        loop = asyncio.get_running_loop()
        wake_fut: asyncio.Future[None] = loop.create_future()
        scope._round_waiters.append(wake_fut)
        sleep_task = asyncio.ensure_future(self.pool.sleep(wait_s))
        try:
            done, _ = await asyncio.wait(
                {sleep_task, wake_fut},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if sleep_task not in done:
                sleep_task.cancel()
                with suppress(BaseException):
                    await sleep_task
        except asyncio.CancelledError:
            sleep_task.cancel()
            raise
        finally:
            if wake_fut in scope._round_waiters:
                scope._round_waiters.remove(wake_fut)

    async def _run_turn(
        self,
        state: _TurnState,
        *,
        prompt: ModelInputType,
        est_tokens: int,
        in_group: bool,
        skipped_by_breaker: list[tuple[int, ModelLink, ChainLink]],
        link_failures: list[str],
        observed_kinds: set[FailureKind],
    ) -> tuple[TextTokenCostResponse | None, bool, DeadlineExceeded | None]:
        """Run one attempt turn for `state` inside `_walk_links`.

        Shared by solo links and turn-taking groups. Handles backoff sleep,
        pacing, circuit-breaker probe tracking, call budget, the money
        reservation of paid links, attempt timeout, and failure accounting. Returns `(response, keep, deferred_deadline)`.
        """
        link_idx = state.link_idx
        link = state.link
        chain_link = state.chain_link
        state.attempt += 1

        if (LINK_BUDGET_S - state.link_used) < MIN_ATTEMPT_BUDGET_S:
            return None, False, None

        if state.ready_at is not None:
            wait = state.ready_at - self.pool.clock()
            state.ready_at = None
            if wait > 0.0:
                if time_left() <= 0.0:
                    raise _record_terminal(DeadlineExceeded("Question deadline exhausted"))
                if wait >= time_left():
                    return None, False, None
                await self.pool.sleep(wait)

        try:
            proceed, model_probe, group_probe = await self.pool.wait_for_pacing(
                link, est_tokens, check_breaker=True
            )
        except DeadlineExceeded as exc:
            if in_group and time_left() > 0.0:
                return None, False, exc
            raise _record_terminal(exc) from exc

        if not proceed:
            self._log_skip(link_idx, link, "skipped_breaker")
            skipped_by_breaker.append((link_idx, link, chain_link))
            return None, False, None

        if self.pool.is_cost_blocked(link.model):
            self.pool.release_probe(link, model_probe=model_probe, group_probe=group_probe)
            self._log_skip(link_idx, link, "skipped_cost")
            link_failures.append(f"{link.model}:skipped_cost")
            return None, False, None

        is_probe = model_probe or group_probe
        try:
            q_left = time_left()
            if q_left <= 0.0:
                self.pool.release_probe(link, model_probe=model_probe, group_probe=group_probe)
                raise _record_terminal(DeadlineExceeded("Question deadline exhausted"))

            link_left = LINK_BUDGET_S - state.link_used
            if link_left < MIN_ATTEMPT_BUDGET_S:
                self.pool.release_probe(link, model_probe=model_probe, group_probe=group_probe)
                return None, False, None

            try:
                self._consume_call_budget()
            except CallBudgetExceeded:
                self.pool.release_probe(link, model_probe=model_probe, group_probe=group_probe)
                raise

            reservation = self._reserve_money(link, prompt)
            if isinstance(reservation, Refusal):
                self.pool.release_probe(link, model_probe=model_probe, group_probe=group_probe)
                self._log_refusal(link_idx, link, reservation, link_failures, observed_kinds)
                return None, False, None

            attempt_timeout = min(link.timeout_s, link_left, q_left)
            cut_by_deadline = q_left <= link.timeout_s and q_left <= link_left

            call_t0 = self.pool.clock()
            try:
                response = await self._run_single_attempt(
                    link_idx=link_idx,
                    link=link,
                    chain_link=chain_link,
                    attempt=state.attempt,
                    prompt=prompt,
                    attempt_timeout=attempt_timeout,
                    reservation=reservation,
                )
            finally:
                state.link_used += max(0.0, self.pool.clock() - call_t0)
        except asyncio.CancelledError:
            self.pool.release_probe(link, model_probe=model_probe, group_probe=group_probe)
            raise
        except ChainFailed:
            raise
        except Exception as exc:
            kind = classify(exc)
            observed_kinds.add(kind)
            hit_deadline = time_left() <= 0.0 or (cut_by_deadline and kind == FailureKind.TIMEOUT)
            if hit_deadline:
                self.pool.release_probe(link, model_probe=model_probe, group_probe=group_probe)
                raise _record_terminal(DeadlineExceeded("Question deadline exhausted")) from exc

            if is_probe:
                self.pool.record_probe_failure(
                    link,
                    kind,
                    model_probe=model_probe,
                    group_probe=group_probe,
                )
                link_failures.append(f"{link.model}:{kind.value}")
                return None, False, None

            if kind == FailureKind.DAILY_QUOTA:
                self.pool.record_daily_quota(link)
                link_failures.append(f"{link.model}:{kind.value}")
                return None, False, None

            if state.attempt >= link.attempts:
                delay: float | None = None
            elif (
                kind in (FailureKind.TRUNCATED, FailureKind.EMPTY)
                and link.send_temperature
                and self.temperature == 0
            ):
                delay = None
            else:
                hint = server_retry_hint(exc)
                delay = wait_seconds(kind, state.attempt, hint, self.pool.random())

            rem_link = LINK_BUDGET_S - state.link_used
            rem_q = time_left()
            leaving = delay is None or (rem_link - delay) < MIN_ATTEMPT_BUDGET_S or delay >= rem_q
            if in_group:
                self.pool.record_failed_turn(
                    link, kind, whole=leaving and state.attempt < link.attempts
                )
                if leaving:
                    link_failures.append(f"{link.model}:{kind.value}")
                    return None, False, None
            elif leaving:
                self.pool.record_link_giveup(link, kind)
                link_failures.append(f"{link.model}:{kind.value}")
                return None, False, None

            assert delay is not None
            if delay > 0.0:
                state.ready_at = self.pool.clock() + delay
                state.link_used += delay
            return None, True, None
        else:
            self.pool.record_success(link)
            return response, False, None

    async def _walk_links(
        self,
        indexed_links: Sequence[tuple[int, ModelLink, ChainLink]],
        *,
        prompt: ModelInputType,
        est_tokens: int,
    ) -> tuple[TextTokenCostResponse | None, list[str], set[FailureKind]]:
        """Try each link group in order, then give breaker-skipped links one last chance.

        When `self.take_turns` is True, leading free round-retried links with
        distinct limit groups alternate one attempt at a time; every other link
        runs to completion before the next link starts. Returns
        `(response_or_None, failure_summaries, observed_kinds)`. Raises
        `DeadlineExceeded` or `CallBudgetExceeded` if question limits expire.
        """
        skipped_by_breaker: list[tuple[int, ModelLink, ChainLink]] = []
        link_failures: list[str] = []
        observed_kinds: set[FailureKind] = set()
        deferred_deadline: DeadlineExceeded | None = None

        groups = (
            turn_groups([link for _, link, _ in indexed_links])
            if self.take_turns
            else [[i] for i in range(len(indexed_links))]
        )

        for group in groups:
            in_group = len(group) > 1
            active: deque[_TurnState] = deque()
            for pos in group:
                link_idx, link, chain_link = indexed_links[pos]
                if time_left() <= 0.0:
                    raise _record_terminal(DeadlineExceeded("Question deadline exhausted"))

                if self.pool.is_cost_blocked(link.model):
                    self._log_skip(link_idx, link, "skipped_cost")
                    link_failures.append(f"{link.model}:skipped_cost")
                    continue

                if link.tokens_per_minute is not None and est_tokens > link.tokens_per_minute:
                    self._log_skip(link_idx, link, "skipped_too_large")
                    link_failures.append(f"{link.model}:skipped_too_large")
                    continue

                if self.pool.is_skipped(link):
                    self._log_skip(link_idx, link, "skipped_breaker")
                    skipped_by_breaker.append((link_idx, link, chain_link))
                    continue

                active.append(_TurnState(link_idx=link_idx, link=link, chain_link=chain_link))

            while active:
                state = active.popleft()
                response, keep, pacing_deadline = await self._run_turn(
                    state,
                    prompt=prompt,
                    est_tokens=est_tokens,
                    in_group=in_group,
                    skipped_by_breaker=skipped_by_breaker,
                    link_failures=link_failures,
                    observed_kinds=observed_kinds,
                )
                if response is not None:
                    return response, link_failures, observed_kinds
                if pacing_deadline is not None and deferred_deadline is None:
                    deferred_deadline = pacing_deadline
                if keep:
                    active.append(state)

        # Last chance: try each breaker-skipped link once in chain order so the breaker never causes a miss.
        for link_idx, link, chain_link in skipped_by_breaker:
            if time_left() <= 0.0:
                raise _record_terminal(DeadlineExceeded("Question deadline exhausted"))
            if self.pool.is_cost_blocked(link.model):
                self._log_skip(link_idx, link, "skipped_cost")
                link_failures.append(f"{link.model}:skipped_cost")
                continue
            try:
                await self.pool.wait_for_pacing(link, est_tokens, check_breaker=False)
            except DeadlineExceeded as exc:
                raise _record_terminal(exc) from exc
            if self.pool.is_cost_blocked(link.model):
                self._log_skip(link_idx, link, "skipped_cost")
                link_failures.append(f"{link.model}:skipped_cost")
                continue

            q_left = time_left()
            if q_left <= 0.0:
                raise _record_terminal(DeadlineExceeded("Question deadline exhausted"))

            self._consume_call_budget()
            reservation = self._reserve_money(link, prompt)
            if isinstance(reservation, Refusal):
                self._log_refusal(link_idx, link, reservation, link_failures, observed_kinds)
                continue
            attempt_timeout = min(link.timeout_s, LINK_BUDGET_S, q_left)
            cut_by_deadline = q_left <= link.timeout_s and q_left <= LINK_BUDGET_S
            try:
                response = await self._run_single_attempt(
                    link_idx=link_idx,
                    link=link,
                    chain_link=chain_link,
                    attempt=1,
                    prompt=prompt,
                    attempt_timeout=attempt_timeout,
                    reservation=reservation,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                kind = classify(exc)
                observed_kinds.add(kind)
                if time_left() <= 0.0 or (cut_by_deadline and kind == FailureKind.TIMEOUT):
                    raise _record_terminal(DeadlineExceeded("Question deadline exhausted")) from exc
                link_failures.append(f"{link.model}:{kind.value}")
            else:
                self.pool.record_success(link)
                return response, link_failures, observed_kinds

        if deferred_deadline is not None:
            raise _record_terminal(deferred_deadline)

        return None, link_failures, observed_kinds

    async def _invoke_with_request_cost_time_and_token_limits_and_retry(
        self,
        prompt: ModelInputType,
    ) -> TextTokenCostResponse:
        """Run the full fallback chain, then optional Google-only outage rounds.

        Entry point called asynchronously by `GeneralLlm.invoke`. Checks for an
        existing terminal member failure or exhausted deadline first, then walks
        all links once. If every link fails and at least one failure looks
        temporary, it waits and retries only the Google links, in rounds, without
        spending extra OpenRouter quota. Rounds stop when enough members have
        succeeded, when too little time is left, or when the last round had no
        temporary failure.

        Returns a `TextTokenCostResponse`, or raises `DeadlineExceeded`,
        `CallBudgetExceeded`, or `AllModelsFailed` (all subclasses of
        `ChainFailed`).
        """
        existing_terminal = terminal_failure()
        if existing_terminal is not None:
            raise existing_terminal

        if time_left() <= 0.0:
            raise _record_terminal(DeadlineExceeded("Question deadline exhausted"))

        est_tokens = estimate_prompt_tokens(prompt)
        all_indexed = [
            (idx, link, chain_link)
            for idx, (link, chain_link) in enumerate(
                zip(self.links, self._chain_links, strict=True)
            )
        ]
        round_indexed = [item for item in all_indexed if item[1].retry_in_rounds]

        response, link_failures, observed_kinds = await self._walk_links(
            all_indexed, prompt=prompt, est_tokens=est_tokens
        )
        if response is not None:
            return response

        # Additional rounds on links marked retry_in_rounds to ride out transient outages.
        for round_wait in _round_waits():
            if not round_indexed:
                break
            if not (observed_kinds & _BREAKER_KINDS):
                break
            if _enough_members_succeeded():
                break
            if time_left() < round_wait + ROUND_MIN_TIME_AFTER_WAIT_S:
                break

            await self._sleep_for_round(round_wait)

            if _enough_members_succeeded():
                break
            if time_left() <= 0.0:
                raise _record_terminal(DeadlineExceeded("Question deadline exhausted"))

            response, round_failures, observed_kinds = await self._walk_links(
                round_indexed, prompt=prompt, est_tokens=est_tokens
            )
            link_failures.extend(round_failures)
            if response is not None:
                return response

        summary = ", ".join(link_failures) if link_failures else "no links attempted"
        raise _record_terminal(
            AllModelsFailed(f"All models failed for role {self.role}: {summary}")
        )
