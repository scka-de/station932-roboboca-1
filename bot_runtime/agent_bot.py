"""Tool-using forecasting bot (`AgentBot`) wired to the `agent` package and runtime guards.

Called by `bot_runtime.bot.build_bot()` when a profile specifies `engine = "agent"`.
Combines `AgentForecaster` (a `ForecastBot` subclass that delegates every question
type to `agent.loop.run_agent`) with `QuestionGuardMixin`, `ForecastLogMixin`,
and `MemberGuardMixin`.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from forecasting_tools.data_models.forecast_report import ReasonedPrediction
from forecasting_tools.data_models.multiple_choice_report import PredictedOptionList
from forecasting_tools.data_models.numeric_report import NumericDistribution
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    DateQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from forecasting_tools.forecast_bots.forecast_bot import ForecastBot

from agent.confidence import Note, Start, price_level
from agent.fred import FRED_API_NOTICE, FredClient
from agent.limits import AgentLimits
from agent.loop import AgentRun, AgentTexts, load_texts, run_agent
from agent.search import TavilySearch
from agent.second_opinion import SecondOpinion, ask_second_opinion
from agent.tools import Toolbox, build_toolbox
from agent.web import PageReader
from bot_runtime.bot import (
    GuardedMetaculusClient,
    MemberGuardMixin,
    QuestionGuardMixin,
    _bot_runtime_sources,
)
from bot_runtime.profiles import Profile, required_members
from bot_runtime.release import ReleaseFacts, note_release_facts
from bot_runtime.resilient_llm import (
    ModelPool,
    ResilientLlm,
    another_try_follows,
    held_early,
    hold_early,
    member_scope,
    question_spent_usd,
    time_left,
)
from bot_runtime.settings import REQUIRED_SUCCESSFUL_PREDICTIONS, ModelLink
from bot_runtime.spending import SpendingGate
from forecast_log import ForecastLogMixin, ForecastLogStore, record_event, redact

logger = logging.getLogger(__name__)

AGENT_DIR = Path(__file__).resolve().parents[1] / "agent"
_FRED_REASONING_CREDIT = f"Data: FRED®, Federal Reserve Bank of St. Louis. {FRED_API_NOTICE}"
_AGENT_TEXT_FILES = ("prompt.md", "playbook.md", "sources.toml", "methods.toml")
_SOURCE_NOTE_TOOLS = frozenset({"web_search", "open_page", "fred_search", "fred_series"})
_SECOND_OPINION_MIN_TIME_S = 120.0
_SECOND_OPINION_RESERVE_S = 60.0
_SECOND_OPINION_MAX_TIMEOUT_S = 180.0


def _fmt_pct_short(prob: float) -> str:
    return f"{prob * 100.0:.1f}".rstrip("0").rstrip(".")


def _serialize_start(start: Start | None) -> dict[str, Any] | None:
    if start is None:
        return None
    return {
        "kind": start.kind,
        "value": start.value,
        "source": start.source,
        "date": start.day.isoformat() if start.day is not None else None,
        "same_question": start.same_question,
    }


def _numeric_range_width(question: NumericQuestion, prediction: Any) -> float | None:
    if not isinstance(prediction, NumericDistribution):
        return None
    lo = float(question.lower_bound)
    hi = float(question.upper_bound)
    span = hi - lo
    if span <= 0.0:
        return None
    p10: float | None = None
    p90: float | None = None
    for pct in prediction.declared_percentiles:
        if abs(pct.percentile - 0.10) < 1e-6:
            p10 = float(pct.value)
        elif abs(pct.percentile - 0.90) < 1e-6:
            p90 = float(pct.value)
    if p10 is None or p90 is None:
        return None
    return round((p90 - p10) / span, 4)


def _build_confidence_payload(
    question: MetaculusQuestion,
    run: AgentRun,
    *,
    opinion: SecondOpinion | None,
    final_binary: float | None,
    combined: str | None,
    price_asked: bool,
) -> dict[str, Any]:
    """Assemble the `forecast_confidence` event payload from an `AgentRun` and optional `SecondOpinion`."""
    is_binary = isinstance(question, BinaryQuestion)
    ctx = run.context
    source_notes: tuple[Note, ...] = (
        opinion.notes_used
        if opinion is not None
        else tuple(n for n in run.notes if n.tool in _SOURCE_NOTE_TOOLS)
    )
    replayable = all(n.sha256 is not None for n in source_notes)

    second_payload: dict[str, Any] | None = None
    if opinion is not None:
        second_payload = {
            "model": opinion.model,
            "value": opinion.value,
            "error": opinion.error,
            "seconds": round(opinion.seconds, 3),
            "notes": [
                {"step": n.step, "tool": n.tool, "sha256": n.sha256, "chars": len(n.text)}
                for n in opinion.notes_used
            ],
            "notes_cut": opinion.notes_cut,
        }

    payload: dict[str, Any] = {
        "forecast_question_id": question.id_of_question,
        "question_type": question.get_api_type_name(),
        "class": ctx.class_name,
        "class_raw": ctx.class_raw,
        "start": _serialize_start(ctx.start),
        "price": None,
        "price_age_days": None,
        "price_refused": None,
        "first": None,
        "step_result": None,
        "agent_value": None,
        "agent_distance": None,
        "second": second_payload,
        "combined": combined,
        "final": None,
        "distance": None,
        "level": "unknown",
        "reason": "question_type",
        "replayable": replayable,
    }
    if run.early:
        payload["early"] = True

    if not is_binary:
        if isinstance(question, NumericQuestion):
            payload["range_width"] = _numeric_range_width(question, run.answer.prediction)
        return payload

    agent_val = float(run.answer.prediction)
    final_val = final_binary if final_binary is not None else agent_val
    payload["agent_value"] = agent_val
    payload["final"] = final_val

    if not price_asked:
        payload["level"] = "unknown"
        payload["reason"] = "early_answer" if run.early else "not_asked"
        payload["price_refused"] = None
        return payload

    price = ctx.check.price
    payload["price"] = price
    payload["price_age_days"] = ctx.check.age_days
    payload["price_refused"] = ctx.check.refused

    if (
        run.first_context is not None
        and run.first_context.value is not None
        and run.first_context.check.price is not None
    ):
        _, first_dist = price_level(run.first_context.value, run.first_context.check.price)
        payload["first"] = {
            "value": run.first_context.value,
            "price": run.first_context.check.price,
            "distance": first_dist,
        }
        if price is None:
            payload["step_result"] = "withdrew"
        else:
            _, after_dist = price_level(agent_val, price)
            payload["step_result"] = "moved" if after_dist <= 0.20 else "kept"

    if price is not None:
        _, agent_dist = price_level(agent_val, price)
        level, final_dist = price_level(final_val, price)
        payload["agent_distance"] = agent_dist
        payload["distance"] = final_dist
        payload["level"] = level
        payload["reason"] = "price"
    else:
        payload["level"] = "unknown"
        payload["reason"] = "early_answer" if run.early else "no_price"

    return payload


class AgentForecaster(ForecastBot):
    """`ForecastBot` base that forecasts all question types with the tool-using agent loop.

    `run_research` returns an empty string because the agent performs its own
    research through tools. Binary, multiple-choice, numeric (including
    discrete), and date questions delegate to `_run_agent_forecast`; conditional
    questions inherit `ForecastBot._run_forecast_on_conditional`.
    """

    _make_toolbox: Callable[[], Toolbox] | None = None
    _agent_texts: AgentTexts | None = None
    _agent_limits: AgentLimits | None = None
    _agent_tools: tuple[str, ...] = ()
    _agent_method: str = "playbook"
    _second_opinion_llm: Any = None
    _second_opinion_link: ModelLink | None = None
    _agent_forecast_temperature: float = 0.3
    _agent_early_answer: bool = False
    _agent_low_confidence: str = "publish"

    def configure_agent(
        self,
        *,
        make_toolbox: Callable[[], Toolbox],
        texts: AgentTexts,
        limits: AgentLimits,
        tools: tuple[str, ...],
        method: str = "playbook",
        second_opinion_llm: Any = None,
        second_opinion_link: ModelLink | None = None,
        forecast_temperature: float = 0.3,
        early_answer: bool = False,
        low_confidence: str = "publish",
    ) -> None:
        """Attach toolbox factory, prompt texts, limits, tools, method, early answer, low confidence, and optional second opinion."""
        self._make_toolbox = make_toolbox
        self._agent_texts = texts
        self._agent_limits = limits
        self._agent_tools = tuple(tools)
        self._agent_method = method
        self._second_opinion_llm = second_opinion_llm
        self._second_opinion_link = second_opinion_link
        self._agent_forecast_temperature = forecast_temperature
        self._agent_early_answer = early_answer
        self._agent_low_confidence = low_confidence

    async def run_research(self, question: MetaculusQuestion) -> str:
        """Return an empty string because the agent gathers evidence via tools."""
        return ""

    async def _run_agent_forecast(self, question: MetaculusQuestion) -> ReasonedPrediction[Any]:
        """Run one isolated agent conversation for `question` and append source credits.

        Creates a fresh `Toolbox` and short random `agent_run` ID per call so
        retries and ensemble members stay independent and traceable in
        `events.jsonl`. Enforces `min(timeout_s, time_left())` on every model
        request and archives non-FRED tool outputs via `_safe_save_text`.
        """
        if self._make_toolbox is None or self._agent_texts is None or self._agent_limits is None:
            raise RuntimeError(
                "AgentForecaster.configure_agent() must be called before forecasting"
            )

        agent_run_id = uuid.uuid4().hex[:8]
        toolbox = self._make_toolbox()
        llm = self.get_llm("default", "llm")
        pool = getattr(self, "_model_pool", None)
        clock = self._get_clock() if hasattr(self, "_get_clock") else time.monotonic
        now = self._get_utc_now() if hasattr(self, "_get_utc_now") else datetime.now(UTC)
        archive_fn = (
            self._safe_save_text if hasattr(self, "_safe_save_text") else (lambda _text: None)
        )

        async def _ask(messages: list[dict[str, str]], timeout_s: float) -> str:
            budget = min(timeout_s, time_left())
            if budget <= 0.0:
                raise TimeoutError("Agent ask budget exhausted")
            coro = llm.invoke(messages)
            if pool is not None:
                return await pool.run_with_timeout(budget, coro)
            async with asyncio.timeout(budget):
                return await coro

        def _record(event_name: str, data: dict[str, Any]) -> None:
            record_event(event_name, {"agent_run": agent_run_id, **data})

        def _money_short(messages: list[dict[str, str]]) -> bool:
            """Say when the question's money cap leaves just enough calls for the final answer."""
            gate = getattr(pool, "gate", None)
            links = getattr(llm, "links", ())
            if gate is None or not links:
                return False
            return gate.money_short(links[0], messages, question_usd=question_spent_usd())

        by_class = self._agent_method == "by_class"
        early_on = self._agent_early_answer
        prev_held = held_early() if early_on else None
        if early_on:
            run = await run_agent(
                question,
                ask=_ask,
                toolbox=toolbox,
                limits=self._agent_limits,
                texts=self._agent_texts,
                now=now,
                clock=clock,
                time_left=time_left,
                record=_record,
                clean=redact,
                archive=archive_fn,
                by_class=by_class,
                early_answer=True,
                another_try=another_try_follows,
                held=prev_held,
                hold=hold_early,
                money_short=_money_short,
            )
            hold_early(None)
        else:
            run = await run_agent(
                question,
                ask=_ask,
                toolbox=toolbox,
                limits=self._agent_limits,
                texts=self._agent_texts,
                now=now,
                clock=clock,
                time_left=time_left,
                record=_record,
                clean=redact,
                archive=archive_fn,
                by_class=by_class,
                money_short=_money_short,
            )

        prediction_value: Any = run.answer.prediction
        reasoning = run.answer.reasoning
        has_second = self._second_opinion_llm is not None and self._second_opinion_link is not None
        withhold_on = self._agent_low_confidence == "withhold"
        if by_class or has_second or run.early or withhold_on:
            try:
                opinion: SecondOpinion | None = None
                combined: str | None = None
                final_binary: float | None = (
                    float(run.answer.prediction) if isinstance(question, BinaryQuestion) else None
                )
                if has_second and isinstance(question, BinaryQuestion):
                    assert self._second_opinion_link is not None
                    rem = time_left()
                    so_timeout = (
                        0.0
                        if rem <= _SECOND_OPINION_MIN_TIME_S
                        else min(_SECOND_OPINION_MAX_TIMEOUT_S, rem - _SECOND_OPINION_RESERVE_S)
                    )
                    start_line: str | None = None
                    if run.context.class_name is not None:
                        matched_m = next(
                            (
                                m
                                for m in self._agent_texts.methods
                                if m.name == run.context.class_name
                            ),
                            None,
                        )
                        if matched_m is not None:
                            start_line = f"For this kind of question: {matched_m.start}"

                    async def _ask_second(messages: list[dict[str, str]], timeout_s: float) -> str:
                        budget = min(timeout_s, time_left())
                        if budget <= 0.0:
                            raise TimeoutError("Second opinion budget exhausted")
                        coro = self._second_opinion_llm.invoke(messages)
                        if pool is not None:
                            return await pool.run_with_timeout(budget, coro)
                        async with asyncio.timeout(budget):
                            return await coro

                    with member_scope():
                        opinion = await ask_second_opinion(
                            question,
                            model=self._second_opinion_link.model,
                            notes=run.notes,
                            start_line=start_line,
                            now=now,
                            ask=_ask_second,
                            timeout_s=so_timeout,
                            clock=clock,
                        )

                    if opinion.value is not None:
                        agent_val = float(run.answer.prediction)
                        final_binary = (agent_val + opinion.value) / 2.0
                        prediction_value = final_binary
                        combined = "mean(2)"
                        avg_line = (
                            "Final number: the average of two forecasts made by different models "
                            f"from the same sources ({_fmt_pct_short(agent_val)}% and "
                            f"{_fmt_pct_short(opinion.value)}%)."
                        )
                        reasoning = reasoning.rstrip() + "\n\n" + avg_line
                    else:
                        combined = "agent only"

                conf_payload = _build_confidence_payload(
                    question,
                    run,
                    opinion=opinion,
                    final_binary=final_binary,
                    combined=combined,
                    price_asked=by_class,
                )
                _record("forecast_confidence", conf_payload)
                if (
                    withhold_on
                    and isinstance(question.id_of_question, int)
                    and not isinstance(question.id_of_question, bool)
                ):
                    first_info = conf_payload.get("first")
                    dropped_price = (
                        first_info.get("price")
                        if conf_payload.get("step_result") == "withdrew"
                        and isinstance(first_info, Mapping)
                        else None
                    )
                    note_release_facts(
                        ReleaseFacts(
                            question_id=question.id_of_question,
                            agent_run=agent_run_id,
                            final=conf_payload.get("final"),
                            price=conf_payload.get("price"),
                            price_age_days=conf_payload.get("price_age_days"),
                            dropped_price=dropped_price,
                            problem=None,
                        )
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - never lose a forecast due to confidence/second opinion
                logger.warning("Confidence step failed (%s)", type(exc).__name__)
                prediction_value = run.answer.prediction
                reasoning = run.answer.reasoning
                _record(
                    "forecast_confidence",
                    {
                        "forecast_question_id": question.id_of_question,
                        "question_type": question.get_api_type_name(),
                        "class": None,
                        "class_raw": None,
                        "start": None,
                        "price": None,
                        "price_age_days": None,
                        "price_refused": None,
                        "first": None,
                        "step_result": None,
                        "agent_value": (
                            float(run.answer.prediction)
                            if isinstance(question, BinaryQuestion)
                            else None
                        ),
                        "agent_distance": None,
                        "second": None,
                        "combined": "agent only" if has_second else None,
                        "final": (
                            float(run.answer.prediction)
                            if isinstance(question, BinaryQuestion)
                            else None
                        ),
                        "distance": None,
                        "level": "unknown",
                        "reason": "error",
                        "replayable": False,
                        **({"early": True} if run.early else {}),
                    },
                )
                if (
                    withhold_on
                    and isinstance(question.id_of_question, int)
                    and not isinstance(question.id_of_question, bool)
                ):
                    note_release_facts(
                        ReleaseFacts(
                            question_id=question.id_of_question,
                            agent_run=agent_run_id,
                            final=(
                                float(run.answer.prediction)
                                if isinstance(question, BinaryQuestion)
                                else None
                            ),
                            price=None,
                            price_age_days=None,
                            dropped_price=None,
                            problem="confidence_error",
                        )
                    )

        credits: list[str] = []
        fred_ok = any(
            run.usage.outcomes.get(tool_name, {}).get("ok", 0) > 0
            for tool_name in ("fred_search", "fred_series")
        )
        if fred_ok:
            credits.append(_FRED_REASONING_CREDIT)
        for host in run.hosts:
            credit_line = self._agent_texts.credits.get(host)
            if credit_line and credit_line not in credits:
                credits.append(credit_line)

        if credits:
            reasoning = reasoning.rstrip() + "\n\n" + "\n".join(credits)

        return ReasonedPrediction(prediction_value=prediction_value, reasoning=reasoning)

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        """Forecast a binary question with the agent loop."""
        return await self._run_agent_forecast(question)

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        """Forecast a multiple-choice question with the agent loop."""
        return await self._run_agent_forecast(question)

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        """Forecast a numeric or discrete question with the agent loop."""
        return await self._run_agent_forecast(question)

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        """Forecast a date question with the agent loop."""
        return await self._run_agent_forecast(question)


class AgentBot(QuestionGuardMixin, ForecastLogMixin, MemberGuardMixin, AgentForecaster):
    """Production tool-using bot with runtime guards, forecast logging, and agent config hash.

    Mixin order mirrors `RoboBot`: `QuestionGuardMixin` outside `ForecastLogMixin`,
    and `MemberGuardMixin` inside it around `AgentForecaster`. Overrides
    `_build_log_config()` to include `tools` and `limits` so distinct agent
    configurations never collapse to the same `config_hash`.
    """

    def _build_log_config(self) -> dict[str, Any]:
        """Extend the base log config with sorted agent `tools` and `limits`."""
        config = super()._build_log_config()
        config["tools"] = sorted(self._agent_tools)
        if self._agent_limits is not None:
            config["limits"] = {
                "max_steps": self._agent_limits.max_steps,
                "max_searches": self._agent_limits.max_searches,
                "max_pages": self._agent_limits.max_pages,
                "max_result_chars": self._agent_limits.max_result_chars,
                "max_context_chars": self._agent_limits.max_context_chars,
            }
        if self._agent_method != "playbook":
            config["method"] = self._agent_method
        if self._second_opinion_link is not None:
            so = self._second_opinion_link
            config["second_opinion"] = {
                "model": so.model,
                "temperature": self._agent_forecast_temperature if so.send_temperature else None,
                "max_output_tokens": so.max_output_tokens,
            }
            if so.reasoning_effort is not None:
                config["second_opinion"]["reasoning_effort"] = so.reasoning_effort
        if self._agent_early_answer:
            config["early_answer"] = True
        if self._agent_low_confidence != "publish":
            config["low_confidence"] = self._agent_low_confidence
        return config


def _agent_sources(agent_dir: Path = AGENT_DIR) -> list[Path]:
    """Return all Python modules and agent prompt/catalog files hashed into `source_hash`."""
    paths: set[Path] = set(_bot_runtime_sources())
    if agent_dir.is_dir():
        for py_file in agent_dir.glob("*.py"):
            if py_file.is_file():
                paths.add(py_file)
        for text_name in _AGENT_TEXT_FILES:
            text_path = agent_dir / text_name
            if text_path.is_file():
                paths.add(text_path)
    return sorted(paths)


def build_agent_bot(
    *,
    profile: Profile,
    run_metadata: Mapping[str, Any],
    publish: bool,
    reforecast: bool,
    max_questions: int | None,
    store: ForecastLogStore,
    run_label: str,
    environ: Mapping[str, str] = os.environ,
    make_toolbox: Callable[[], Toolbox] | None = None,
    utc_now: Callable[[], datetime] | None = None,
    sources_text: str | None = None,
    gate: SpendingGate | None = None,
) -> AgentBot:
    """Build a configured `AgentBot` from an agent `Profile` with shared tool backends.

    Sets `parser`, `summarizer`, and `researcher` to `"not_used"` so the
    underlying framework never falls back to paid library defaults. Creates one
    `PageReader`, `TavilySearch`, and `FredClient` per bot (when `make_toolbox`
    is None) and a fresh `Toolbox` per agent run so per-run counters stay isolated.
    When `utc_now` is provided, its date supplies `today` for `load_texts` once
    and the callable is passed to `configure_runtime` so every question and
    default toolbox reads that clock's current UTC date. When `sources_text` is
    provided, it replaces `AgentTexts.sources` and clears `AgentTexts.credits`.
    `gate` is required when the profile has a paid model and holds its caps and key.
    Raises `ValueError` if `profile` is not a valid agent profile.
    """
    if profile.engine != "agent" or profile.limits is None:
        raise ValueError(f"Profile {profile.name!r} is not an agent profile")

    limits = profile.limits
    if utc_now is not None:
        initial_now = utc_now()
        today = (
            initial_now.astimezone(UTC).date()
            if initial_now.tzinfo is not None
            else initial_now.date()
        )
    else:
        today = datetime.now(UTC).date()
    texts, rules = load_texts(AGENT_DIR, today=today)
    if sources_text is not None:
        texts = replace(texts, sources=sources_text, credits={})

    pool = ModelPool(gate=gate)
    client = GuardedMetaculusClient()
    llms: dict[str, Any] = {
        "default": ResilientLlm(
            "default",
            profile.forecast,
            pool,
            temperature=profile.forecast_temperature,
            take_turns=True,
        ),
        "parser": "not_used",
        "summarizer": "not_used",
        "researcher": "not_used",
    }

    bot = AgentBot(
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
    max_calls = 8 * (limits.max_steps + 1) * profile.members
    if profile.second_opinion is not None:
        max_calls += 8 * profile.members
    bot.configure_runtime(
        pool=pool,
        max_questions=max_questions,
        max_calls_per_question=max_calls,
        members_to_stop_rounds=required_members(profile.members),
        utc_now=utc_now,
    )

    second_llm = (
        ResilientLlm(
            "second-opinion",
            (replace(profile.second_opinion, attempts=1, retry_in_rounds=False),),
            pool,
            temperature=profile.forecast_temperature,
        )
        if profile.second_opinion is not None
        else None
    )

    if make_toolbox is None:
        reader = PageReader(rules)
        searcher = (
            TavilySearch(
                environ.get("TAVILY_API_KEY", "").strip(),
                exclude_domains=rules.blocked_domains,
            )
            if "web_search" in profile.tools
            else None
        )
        fred_client = (
            FredClient(environ.get("FRED_API_KEY", "").strip()) if "fred" in profile.tools else None
        )

        def _default_make_toolbox() -> Toolbox:
            return build_toolbox(
                profile.tools,
                limits,
                read_page=reader.read,
                search=searcher.search if searcher is not None else None,
                fred=fred_client,
                today=bot._get_utc_now().date(),
            )

        toolbox_factory = _default_make_toolbox
    else:
        toolbox_factory = make_toolbox

    bot.configure_agent(
        make_toolbox=toolbox_factory,
        texts=texts,
        limits=limits,
        tools=profile.tools,
        method=profile.method,
        second_opinion_llm=second_llm,
        second_opinion_link=profile.second_opinion,
        forecast_temperature=profile.forecast_temperature,
        early_answer=profile.early_answer,
        low_confidence=profile.low_confidence,
    )
    if profile.low_confidence == "withhold":
        bot.enable_withholding()
    bot.run_metadata = dict(run_metadata)
    bot.enable_forecast_log(
        store,
        variant=profile.name,
        run_label=run_label,
        extra_sources=_agent_sources(),
    )
    return bot
