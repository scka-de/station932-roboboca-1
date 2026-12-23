"""Tool-using forecasting bot (`AgentBot`) wired to the `agent` package and runtime guards.

Called by `bot_runtime.bot.build_bot()` when a profile specifies `engine = "agent"`.
Combines `AgentForecaster` (a `ForecastBot` subclass that delegates every question
type to `agent.loop.run_agent`) with `QuestionGuardMixin`, `ForecastLogMixin`,
and `MemberGuardMixin`.
"""

from __future__ import annotations

import asyncio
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

from agent.fred import FredClient
from agent.limits import AgentLimits
from agent.loop import AgentTexts, load_texts, run_agent
from agent.search import TavilySearch
from agent.tools import Toolbox, build_toolbox
from agent.web import PageReader
from bot_runtime.bot import (
    GuardedMetaculusClient,
    MemberGuardMixin,
    QuestionGuardMixin,
    _bot_runtime_sources,
)
from bot_runtime.profiles import Profile, required_members
from bot_runtime.resilient_llm import ModelPool, ResilientLlm, time_left
from bot_runtime.settings import REQUIRED_SUCCESSFUL_PREDICTIONS
from forecast_log import ForecastLogMixin, ForecastLogStore, record_event, redact

AGENT_DIR = Path(__file__).resolve().parents[1] / "agent"
_FRED_REASONING_CREDIT = "Data: FRED®, Federal Reserve Bank of St. Louis."
_AGENT_TEXT_FILES = ("prompt.md", "playbook.md", "sources.toml")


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

    def configure_agent(
        self,
        *,
        make_toolbox: Callable[[], Toolbox],
        texts: AgentTexts,
        limits: AgentLimits,
        tools: tuple[str, ...],
    ) -> None:
        """Attach the per-run toolbox factory, loaded prompt texts, limits, and tool list."""
        self._make_toolbox = make_toolbox
        self._agent_texts = texts
        self._agent_limits = limits
        self._agent_tools = tuple(tools)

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

        reasoning = run.answer.reasoning
        if credits:
            reasoning = reasoning.rstrip() + "\n\n" + "\n".join(credits)

        return ReasonedPrediction(prediction_value=run.answer.prediction, reasoning=reasoning)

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
) -> AgentBot:
    """Build a configured `AgentBot` from an agent `Profile` with shared tool backends.

    Sets `parser`, `summarizer`, and `researcher` to `"not_used"` so the
    underlying framework never falls back to paid library defaults. Creates one
    `PageReader`, `TavilySearch`, and `FredClient` per bot (when `make_toolbox`
    is None) and a fresh `Toolbox` per agent run so per-run counters stay isolated.
    When `utc_now` is provided, its date supplies `today` for `load_texts` once
    and the callable is passed to `configure_runtime` so every question reads
    that clock. When `sources_text` is provided, it replaces `AgentTexts.sources`
    and clears `AgentTexts.credits`. Raises `ValueError` if `profile` is not a
    valid agent profile.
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

    pool = ModelPool()
    client = GuardedMetaculusClient()
    llms: dict[str, Any] = {
        "default": ResilientLlm(
            "default", profile.forecast, pool, temperature=profile.forecast_temperature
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
    bot.configure_runtime(
        pool=pool,
        max_questions=max_questions,
        max_calls_per_question=8 * (limits.max_steps + 1) * profile.members,
        members_to_stop_rounds=required_members(profile.members),
        utc_now=utc_now,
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
            )

        toolbox_factory = _default_make_toolbox
    else:
        toolbox_factory = make_toolbox

    bot.configure_agent(
        make_toolbox=toolbox_factory,
        texts=texts,
        limits=limits,
        tools=profile.tools,
    )
    bot.run_metadata = dict(run_metadata)
    bot.enable_forecast_log(
        store,
        variant=profile.name,
        run_label=run_label,
        extra_sources=_agent_sources(),
    )
    return bot
