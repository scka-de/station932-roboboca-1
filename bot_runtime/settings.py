"""Static settings, free-model chains, and configuration checks for the bot.

Imported by `bot_runtime.resilient_llm`, `bot_runtime.bot`, and `run_bot.py`
so all limits, timeouts, and allowed models live in one place.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelLink:
    """Configuration for one model slot in a fallback chain.

    Groups a model identifier with its timeout, retry count, and rate-limit
    settings so `ModelPool` can pace calls without hard-coding provider rules.
    """

    model: str
    limit_group: str
    timeout_s: float
    attempts: int
    min_interval_s: float
    tokens_per_minute: int | None


FORECAST_CHAIN: tuple[ModelLink, ...] = (
    ModelLink(
        model="gemini/gemma-4-31b-it",
        limit_group="gemini/gemma-4-31b-it",
        timeout_s=120.0,
        attempts=3,
        min_interval_s=2.2,
        tokens_per_minute=14_400,
    ),
    ModelLink(
        model="gemini/gemma-4-26b-a4b-it",
        limit_group="gemini/gemma-4-26b-a4b-it",
        timeout_s=120.0,
        attempts=3,
        min_interval_s=2.2,
        tokens_per_minute=14_400,
    ),
    ModelLink(
        model="openrouter/google/gemma-4-31b-it:free",
        limit_group="openrouter:free",
        timeout_s=120.0,
        attempts=2,
        min_interval_s=3.5,
        tokens_per_minute=None,
    ),
)

PARSER_CHAIN: tuple[ModelLink, ...] = (
    ModelLink(
        model="gemini/gemma-4-26b-a4b-it",
        limit_group="gemini/gemma-4-26b-a4b-it",
        timeout_s=120.0,
        attempts=3,
        min_interval_s=2.2,
        tokens_per_minute=14_400,
    ),
    ModelLink(
        model="gemini/gemma-4-31b-it",
        limit_group="gemini/gemma-4-31b-it",
        timeout_s=120.0,
        attempts=3,
        min_interval_s=2.2,
        tokens_per_minute=14_400,
    ),
    ModelLink(
        model="openrouter/google/gemma-4-26b-a4b-it:free",
        limit_group="openrouter:free",
        timeout_s=120.0,
        attempts=2,
        min_interval_s=3.5,
        tokens_per_minute=None,
    ),
)

SUMMARIZER_CHAIN: tuple[ModelLink, ...] = PARSER_CHAIN

RESEARCHER = "no_research"
DEFAULT_VARIANT = "baseline-noresearch"
ALLOWED_TOURNAMENT_SLUG = "bot-testing-area"

FORECAST_TEMPERATURE = 0.3
PARSER_TEMPERATURE = 0.0
SUMMARIZER_TEMPERATURE = 0.0

LINK_BUDGET_S = 200.0
MIN_ATTEMPT_BUDGET_S = 30.0
ROUND_WAITS_S: tuple[float, ...] = (60.0, 120.0, 240.0)
ROUND_MIN_TIME_AFTER_WAIT_S = 120.0
MIN_MEMBERS_TO_STOP_ROUNDS = 3
QUESTION_BUDGET_S = 1200.0
PUBLISH_MARGIN_S = 120.0
MIN_WORKING_TIME_S = 120.0
RESEARCH_BUDGET_S = 180.0
MAX_CALLS_PER_QUESTION = 150
MAX_CONCURRENT_QUESTIONS = 1
PREDICTIONS_PER_QUESTION = 5
REQUIRED_SUCCESSFUL_PREDICTIONS = 0.5
MEMBER_TRIES = 2

BREAKER_THRESHOLD = 3
BREAKER_COOLDOWN_S = 300.0
DAILY_QUOTA_COOLDOWN_S = 3600.0
TOKEN_WINDOW_S = 60.0

REQUIRED_ROLES: tuple[str, ...] = ("default", "parser", "summarizer", "researcher")


def is_free_model(model: str) -> bool:
    """Return True if `model` is on the allowed zero-cost allowlist.

    Prevents accidentally calling paid models. Permits Google AI Studio Gemma
    models (`gemini/gemma-*`) and OpenRouter `:free` models.
    """
    return model.startswith("gemini/gemma-") or (
        model.startswith("openrouter/") and model.endswith(":free")
    )


def default_model_map() -> dict[str, tuple[str, ...]]:
    """Return the default role-to-models mapping for startup validation.

    Called by `run_bot.py` before starting a run so `check_models` can verify
    the configured chains and required API keys up front.
    """
    return {
        "default": tuple(link.model for link in FORECAST_CHAIN),
        "parser": tuple(link.model for link in PARSER_CHAIN),
        "summarizer": tuple(link.model for link in SUMMARIZER_CHAIN),
        "researcher": (RESEARCHER,),
    }


def check_models(
    llms: Mapping[str, Sequence[str]],
    environ: Mapping[str, str],
) -> list[str]:
    """Validate configured roles, allowed free models, and required API keys.

    Called by `run_bot.py` before taking locks or making network calls so
    misconfigurations fail fast without printing secret values. Returns a list
    of human-readable problem strings (empty when everything is valid).
    """
    problems: list[str] = []
    missing_keys_reported: set[str] = set()

    for role in REQUIRED_ROLES:
        models = llms.get(role)
        if not models:
            problems.append(f"missing role {role!r}")
            continue

        if role == "researcher":
            for model in models:
                if model != RESEARCHER:
                    problems.append(f"researcher must be {RESEARCHER!r}, got {model!r}")
            continue

        for model in models:
            if not is_free_model(model):
                problems.append(f"model {model!r} for role {role!r} is not an allowed free model")
            if model.startswith("gemini/"):
                if (
                    not environ.get("GEMINI_API_KEY", "").strip()
                    and "GEMINI_API_KEY" not in missing_keys_reported
                ):
                    missing_keys_reported.add("GEMINI_API_KEY")
                    problems.append("missing provider key GEMINI_API_KEY")
            elif (
                model.startswith("openrouter/")
                and not environ.get("OPENROUTER_API_KEY", "").strip()
                and "OPENROUTER_API_KEY" not in missing_keys_reported
            ):
                missing_keys_reported.add("OPENROUTER_API_KEY")
                problems.append("missing provider key OPENROUTER_API_KEY")

    return problems
