"""Static runtime limits, `ModelLink` definition, and free-model check.

Imported by `bot_runtime.profiles`, `bot_runtime.resilient_llm`,
`bot_runtime.bot`, and `run_bot.py` so runtime budgets and the free-model
allowlist live in one place. Model chains and profiles live in
`bot_profiles.toml`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelLink:
    """Configuration for one model slot in a fallback chain.

    Groups a model identifier with its timeout, retry count, rate-limit
    settings, access tier, and request options so `ModelPool` and
    `ResilientLlm` can pace and invoke models without hard-coding provider
    rules. `retry_in_rounds` marks links retried in outage rounds and also
    decides which leading free links take turns when turn-taking is enabled.
    `reasoning_effort` asks an OpenRouter model for more or less thinking.
    """

    model: str
    limit_group: str
    timeout_s: float
    attempts: int
    min_interval_s: float
    tokens_per_minute: int | None
    key: str = ""
    access: str = "free"
    funding: str | None = None
    retry_in_rounds: bool = False
    send_temperature: bool = True
    max_output_tokens: int | None = None
    max_input_usd_per_m: float = 0.0
    max_output_usd_per_m: float = 0.0
    reasoning_effort: str | None = None


RESEARCHER = "no_research"
ALLOWED_TOURNAMENT_SLUG = "bot-testing-area"

LINK_BUDGET_S = 200.0
MIN_ATTEMPT_BUDGET_S = 30.0
ROUND_WAITS_S: tuple[float, ...] = (60.0, 120.0, 240.0)
ROUND_MIN_TIME_AFTER_WAIT_S = 120.0
QUESTION_BUDGET_S = 1200.0
PUBLISH_MARGIN_S = 120.0
MIN_WORKING_TIME_S = 120.0
RESEARCH_BUDGET_S = 180.0
MAX_CONCURRENT_QUESTIONS = 1
REQUIRED_SUCCESSFUL_PREDICTIONS = 0.5
MEMBER_TRIES = 2

BREAKER_THRESHOLD = 3
BREAKER_COOLDOWN_S = 300.0
DAILY_QUOTA_COOLDOWN_S = 3600.0
TOKEN_WINDOW_S = 60.0


def is_free_model(model: str) -> bool:
    """Return True if `model` is on the allowed zero-cost allowlist.

    Prevents accidentally calling paid models. Permits Google AI Studio Gemma
    models (`gemini/gemma-*`) and OpenRouter `:free` models.
    """
    return model.startswith("gemini/gemma-") or (
        model.startswith("openrouter/") and model.endswith(":free")
    )
