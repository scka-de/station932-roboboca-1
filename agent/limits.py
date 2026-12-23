"""Limits and tool-name constants for the forecasting agent.

Imported by `bot_runtime.profiles` as well as `agent.tools`, `agent.loop`, and
`bot_runtime.agent_bot`. Uses the Python standard library only so profile
validation stays fast and never imports `forecasting_tools` or `litellm`.
"""

from __future__ import annotations

from dataclasses import dataclass

TOOL_NAMES: tuple[str, ...] = ("fred", "open_page", "web_search", "calc")
FINISH_RESERVE_S: float = 300.0


@dataclass(frozen=True)
class AgentLimits:
    """Per-run bounds on model turns, tool usage, result length, and context size."""

    max_steps: int
    max_searches: int
    max_pages: int
    max_result_chars: int
    max_context_chars: int
