"""Minimal tool-using forecasting agent package.

Contains standalone modules for agent limits, reply protocol parsing, pure
statistical arithmetic, answer validation, safe web reading, Tavily search,
FRED series access, tool dispatch, and the conversation loop. Intentionally
has no top-level imports so importing `agent.limits` stays fast and free of
heavy third-party dependencies.
"""
