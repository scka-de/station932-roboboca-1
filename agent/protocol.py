"""Parse one structured JSON action out of a model reply.

Called by `agent.loop` on every assistant turn. Accepts either a bare JSON
object, a single fenced JSON block, or prose containing a JSON action object,
rejects multi-action replies starting with `finish` or non-finite JSON numbers,
and provides `cut_after_first_action` to trim replies that continue past their
first action.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

_FENCE_RE = re.compile(r"^```[A-Za-z0-9_-]*\s*\n(.*?)\n```\s*$", re.DOTALL)


class BadAction(ValueError):
    """Raised when a model reply cannot be parsed into a single valid `Action`.

    The error message is returned to the model on the next turn so it can
    correct its formatting.
    """


@dataclass(frozen=True)
class Action:
    """One parsed tool invocation from the model (`thought`, `tool`, `args`, and raw `estimate`)."""

    thought: str
    tool: str
    args: dict[str, Any]
    estimate: Any = None


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant {token!r} is not allowed")


def _strip_one_fence(text: str) -> str:
    match = _FENCE_RE.match(text)
    return match.group(1).strip() if match else text


def _scan_actions(text: str, decoder: json.JSONDecoder) -> list[tuple[dict[str, Any], int]]:
    """Scan `text` left to right for JSON objects with a non-empty string `tool`.

    Returns `(obj, end_offset)` pairs where `end_offset` points right after
    each object's closing brace in `text`.
    """
    candidates: list[tuple[dict[str, Any], int]] = []
    idx = 0
    while True:
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
        except ValueError:
            idx = pos + 1
            continue
        idx = end
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str) and obj["tool"].strip():
            candidates.append((obj, end))
    return candidates


def cut_after_first_action(reply: str) -> tuple[str, int]:
    """Return `reply` up to the end of its first action, and how many actions followed it.

    With fewer than two actions the reply comes back unchanged, with 0. Never raises on a string.
    """
    decoder = json.JSONDecoder(parse_constant=_reject_constant, strict=False)
    candidates = _scan_actions(reply, decoder)
    if len(candidates) < 2:
        return reply, 0
    return reply[: candidates[0][1]], len(candidates) - 1


def _validate_action_dict(obj: dict[str, Any]) -> Action:
    raw_tool = obj.get("tool")
    if not isinstance(raw_tool, str) or not raw_tool.strip():
        raise BadAction("'tool' must be a non-empty string")
    tool = raw_tool.strip()

    if "args" not in obj:
        args: dict[str, Any] = {}
    else:
        raw_args = obj["args"]
        if not isinstance(raw_args, dict):
            raise BadAction("'args' must be a JSON object")
        args = raw_args

    raw_thought = obj.get("thought", "")
    if raw_thought is None:
        thought = ""
    elif isinstance(raw_thought, str):
        thought = raw_thought
    else:
        raise BadAction("'thought' must be a string")

    return Action(thought=thought, tool=tool, args=args, estimate=obj.get("estimate"))


def parse_action(reply: str) -> Action:
    """Extract and validate one `Action` from `reply`, or raise `BadAction`.

    Strips one surrounding code fence, tries decoding the full reply as a JSON
    object first (allowing literal line breaks inside JSON strings), and
    otherwise scans left-to-right for JSON objects containing a string `tool`
    field. Rejects non-finite constants (`NaN`, `Infinity`) and refuses
    multi-object replies when the first object is `finish` so a draft can never
    be submitted by accident.
    """
    if not isinstance(reply, str) or not reply.strip():
        raise BadAction("empty reply; send exactly one JSON object")

    text = _strip_one_fence(reply.strip())
    decoder = json.JSONDecoder(parse_constant=_reject_constant, strict=False)

    try:
        whole = decoder.decode(text)
    except ValueError:
        whole = None
    else:
        if isinstance(whole, dict):
            return _validate_action_dict(whole)
        raise BadAction("reply must be a JSON object, not a list or primitive")

    candidates = _scan_actions(text, decoder)

    if not candidates:
        raise BadAction("no valid JSON action object found; send one JSON object with 'tool'")

    if len(candidates) > 1 and candidates[0][0]["tool"].strip() == "finish":
        raise BadAction("send exactly one JSON object")

    return _validate_action_dict(candidates[0][0])
