"""Conversation loop, prompt loading, context trimming, and event logging for the agent.

Called by `bot_runtime.agent_bot` (`load_texts`, `run_agent`) and offline
tests. Does not import `bot_runtime`: receives `ask`, `clock`, `time_left`,
`record`, `clean`, and `archive` as callables so the entire agent loop can run
deterministically offline.
"""

from __future__ import annotations

import re
import tomllib
import urllib.parse
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from forecasting_tools.data_models.questions import (
    DateQuestion,
    DiscreteQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)

from agent.answer import Answer, AnswerError, answer_format, read_answer
from agent.limits import FINISH_RESERVE_S, AgentLimits
from agent.protocol import BadAction, parse_action
from agent.tools import Toolbox, ToolUsage
from agent.web import AccessRules

_MAX_CRITERIA_CHARS = 5000
_MAX_FINE_PRINT_CHARS = 2500
_MAX_BACKGROUND_CHARS = 1500
_SHORTEN_THRESHOLD_CHARS = 500
_SHORTEN_KEEP_CHARS = 400
_MAX_CONSECUTIVE_BAD_REPLIES = 3
_MAX_TOOL_TIMEOUT_S = 45.0
_MAX_LOG_ARG_CHARS = 300
_MAX_LOG_ERROR_CHARS = 300
_CLOSING_TAG_RE = re.compile(r"</tool_result", flags=re.IGNORECASE)
_LAST_REPLY_TEXT = "This is your last reply. Use finish now with your best forecast."


class AgentFailed(RuntimeError):
    """Raised when the agent exhausts retries, steps, time, or context without a valid finish."""


@dataclass(frozen=True)
class AgentTexts:
    """Loaded prompt, playbook, expanded source catalog, and per-host credit lines."""

    prompt: str
    playbook: str
    sources: str
    credits: dict[str, str]


@dataclass(frozen=True)
class AgentRun:
    """Outcome of a completed agent run: validated answer, tool usage, and read page hosts."""

    answer: Answer
    usage: ToolUsage
    hosts: tuple[str, ...]


def _fill_date_placeholders(text: str, today: date) -> str:
    replacements = {
        "{today}": today.isoformat(),
        "{month_ago}": (today - timedelta(days=30)).isoformat(),
        "{year}": str(today.year),
        "{last_year}": str(today.year - 1),
    }
    out = text
    for placeholder, val in replacements.items():
        out = out.replace(placeholder, val)
    return out


def _read_text_file(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ValueError(f"cannot read {path.name}: {exc}") from exc
    if not text:
        raise ValueError(f"{path.name}: file is empty")
    return text


def _require_str_list(table: Mapping[str, Any], field: str, file_name: str) -> tuple[str, ...]:
    raw = table.get(field)
    if not isinstance(raw, list) or not all(isinstance(x, str) and x.strip() for x in raw):
        raise ValueError(f"{file_name}: access.{field} must be a list of non-empty strings")
    return tuple(x.strip() for x in raw)


def load_texts(folder: Path, *, today: date) -> tuple[AgentTexts, AccessRules]:
    """Read `prompt.md`, `playbook.md`, and `sources.toml` from `folder` and expand dates.

    Replaces `{today}`, `{month_ago}` (`today - 30 days`), `{year}`, and
    `{last_year}` in source URLs and descriptions. Raises `ValueError` naming
    the bad file and field when any file is missing or malformed.
    """
    folder = Path(folder)
    prompt = _read_text_file(folder / "prompt.md")
    playbook = _read_text_file(folder / "playbook.md")

    sources_path = folder / "sources.toml"
    try:
        raw_toml = sources_path.read_text(encoding="utf-8")
        data = tomllib.loads(raw_toml)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"sources.toml: cannot load TOML ({exc})") from exc

    if data.get("schema_version") != 1 or isinstance(data.get("schema_version"), bool):
        raise ValueError("sources.toml: schema_version must be 1")

    access = data.get("access")
    if not isinstance(access, dict):
        raise ValueError("sources.toml: missing [access] table")
    user_agent = access.get("user_agent")
    if not isinstance(user_agent, str) or not user_agent.strip():
        raise ValueError("sources.toml: access.user_agent must be a non-empty string")
    rules = AccessRules(
        user_agent=user_agent.strip(),
        ai_names=_require_str_list(access, "ai_names", "sources.toml"),
        blocked_domains=_require_str_list(access, "blocked_domains", "sources.toml"),
        api_prefixes=_require_str_list(access, "api_prefixes", "sources.toml"),
    )

    raw_sources = data.get("source")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("sources.toml: must contain at least one [[source]] entry")

    lines = ["SOURCES (check these before web_search):"]
    credits: dict[str, str] = {}
    for idx, entry in enumerate(raw_sources):
        if not isinstance(entry, dict):
            raise ValueError(f"sources.toml: source[{idx}] must be a table")
        name = entry.get("name")
        raw_url = entry.get("url")
        raw_good = entry.get("good_for")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"sources.toml: source[{idx}].name must be a non-empty string")
        if not isinstance(raw_url, str) or not raw_url.strip():
            raise ValueError(f"sources.toml: source[{idx}].url must be a non-empty string")
        if not isinstance(raw_good, str) or not raw_good.strip():
            raise ValueError(f"sources.toml: source[{idx}].good_for must be a non-empty string")

        url = _fill_date_placeholders(raw_url.strip(), today)
        if "{" in url or "}" in url:
            raise ValueError(f"sources.toml: source[{idx}].url has unresolved placeholder: {url!r}")
        good_for = _fill_date_placeholders(raw_good.strip(), today)
        lines.append(f"- {name.strip()}: {url} — {good_for}")

        credit = entry.get("credit")
        if credit is not None:
            if not isinstance(credit, str) or not credit.strip():
                raise ValueError(f"sources.toml: source[{idx}].credit must be a non-empty string")
            host = (urllib.parse.urlsplit(url).hostname or "").lower().rstrip(".")
            if host:
                credits[host] = credit.strip()

    texts = AgentTexts(
        prompt=prompt,
        playbook=playbook,
        sources="\n".join(lines),
        credits=credits,
    )
    return texts, rules


def _cut(text: str | None, limit: int) -> str:
    if not text:
        return ""
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "..."


def _fmt_dt(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    aware = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return aware.strftime("%Y-%m-%d %H:%M UTC")


def _format_question(question: MetaculusQuestion, now: datetime) -> str:
    """Build the initial user message describing `question` (never including community prediction)."""
    now_aware = now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)
    lines: list[str] = [
        f"Current time (UTC): {now_aware.strftime('%Y-%m-%d %H:%M UTC')}",
        f"Question: {question.question_text}",
    ]
    if question.group_question_option:
        lines.append(f"Group option: {question.group_question_option}")
    lines.append(f"Type: {question.get_api_type_name()}")

    cond_type = getattr(question, "conditional_type", None)
    if cond_type in ("yes", "no"):
        lines.append(
            "Forecast only the child question, assuming the condition in the text resolved that way."
        )

    times: list[str] = []
    for label, dt_val in (
        ("open", question.open_time),
        ("close", question.close_time),
        ("scheduled_resolution", question.scheduled_resolution_time),
    ):
        formatted = _fmt_dt(dt_val)
        if formatted:
            times.append(f"{label}={formatted}")
    if times:
        lines.append("Times: " + ", ".join(times))

    if isinstance(question, MultipleChoiceQuestion):
        lines.append(f"Options: {question.options}")
    elif isinstance(question, (DiscreteQuestion, NumericQuestion)):
        if question.unit_of_measure:
            lines.append(f"Unit: {question.unit_of_measure}")
        lo_val = (
            question.nominal_lower_bound
            if isinstance(question, DiscreteQuestion) and question.nominal_lower_bound is not None
            else question.lower_bound
        )
        hi_val = (
            question.nominal_upper_bound
            if isinstance(question, DiscreteQuestion) and question.nominal_upper_bound is not None
            else question.upper_bound
        )
        lo_kind = "open" if question.open_lower_bound else "closed"
        hi_kind = "open" if question.open_upper_bound else "closed"
        lines.append(f"Bounds: lower={lo_val} ({lo_kind}), upper={hi_val} ({hi_kind})")
    elif isinstance(question, DateQuestion):
        lo_kind = "open" if question.open_lower_bound else "closed"
        hi_kind = "open" if question.open_upper_bound else "closed"
        lines.append(
            f"Bounds: lower={_fmt_dt(question.lower_bound)} ({lo_kind}), "
            f"upper={_fmt_dt(question.upper_bound)} ({hi_kind})"
        )

    criteria = _cut(question.resolution_criteria, _MAX_CRITERIA_CHARS)
    if criteria:
        lines.append(f"\nResolution criteria:\n{criteria}")
    fine_print = _cut(question.fine_print, _MAX_FINE_PRINT_CHARS)
    if fine_print:
        lines.append(f"\nFine print:\n{fine_print}")
    background = _cut(question.background_info, _MAX_BACKGROUND_CHARS)
    if background:
        lines.append(f"\nBackground:\n{background}")

    lines.append("\n" + answer_format(question))
    return "\n".join(lines)


def _sanitize_args_for_log(args: Mapping[str, Any], clean: Callable[[str], str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in args.items():
        if isinstance(val, list):
            out[key] = len(val)
        elif isinstance(val, str):
            scrubbed = clean(val)
            out[key] = scrubbed[:_MAX_LOG_ARG_CHARS]
        elif isinstance(val, (int, float, bool)) or val is None:
            out[key] = val
        else:
            out[key] = clean(str(val))[:_MAX_LOG_ARG_CHARS]
    return out


def _context_chars(messages: list[dict[str, str]]) -> int:
    return sum(len(m["content"]) for m in messages)


def _shorten_context_if_needed(
    messages: list[dict[str, str]],
    result_msg_indices: list[int],
    shortened_indices: set[int],
    max_context_chars: int,
) -> bool:
    """Shorten oldest tool results (> 500 chars) until total fits `max_context_chars`.

    Never modifies the system prompt, initial question, assistant replies, or
    the latest tool result. Returns True if context now fits, False if still
    above `max_context_chars`.
    """
    if _context_chars(messages) <= max_context_chars:
        return True

    # Exclude the latest tool result (result_msg_indices[-1]).
    for idx in result_msg_indices[:-1]:
        if _context_chars(messages) <= max_context_chars:
            return True
        if idx in shortened_indices:
            continue
        content = messages[idx]["content"]
        if len(content) <= _SHORTEN_THRESHOLD_CHARS:
            continue
        messages[idx]["content"] = content[:_SHORTEN_KEEP_CHARS] + "\n[older result shortened]"
        shortened_indices.add(idx)

    return _context_chars(messages) <= max_context_chars


def _break_closing_tags(text: str) -> str:
    return _CLOSING_TAG_RE.sub("< /tool_result", text)


def _append_last_reply_notice(messages: list[dict[str, str]]) -> None:
    if messages and messages[-1]["role"] == "user":
        if _LAST_REPLY_TEXT not in messages[-1]["content"]:
            messages[-1]["content"] = messages[-1]["content"] + "\n" + _LAST_REPLY_TEXT
    else:
        messages.append({"role": "user", "content": _LAST_REPLY_TEXT})


async def run_agent(
    question: MetaculusQuestion,
    *,
    ask: Callable[[list[dict[str, str]], float], Awaitable[str]],
    toolbox: Toolbox,
    limits: AgentLimits,
    texts: AgentTexts,
    now: datetime,
    clock: Callable[[], float],
    time_left: Callable[[], float],
    record: Callable[[str, dict[str, Any]], None],
    clean: Callable[[str], str],
    archive: Callable[[str], str | None],
) -> AgentRun:
    """Run the multi-step forecasting conversation until a valid `finish` or failure.

    Executes asynchronously, passing the message history and an explicit time
    budget to `ask`. Ordinary turns leave `FINISH_RESERVE_S` for the final
    answer; forced finishes may use all remaining time and get one extra retry
    if the first forced reply is invalid. Emits one `agent_step` event per turn
    and exactly one `agent_finished` event on every exit (including errors and
    cancellation). Raises `AgentFailed` when no valid answer is produced, and
    lets non-timeout errors from `ask` pass through unchanged.
    """
    system_content = "\n\n".join([texts.prompt, texts.playbook, texts.sources, toolbox.describe()])
    user_content = _format_question(question, now)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]

    result_msg_indices: list[int] = []
    shortened_indices: set[int] = set()
    ok_hosts: list[str] = []

    step = 0
    bad_replies = 0
    bad_answers = 0
    consecutive_bad = 0
    forced_by: str | None = None
    forced_extra_used = False
    finished_ok = False
    finished_error: str | None = None

    def _emit_step(
        *,
        tool: str | None,
        args: dict[str, Any],
        status: str,
        seconds: float,
        ask_seconds: float,
        chars: int,
        text_sha256: str | None,
        log: dict[str, Any],
    ) -> None:
        record(
            "agent_step",
            {
                "step": step,
                "tool": tool,
                "args": args,
                "status": status,
                "seconds": seconds,
                "ask_seconds": ask_seconds,
                "chars": chars,
                "context_chars": _context_chars(messages),
                "shortened": len(shortened_indices),
                "text_sha256": text_sha256,
                "log": log,
            },
        )

    try:
        while True:
            fits = _shorten_context_if_needed(
                messages, result_msg_indices, shortened_indices, limits.max_context_chars
            )

            if forced_by is None:
                if time_left() <= FINISH_RESERVE_S:
                    forced_by = "time"
                elif step >= limits.max_steps - 1:
                    forced_by = "steps"
                elif not fits:
                    forced_by = "size"

            if forced_by is not None:
                _append_last_reply_notice(messages)
                ask_timeout = max(0.0, time_left())
            else:
                ask_timeout = max(0.0, time_left() - FINISH_RESERVE_S)

            ask_t0 = clock()
            try:
                reply = await ask(list(messages), ask_timeout)
            except TimeoutError:
                ask_seconds = max(0.0, clock() - ask_t0)
                step += 1
                _emit_step(
                    tool=None,
                    args={},
                    status="ask_timeout",
                    seconds=0.0,
                    ask_seconds=ask_seconds,
                    chars=0,
                    text_sha256=None,
                    log={"error": "ask timed out"},
                )
                if forced_by is not None:
                    raise AgentFailed("model timed out during forced finish") from None
                forced_by = "ask_timeout"
                messages.append(
                    {
                        "role": "user",
                        "content": f"Your previous reply timed out. {_LAST_REPLY_TEXT}",
                    }
                )
                continue

            ask_seconds = max(0.0, clock() - ask_t0)
            step += 1
            messages.append({"role": "assistant", "content": reply})

            try:
                action = parse_action(reply)
            except BadAction as exc:
                bad_replies += 1
                consecutive_bad += 1
                err_msg = clean(str(exc))
                _emit_step(
                    tool=None,
                    args={},
                    status="bad_reply",
                    seconds=0.0,
                    ask_seconds=ask_seconds,
                    chars=0,
                    text_sha256=None,
                    log={"error": err_msg[:_MAX_LOG_ERROR_CHARS]},
                )
                if consecutive_bad >= _MAX_CONSECUTIVE_BAD_REPLIES:
                    raise AgentFailed(
                        f"stopped after {_MAX_CONSECUTIVE_BAD_REPLIES} consecutive invalid replies"
                    ) from exc
                if forced_by is not None:
                    if forced_extra_used:
                        raise AgentFailed(f"invalid final reply: {err_msg}") from exc
                    forced_extra_used = True
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Invalid reply: {err_msg}. {_LAST_REPLY_TEXT}",
                        }
                    )
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Invalid reply: {err_msg}. Send exactly one JSON object.",
                        }
                    )
                continue

            consecutive_bad = 0

            if action.tool == "finish":
                try:
                    answer = read_answer(action.args, question)
                except AnswerError as exc:
                    bad_answers += 1
                    err_msg = clean(str(exc))
                    _emit_step(
                        tool="finish",
                        args={},
                        status="bad_answer",
                        seconds=0.0,
                        ask_seconds=ask_seconds,
                        chars=0,
                        text_sha256=None,
                        log={"error": err_msg[:_MAX_LOG_ERROR_CHARS]},
                    )
                    if forced_by is not None:
                        if forced_extra_used:
                            raise AgentFailed(f"invalid final answer: {err_msg}") from exc
                        forced_extra_used = True
                        messages.append(
                            {
                                "role": "user",
                                "content": f"Invalid answer: {err_msg}. {_LAST_REPLY_TEXT}",
                            }
                        )
                    else:
                        messages.append(
                            {
                                "role": "user",
                                "content": f"Invalid answer: {err_msg}. Fix the answer and call finish again.",
                            }
                        )
                    continue

                _emit_step(
                    tool="finish",
                    args={},
                    status="ok",
                    seconds=0.0,
                    ask_seconds=ask_seconds,
                    chars=len(answer.reasoning),
                    text_sha256=None,
                    log={},
                )
                finished_ok = True
                return AgentRun(answer=answer, usage=toolbox.usage(), hosts=tuple(ok_hosts))

            # Non-finish tool while forced to finish -> no tool call; allow one extra retry
            if forced_by is not None:
                _emit_step(
                    tool=action.tool,
                    args=_sanitize_args_for_log(action.args, clean),
                    status="limit",
                    seconds=0.0,
                    ask_seconds=ask_seconds,
                    chars=0,
                    text_sha256=None,
                    log={"error": "forced finish: must use finish"},
                )
                if forced_extra_used:
                    raise AgentFailed("agent did not call finish on its final reply")
                forced_extra_used = True
                messages.append(
                    {
                        "role": "user",
                        "content": (f"Tool {action.tool!r} cannot run now. {_LAST_REPLY_TEXT}"),
                    }
                )
                continue

            tool_t0 = clock()
            tool_timeout = min(_MAX_TOOL_TIMEOUT_S, max(0.001, time_left()))
            res = await toolbox.call(action.tool, action.args, timeout_s=tool_timeout)
            tool_seconds = max(0.0, clock() - tool_t0)

            scrubbed_text = _break_closing_tags(clean(res.text))
            text_sha: str | None = None
            if res.keep_text and res.status == "ok" and scrubbed_text:
                text_sha = archive(scrubbed_text)

            if action.tool == "open_page" and res.status == "ok":
                final_url = res.log.get("final_url")
                if isinstance(final_url, str):
                    host = (urllib.parse.urlsplit(final_url).hostname or "").lower().rstrip(".")
                    if host and host not in ok_hosts:
                        ok_hosts.append(host)

            usage_now = toolbox.usage()
            replies_left = max(0, limits.max_steps - step)
            result_content = (
                f'<tool_result tool="{action.tool}" status="{res.status}">\n'
                f"{scrubbed_text}\n"
                f"</tool_result>\n"
                f"Left: {replies_left} replies, {usage_now.searches_left} searches, {usage_now.pages_left} pages."
            )
            messages.append({"role": "user", "content": result_content})
            result_msg_indices.append(len(messages) - 1)

            _emit_step(
                tool=action.tool,
                args=_sanitize_args_for_log(action.args, clean),
                status=res.status,
                seconds=tool_seconds,
                ask_seconds=ask_seconds,
                chars=len(scrubbed_text),
                text_sha256=text_sha,
                log=res.log,
            )
    except BaseException as exc:
        err_text = clean(f"{type(exc).__name__}: {exc}")
        finished_error = err_text[:_MAX_LOG_ERROR_CHARS]
        raise
    finally:
        usage_final = toolbox.usage()
        record(
            "agent_finished",
            {
                "ok": finished_ok,
                "error": finished_error,
                "steps": step,
                "bad_replies": bad_replies,
                "bad_answers": bad_answers,
                "forced_by": forced_by,
                "searches": usage_final.searches,
                "pages": usage_final.pages,
                "outcomes": usage_final.outcomes,
                "evidence": usage_final.evidence,
            },
        )
