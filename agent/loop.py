"""Conversation loop, prompt loading, context trimming, and event logging for the agent.

Called by `bot_runtime.agent_bot` (`load_texts`, `run_agent`) and offline
tests. Does not import `bot_runtime`: receives `ask`, `clock`, `time_left`,
`record`, `clean`, and `archive` as callables so the entire agent loop can run
deterministically offline.
"""

from __future__ import annotations

import logging
import math
import re
import tomllib
import urllib.parse
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    DateQuestion,
    DiscreteQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)

from agent.answer import (
    Answer,
    AnswerError,
    answer_format,
    early_format,
    read_answer,
    read_early,
)
from agent.calc import CalcRange
from agent.confidence import (
    Note,
    PriceCheck,
    Start,
    check_price,
    price_level,
    read_class,
    read_start,
)
from agent.limits import FINISH_RESERVE_S, AgentLimits
from agent.number_check import NumberProblem, find_problem, inputs_found, problem_text
from agent.protocol import BadAction, cut_after_first_action, parse_action
from agent.tools import Toolbox, ToolResult, ToolUsage
from agent.web import AccessRules
from forecast_log.records import member_value

_MAX_CRITERIA_CHARS = 5000
_MAX_FINE_PRINT_CHARS = 2500
_MAX_BACKGROUND_CHARS = 1500
_SHORTEN_THRESHOLD_CHARS = 500
_SHORTEN_KEEP_CHARS = 400
_MAX_CONSECUTIVE_BAD_REPLIES = 3
_MAX_TOOL_TIMEOUT_S = 45.0
_MAX_LOG_ARG_CHARS = 300
_MAX_LOG_ERROR_CHARS = 300
_CHECK_TIME_MARGIN_S = 120.0
_HINT_MIN_TIME_S = 300.0
_MAX_AUTO_QUERY_CHARS = 300
_MAX_CLASS_RAW_CHARS = 40
NUMBER_CHECK_S: float = 300.0
_METHODS_TOP_KEYS = frozenset({"schema_version", "class"})
_METHODS_ENTRY_KEYS = frozenset({"name", "fits", "start", "check"})
_LOOKUP_TOOLS: tuple[str, ...] = ("web_search", "open_page", "fred_series")
_CLOSING_TAG_RE = re.compile(r"</tool_result", flags=re.IGNORECASE)
_LAST_REPLY_TEXT = "This is your last reply. Use finish now with your best forecast."
_ASK_CHECK_TEXT = (
    "Not accepted yet: you have not looked anything up, and your memory may be out of date. "
    "Pick the fact your forecast depends on most that could have changed, and check it now "
    "with one search, page or data tool. Then finish again, with the same forecast if the "
    "fact holds or a corrected one if it does not."
)
_AUTO_SEARCH_NOTE = (
    "You had not checked anything, so this search was made for you. It may be irrelevant. "
    "Compare it with what you remembered, look further if you need to, then finish."
)
_CUT_ACTIONS_NOTE = (
    "Only the first action of your reply was used; the rest was removed, because results come "
    "only from the tools. Before you finish, look up the fact most likely to have changed "
    "since your memory ends."
)
_EARLY_REMINDER_TEXT = 'If your next reply uses a tool, add your present "estimate".'

logger = logging.getLogger(__name__)


class AgentFailed(RuntimeError):
    """Raised when the agent exhausts retries, steps, time, or context without a valid finish."""


@dataclass(frozen=True)
class ClassMethod:
    """One question-class entry loaded from `agent/methods.toml`."""

    name: str
    fits: str
    start: str
    check: str


@dataclass(frozen=True)
class AgentTexts:
    """Loaded prompt, playbook, expanded source catalog, per-host credits, and class methods."""

    prompt: str
    playbook: str
    sources: str
    credits: dict[str, str]
    methods: tuple[ClassMethod, ...] = ()


@dataclass(frozen=True)
class AnswerContext:
    """Class, starting point, and price check attached to one specific agent answer."""

    class_name: str | None
    class_raw: str | None
    start: Start | None
    check: PriceCheck
    value: float | None


@dataclass(frozen=True)
class AgentRun:
    """Outcome of a completed agent run: answer, usage, hosts, collected notes, and answer context."""

    answer: Answer
    usage: ToolUsage
    hosts: tuple[str, ...]
    notes: tuple[Note, ...]
    context: AnswerContext
    first_context: AnswerContext | None
    early: bool = False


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


def _load_methods(folder: Path) -> tuple[ClassMethod, ...]:
    """Read and validate `methods.toml`, requiring exact keys, unique names, and `OTHER`."""
    methods_path = folder / "methods.toml"
    try:
        raw_toml = methods_path.read_text(encoding="utf-8")
        data = tomllib.loads(raw_toml)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"methods.toml: cannot load TOML ({exc})") from exc

    extra_top = sorted(set(data.keys()) - _METHODS_TOP_KEYS)
    missing_top = sorted(_METHODS_TOP_KEYS - set(data.keys()))
    if extra_top:
        raise ValueError(f"methods.toml: unknown top-level key(s): {extra_top}")
    if missing_top:
        raise ValueError(f"methods.toml: missing top-level key(s): {missing_top}")

    sv = data.get("schema_version")
    if sv != 1 or isinstance(sv, bool):
        raise ValueError("methods.toml: schema_version must be 1")

    raw_classes = data.get("class")
    if not isinstance(raw_classes, list) or not raw_classes:
        raise ValueError("methods.toml: must contain at least one [[class]] entry")

    methods: list[ClassMethod] = []
    seen_names: set[str] = set()
    for idx, entry in enumerate(raw_classes):
        if not isinstance(entry, dict):
            raise ValueError(f"methods.toml: class[{idx}] must be a table")
        extra_keys = sorted(set(entry.keys()) - _METHODS_ENTRY_KEYS)
        missing_keys = sorted(_METHODS_ENTRY_KEYS - set(entry.keys()))
        if extra_keys:
            raise ValueError(f"methods.toml: class[{idx}] has unknown key(s): {extra_keys}")
        if missing_keys:
            raise ValueError(f"methods.toml: class[{idx}] missing key(s): {missing_keys}")

        vals: dict[str, str] = {}
        for field in ("name", "fits", "start", "check"):
            raw_val = entry.get(field)
            if not isinstance(raw_val, str) or not raw_val.strip():
                raise ValueError(f"methods.toml: class[{idx}].{field} must be a non-empty string")
            vals[field] = raw_val.strip()

        norm_name = vals["name"].upper()
        if norm_name in seen_names:
            raise ValueError(f"methods.toml: duplicate class name {vals['name']!r}")
        seen_names.add(norm_name)
        methods.append(ClassMethod(**vals))

    if "OTHER" not in seen_names:
        raise ValueError("methods.toml: missing required class 'OTHER'")

    return tuple(methods)


def _render_methods(texts: AgentTexts) -> str:
    """Format the `METHODS` prompt section followed by the closing paragraph of the playbook."""
    lines = ['METHODS (put the name in "class"; the resolution text decides, not the title):']
    for method in texts.methods:
        lines.append(f"- {method.name} ({method.fits}): {method.start} Check: {method.check}")
    paragraphs = [p.strip() for p in texts.playbook.split("\n\n") if p.strip()]
    if paragraphs:
        lines.append("")
        lines.append(paragraphs[-1])
    return "\n".join(lines)


def _method_check_text(methods: tuple[ClassMethod, ...], class_name: str | None) -> str:
    if class_name is not None:
        for method in methods:
            if method.name == class_name:
                return method.check
    for method in methods:
        if method.name.upper() == "OTHER":
            return method.check
    return "Read the resolution text again and check the fact it depends on most."


def _fmt_pct_short(prob: float) -> str:
    return f"{prob * 100.0:.1f}".rstrip("0").rstrip(".")


def _format_look_again(probability: float, price: float, check_text: str) -> str:
    return (
        f"Not accepted yet: you say {_fmt_pct_short(probability)}% and the price you found for "
        f"the same question says {_fmt_pct_short(price)}%. On past questions, forecasts this far "
        "from such a price usually did worse than the price itself.\n"
        f"Do this once: {check_text}\n"
        "Then finish again. Keep your number only if you can name a dated fact that the price "
        "could not include. Otherwise move to the price. If the price turns out to be for "
        "another question, set same_question to false."
    )


def load_texts(folder: Path, *, today: date) -> tuple[AgentTexts, AccessRules]:
    """Read `prompt.md`, `playbook.md`, `sources.toml`, and `methods.toml` from `folder`.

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

    methods = _load_methods(folder)
    texts = AgentTexts(
        prompt=prompt,
        playbook=playbook,
        sources="\n".join(lines),
        credits=credits,
        methods=methods,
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


def _format_question(question: MetaculusQuestion, now: datetime, by_class: bool = False) -> str:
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

    lines.append("\n" + answer_format(question, by_class=by_class))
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
    by_class: bool = False,
    early_answer: bool = False,
    another_try: Callable[[], bool] = lambda: False,
    held: AgentRun | None = None,
    hold: Callable[[AgentRun], None] = lambda _run: None,
    money_short: Callable[[list[dict[str, str]]], bool] = lambda _messages: False,
) -> AgentRun:
    """Run the multi-step forecasting conversation until a valid `finish` or failure.

    Executes asynchronously, passing the message history and an explicit time
    budget to `ask`. When `by_class=True`, replaces the playbook with `METHODS`,
    reads `class` and `start` on `finish`, and asks for one extra `look_again`
    check when a binary forecast is more than 0.20 away from a usable market
    price. Asks back at most once (`number_check`, bounded by `NUMBER_CHECK_S`)
    when a number question (or a yes/no question of class MARKET or COUNT) lacks
    a calculation or when a MARKET or COUNT range is narrower than 0.7x the
    latest calculation. When `early_answer=True`, asks for an `estimate`
    alongside tool calls after at least one result has been read, keeps the last
    valid estimate, and returns it (or a `held` estimate from an earlier try) if
    the run breaks off on the final try. Asks for the final answer when time,
    replies, or context space run out, and also when `money_short(messages)`
    says so and something was read already. Gates tool hints by auto-search, remaining
    replies, and remaining time based on the slowest model reply so far,
    recording `hints` and `hint_withheld` on `agent_step` whenever a tool
    produces a hint. Emits one `agent_step` event per turn and
    exactly one `agent_finished` event on every exit. Raises `AgentFailed` when
    no valid answer is produced, and lets non-timeout errors from `ask` pass
    through unchanged. The `agent_finished` event also says what happened to the
    ends of a number or date answer (`tails`, see `agent.answer.Answer`).
    """
    held_event: list[dict[str, Any]] = []

    def hold_back(name: str, payload: dict[str, Any]) -> None:
        if name == "agent_finished":
            held_event.append(payload)
        else:
            record(name, payload)

    run: AgentRun | None = None
    try:
        run = await _run_agent(
            question,
            ask=ask,
            toolbox=toolbox,
            limits=limits,
            texts=texts,
            now=now,
            clock=clock,
            time_left=time_left,
            record=hold_back,
            clean=clean,
            archive=archive,
            by_class=by_class,
            early_answer=early_answer,
            another_try=another_try,
            held=held,
            hold=hold,
            money_short=money_short,
        )
        return run
    finally:
        for payload in held_event:
            payload["tails"] = run.answer.tails if run is not None else None
            record("agent_finished", payload)


async def _run_agent(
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
    by_class: bool = False,
    early_answer: bool = False,
    another_try: Callable[[], bool] = lambda: False,
    held: AgentRun | None = None,
    hold: Callable[[AgentRun], None] = lambda _run: None,
    money_short: Callable[[list[dict[str, str]]], bool] = lambda _messages: False,
) -> AgentRun:
    """Do the work of `run_agent`, which adds `tails` to the `agent_finished` event."""
    guide_text = _render_methods(texts) if by_class else texts.playbook
    system_content = "\n\n".join([texts.prompt, guide_text, texts.sources, toolbox.describe()])
    user_content = _format_question(question, now, by_class=by_class)
    if early_answer:
        user_content = f"{user_content}\n\n{early_format(question)}"
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]

    result_msg_indices: list[int] = []
    shortened_indices: set[int] = set()
    ok_hosts: list[str] = []
    notes: list[Note] = []

    step = 0
    slowest_ask_s = 0.0
    bad_replies = 0
    bad_answers = 0
    cut_replies = 0
    unchecked = 0
    consecutive_bad = 0
    asked_to_check = False
    asked_look_again = False
    auto_searched = False
    auto_search_useful = 0
    kept_answer: Answer | None = None
    kept_context: AnswerContext | None = None
    first_context: AnswerContext | None = None
    kept_answer_used = False
    early_ans: Answer | None = None
    early_step: int | None = None
    early_after_kept = False
    used_early = False
    early_from: str | None = None
    unexpected_error = False
    in_ask = False
    step_estimate: dict[str, Any] | None = None
    no_evidence_reason: str | None = None
    forced_by: str | None = None
    forced_extra_used = False
    finished_ok = False
    finished_error: str | None = None
    calcs: list[CalcRange] = []
    first_finish_seen = False
    number_problem_first: str | None = None
    number_problem_last: str | None = None
    number_check_state: str | None = None
    number_check_deadline: float | None = None
    today = now.astimezone(UTC).date() if now.tzinfo is not None else now.date()
    method_names = tuple(m.name for m in texts.methods)

    def _fred_succeeded() -> bool:
        return toolbox.usage().outcomes.get("fred_series", {}).get("ok", 0) > 0

    def _logged_tool_args(tool_name: str, args_map: Mapping[str, Any]) -> dict[str, Any]:
        if tool_name == "range_from_last" and _fred_succeeded():
            filtered = {k: v for k, v in args_map.items() if k != "value"}
            return _sanitize_args_for_log(filtered, clean)
        return _sanitize_args_for_log(args_map, clean)

    def _number_check_skip_reason(
        problem: NumberProblem | None,
        ctx_obj: AnswerContext,
    ) -> str:
        if problem is None:
            return "not_needed"
        if not problem.ask:
            return "only_logged"
        if not toolbox.has("range_from_last"):
            return "no_tool"
        if forced_by is not None:
            return "skipped_forced"
        if limits.max_steps - step < 3:
            return "skipped_steps"
        needed_s = FINISH_RESERVE_S + max(
            _HINT_MIN_TIME_S, 2.0 * slowest_ask_s + _MAX_TOOL_TIMEOUT_S
        )
        if time_left() <= needed_s:
            return "skipped_time"
        if (
            isinstance(question, BinaryQuestion)
            and ctx_obj.check.price is not None
            and ctx_obj.value is not None
        ):
            _, price_dist = price_level(ctx_obj.value, ctx_obj.check.price)
            if price_dist <= 0.20:
                return "skipped_price"
        return ""

    def _build_context(action_args: Mapping[str, Any], answer_obj: Answer) -> AnswerContext:
        is_binary = isinstance(question, BinaryQuestion)
        val = float(answer_obj.prediction) if is_binary else None
        if not by_class:
            return AnswerContext(
                class_name=None,
                class_raw=None,
                start=None,
                check=PriceCheck(price=None, age_days=None, refused="no_start"),
                value=val,
            )
        raw_cls = action_args.get("class")
        class_raw = (
            clean(raw_cls).strip()[:_MAX_CLASS_RAW_CHARS]
            if isinstance(raw_cls, str) and raw_cls.strip()
            else None
        )
        class_name = read_class(raw_cls, method_names)
        start = read_start(action_args.get("start"))
        pcheck = (
            check_price(start, notes, today)
            if is_binary
            else PriceCheck(price=None, age_days=None, refused="no_start")
        )
        return AnswerContext(
            class_name=class_name,
            class_raw=class_raw,
            start=start,
            check=pcheck,
            value=val,
        )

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
        cut_actions: int,
        hints: tuple[str, ...] | None = None,
        hint_withheld: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {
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
            "cut_actions": cut_actions,
        }
        if early_answer:
            payload["estimate"] = step_estimate
        if hints is not None:
            payload["hints"] = list(hints)
            payload["hint_withheld"] = hint_withheld
        record("agent_step", payload)

    def _build_this_try_early_run() -> AgentRun:
        assert early_ans is not None
        val = float(early_ans.prediction) if isinstance(question, BinaryQuestion) else None
        return AgentRun(
            answer=early_ans,
            usage=toolbox.usage(),
            hosts=tuple(ok_hosts),
            notes=tuple(notes),
            context=AnswerContext(
                class_name=None,
                class_raw=None,
                start=None,
                check=PriceCheck(price=None, age_days=None, refused="no_start"),
                value=val,
            ),
            first_context=None,
            early=True,
        )

    def _hint_withheld_reason(*, is_auto_search: bool, replies_left: int) -> str | None:
        """Return why a tool hint should be withheld, or None if the model should see it."""
        if is_auto_search:
            return "auto_search"
        if replies_left < 2:
            return "replies"
        needed_s = FINISH_RESERVE_S + max(
            _HINT_MIN_TIME_S, 2.0 * slowest_ask_s + _MAX_TOOL_TIMEOUT_S
        )
        if time_left() <= needed_s:
            return "time"
        return None

    def _process_tool_result(
        tool_name: str,
        res: ToolResult,
        *,
        extra_note: str | None = None,
        append_message: bool = True,
        is_auto_search: bool = False,
    ) -> tuple[str, str | None, str | None]:
        """Clean, archive, track hosts, gate any hint, and optionally append one wrapped `<tool_result>` message."""
        scrubbed_text = _break_closing_tags(clean(res.text))
        text_sha: str | None = None
        if res.keep_text and res.status == "ok" and scrubbed_text:
            text_sha = archive(scrubbed_text)

        if res.status == "ok" and scrubbed_text:
            notes.append(Note(step=step, tool=tool_name, text=scrubbed_text, sha256=text_sha))

        if tool_name == "open_page" and res.status == "ok":
            final_url = res.log.get("final_url")
            if isinstance(final_url, str):
                host = (urllib.parse.urlsplit(final_url).hostname or "").lower().rstrip(".")
                if host and host not in ok_hosts:
                    ok_hosts.append(host)

        replies_left = max(0, limits.max_steps - step)
        hint_withheld = (
            _hint_withheld_reason(is_auto_search=is_auto_search, replies_left=replies_left)
            if res.hint
            else None
        )

        if append_message:
            usage_now = toolbox.usage()
            result_content = (
                f'<tool_result tool="{tool_name}" status="{res.status}">\n'
                f"{scrubbed_text}\n"
                f"</tool_result>\n"
                f"Left: {replies_left} replies, {usage_now.searches_left} searches, {usage_now.pages_left} pages."
            )
            if res.hint and hint_withheld is None:
                result_content = f"{result_content}\n{res.hint}"
            if extra_note:
                result_content = f"{result_content}\n{extra_note}"
            if early_answer and forced_by is None and usage_now.evidence:
                result_content = f"{result_content}\n{_EARLY_REMINDER_TEXT}"
            messages.append({"role": "user", "content": result_content})
            result_msg_indices.append(len(messages) - 1)

        return scrubbed_text, text_sha, hint_withheld

    try:
        while True:
            if number_check_deadline is not None and clock() >= number_check_deadline:
                raise AgentFailed("no new answer in time after the question back")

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
                elif toolbox.usage().evidence and money_short(messages):
                    forced_by = "money"

            if forced_by is not None:
                _append_last_reply_notice(messages)
                ask_timeout = max(0.0, time_left())
            else:
                ask_timeout = max(0.0, time_left() - FINISH_RESERVE_S)

            if number_check_deadline is not None:
                nc_rem = number_check_deadline - clock()
                if nc_rem <= 0.0:
                    raise AgentFailed("no new answer in time after the question back")
                ask_timeout = min(ask_timeout, nc_rem)

            step_estimate = None
            ask_t0 = clock()
            in_ask = True
            try:
                reply = await ask(list(messages), ask_timeout)
            except TimeoutError:
                in_ask = False
                ask_seconds = max(0.0, clock() - ask_t0)
                slowest_ask_s = max(slowest_ask_s, ask_seconds)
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
                    cut_actions=0,
                )
                if number_check_deadline is not None:
                    raise AgentFailed("no new answer in time after the question back") from None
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
            in_ask = False

            ask_seconds = max(0.0, clock() - ask_t0)
            slowest_ask_s = max(slowest_ask_s, ask_seconds)
            step += 1
            shown, cut_actions = cut_after_first_action(reply)
            if cut_actions > 0:
                cut_replies += 1
            messages.append({"role": "assistant", "content": shown})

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
                    text_sha256=archive(clean(reply)),
                    log={"error": err_msg[:_MAX_LOG_ERROR_CHARS]},
                    cut_actions=cut_actions,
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
                    answer = read_answer(action.args, question, now=now)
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
                        cut_actions=cut_actions,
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
                        usage_now = toolbox.usage()
                        has_lookup = any(toolbox.has(t) for t in _LOOKUP_TOOLS)
                        if (
                            not usage_now.evidence
                            and usage_now.lookups_tried == 0
                            and has_lookup
                            and not asked_to_check
                        ):
                            asked_to_check = True
                            reply_msg = (
                                f"Invalid answer: {err_msg}. Fix the answer and call finish again."
                                f"\n{_ASK_CHECK_TEXT}"
                            )
                        else:
                            reply_msg = (
                                f"Invalid answer: {err_msg}. Fix the answer and call finish again."
                            )
                        messages.append({"role": "user", "content": reply_msg})
                    continue

                ctx = _build_context(action.args, answer)
                current_problem: NumberProblem | None = None
                current_problem_msg: str | None = None
                if not isinstance(question, (NumericQuestion, DiscreteQuestion, BinaryQuestion)):
                    if not first_finish_seen:
                        first_finish_seen = True
                        number_problem_first = None
                    number_problem_last = None
                    if number_check_state != "asked":
                        number_check_state = "other_type"
                else:
                    try:
                        is_number_q = isinstance(question, (NumericQuestion, DiscreteQuestion))
                        closed_lower = (
                            question.lower_bound
                            if (is_number_q and not question.open_lower_bound)
                            else None
                        )
                        closed_upper = (
                            question.upper_bound
                            if (is_number_q and not question.open_upper_bound)
                            else None
                        )
                        outcome_step: float | None = None
                        if isinstance(question, DiscreteQuestion):
                            cdf_size = question.cdf_size or 201
                            outcome_step = (question.upper_bound - question.lower_bound) / (
                                cdf_size - 1
                            )
                        current_problem = find_problem(
                            answer.percentiles,
                            calcs,
                            class_name=ctx.class_name,
                            closed_lower=closed_lower,
                            closed_upper=closed_upper,
                            outcome_step=outcome_step,
                        )
                        if current_problem is not None and current_problem.ask:
                            current_problem_msg = problem_text(
                                current_problem,
                                is_number=is_number_q,
                                class_name=ctx.class_name,
                                has_fred=toolbox.has("fred_series"),
                            )
                        prob_label: str | None = (
                            current_problem.kind if current_problem is not None else None
                        )
                    except Exception as exc:  # noqa: BLE001 - a check failure must never lose the answer
                        logger.warning(
                            "Number check failed (%s); accepting answer",
                            type(exc).__name__,
                        )
                        current_problem = None
                        current_problem_msg = None
                        prob_label = "error"

                    if not first_finish_seen:
                        first_finish_seen = True
                        number_problem_first = prob_label
                    number_problem_last = prob_label
                    if number_check_state != "asked":
                        early_skip = _number_check_skip_reason(current_problem, ctx)
                        number_check_state = early_skip if early_skip else "only_logged"

                usage_now = toolbox.usage()
                has_lookup = any(toolbox.has(t) for t in _LOOKUP_TOOLS)
                if usage_now.evidence:
                    no_evidence_reason = None
                elif forced_by is not None:
                    no_evidence_reason = "forced"
                elif not has_lookup:
                    no_evidence_reason = "no_tool"
                elif time_left() <= FINISH_RESERVE_S + _CHECK_TIME_MARGIN_S:
                    no_evidence_reason = "no_time"
                elif (
                    not asked_to_check
                    and usage_now.lookups_tried == 0
                    and step <= limits.max_steps - 2
                ):
                    asked_to_check = True
                    kept_answer = answer
                    kept_context = ctx
                    early_after_kept = False
                    unchecked += 1
                    _emit_step(
                        tool="finish",
                        args={},
                        status="unchecked",
                        seconds=0.0,
                        ask_seconds=ask_seconds,
                        chars=len(answer.reasoning),
                        text_sha256=None,
                        log={"value": member_value(answer.prediction)},
                        cut_actions=cut_actions,
                    )
                    messages.append({"role": "user", "content": _ASK_CHECK_TEXT})
                    continue
                elif toolbox.has("web_search") and not auto_searched:
                    auto_searched = True
                    kept_answer = answer
                    kept_context = ctx
                    early_after_kept = False
                    query = question.question_text[:_MAX_AUTO_QUERY_CHARS]
                    useful_before = usage_now.lookups_useful
                    tool_t0 = clock()
                    tool_timeout = min(_MAX_TOOL_TIMEOUT_S, max(0.001, time_left()))
                    res = await toolbox.call("web_search", {"query": query}, timeout_s=tool_timeout)
                    tool_seconds = max(0.0, clock() - tool_t0)
                    useful_after = toolbox.usage().lookups_useful
                    brought_evidence = useful_after > useful_before

                    step_log: dict[str, Any] = {
                        "value": member_value(answer.prediction),
                        "auto_search": res.status,
                        "query": clean(query),
                        "hits": res.log.get("hits", []),
                    }
                    for key in ("excerpt_chars", "kept_chars", "hits_dropped"):
                        if key in res.log:
                            step_log[key] = res.log[key]
                    if "error" in res.log:
                        step_log["error"] = res.log["error"]

                    if brought_evidence:
                        auto_search_useful = useful_after - useful_before
                        unchecked += 1
                        scrubbed_text, text_sha, hint_withheld = _process_tool_result(
                            "web_search",
                            res,
                            extra_note=_AUTO_SEARCH_NOTE,
                            append_message=True,
                            is_auto_search=True,
                        )
                        _emit_step(
                            tool="finish",
                            args={},
                            status="unchecked",
                            seconds=tool_seconds,
                            ask_seconds=ask_seconds,
                            chars=len(scrubbed_text),
                            text_sha256=text_sha,
                            log=step_log,
                            cut_actions=cut_actions,
                            hints=res.hint_names if res.hint else None,
                            hint_withheld=hint_withheld,
                        )
                        continue

                    scrubbed_text, text_sha, hint_withheld = _process_tool_result(
                        "web_search",
                        res,
                        append_message=False,
                        is_auto_search=True,
                    )
                    no_evidence_reason = "search_failed"
                    _emit_step(
                        tool="finish",
                        args={},
                        status="ok",
                        seconds=tool_seconds,
                        ask_seconds=ask_seconds,
                        chars=len(scrubbed_text),
                        text_sha256=text_sha,
                        log=step_log,
                        cut_actions=cut_actions,
                        hints=res.hint_names if res.hint else None,
                        hint_withheld=hint_withheld,
                    )
                    finished_ok = True
                    if not toolbox.usage().evidence and held is not None:
                        used_early = True
                        early_from = "earlier_try"
                        kept_answer_used = True
                        no_evidence_reason = None
                        return held
                    return AgentRun(
                        answer=answer,
                        usage=toolbox.usage(),
                        hosts=tuple(ok_hosts),
                        notes=tuple(notes),
                        context=ctx,
                        first_context=first_context,
                    )
                else:
                    no_evidence_reason = "ignored"

                if (
                    by_class
                    and isinstance(question, BinaryQuestion)
                    and ctx.check.price is not None
                    and ctx.value is not None
                    and not asked_look_again
                    and forced_by is None
                    and step <= limits.max_steps - 2
                    and time_left() > FINISH_RESERVE_S + _CHECK_TIME_MARGIN_S
                ):
                    _, dist = price_level(ctx.value, ctx.check.price)
                    if dist > 0.20:
                        asked_look_again = True
                        asked_to_check = True
                        auto_searched = True
                        kept_answer = answer
                        kept_context = ctx
                        early_after_kept = False
                        first_context = ctx
                        check_text = _method_check_text(texts.methods, ctx.class_name)
                        _emit_step(
                            tool="finish",
                            args={},
                            status="look_again",
                            seconds=0.0,
                            ask_seconds=ask_seconds,
                            chars=len(answer.reasoning),
                            text_sha256=None,
                            log={
                                "value": member_value(answer.prediction),
                                "price": ctx.check.price,
                                "distance": dist,
                            },
                            cut_actions=cut_actions,
                        )
                        messages.append(
                            {
                                "role": "user",
                                "content": _format_look_again(
                                    ctx.value, ctx.check.price, check_text
                                ),
                            }
                        )
                        continue

                if number_check_state != "asked" and isinstance(
                    question, (NumericQuestion, DiscreteQuestion, BinaryQuestion)
                ):
                    skip_reason = _number_check_skip_reason(current_problem, ctx)
                    if skip_reason:
                        number_check_state = skip_reason
                    else:
                        assert current_problem is not None and current_problem_msg is not None
                        number_check_state = "asked"
                        number_check_deadline = clock() + NUMBER_CHECK_S
                        kept_answer = answer
                        kept_context = ctx
                        early_after_kept = False
                        asked_to_check = True
                        auto_searched = True
                        _emit_step(
                            tool="finish",
                            args={},
                            status="number_check",
                            seconds=0.0,
                            ask_seconds=ask_seconds,
                            chars=len(answer.reasoning),
                            text_sha256=None,
                            log={
                                "value": member_value(answer.prediction),
                                "problem": current_problem.kind,
                                "share": round(current_problem.share, 2)
                                if current_problem.share is not None
                                else None,
                                "calc_tool": current_problem.tool,
                            },
                            cut_actions=cut_actions,
                        )
                        messages.append({"role": "user", "content": current_problem_msg})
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
                    cut_actions=cut_actions,
                )
                finished_ok = True
                if not toolbox.usage().evidence and held is not None:
                    used_early = True
                    early_from = "earlier_try"
                    kept_answer_used = True
                    no_evidence_reason = None
                    return held
                return AgentRun(
                    answer=answer,
                    usage=toolbox.usage(),
                    hosts=tuple(ok_hosts),
                    notes=tuple(notes),
                    context=ctx,
                    first_context=first_context,
                )

            tool_args = action.args
            if early_answer:
                ev_before = toolbox.usage().evidence
                raw_est = action.estimate
                misplaced = False
                if raw_est is None and "estimate" in tool_args:
                    misplaced = True
                    tool_args = {k: v for k, v in tool_args.items() if k != "estimate"}
                    raw_est = action.args["estimate"]

                if raw_est is None:
                    step_estimate = {
                        "status": "absent",
                        "evidence": ev_before,
                        "value": None,
                        "misplaced": misplaced,
                        "error": None,
                    }
                else:
                    try:
                        parsed_est = read_early(raw_est, question, clean=clean, now=now)
                        est_val = member_value(parsed_est.prediction)
                    except Exception as est_exc:  # noqa: BLE001 - bad estimate never aborts the run
                        step_estimate = {
                            "status": "invalid",
                            "evidence": ev_before,
                            "value": None,
                            "misplaced": misplaced,
                            "error": clean(str(est_exc))[:_MAX_LOG_ERROR_CHARS],
                        }
                    else:
                        step_estimate = {
                            "status": "valid",
                            "evidence": ev_before,
                            "value": est_val,
                            "misplaced": misplaced,
                            "error": None,
                        }
                        if ev_before:
                            early_ans = parsed_est
                            early_step = step
                            if kept_answer is not None:
                                early_after_kept = True

            # Non-finish tool while forced to finish -> no tool call; allow one extra retry
            if forced_by is not None:
                _emit_step(
                    tool=action.tool,
                    args=_logged_tool_args(action.tool, tool_args),
                    status="limit",
                    seconds=0.0,
                    ask_seconds=ask_seconds,
                    chars=0,
                    text_sha256=None,
                    log={"error": "forced finish: must use finish"},
                    cut_actions=cut_actions,
                )
                if forced_extra_used:
                    raise AgentFailed("agent did not call finish on its final reply")
                forced_extra_used = True
                forced_msg = f"Tool {action.tool!r} cannot run now. {_LAST_REPLY_TEXT}"
                if cut_actions > 0:
                    forced_msg = (
                        f"Your reply had more than one action. Send only finish. {forced_msg}"
                    )
                messages.append({"role": "user", "content": forced_msg})
                continue

            tool_t0 = clock()
            rem_for_tool = time_left()
            if number_check_deadline is not None:
                rem_for_tool = min(rem_for_tool, number_check_deadline - tool_t0)
            tool_timeout = min(_MAX_TOOL_TIMEOUT_S, max(0.001, rem_for_tool))
            res = await toolbox.call(action.tool, tool_args, timeout_s=tool_timeout)
            tool_seconds = max(0.0, clock() - tool_t0)

            if res.calc is not None:
                calcs.append(res.calc)

            step_tool_log = dict(res.log)
            if res.status == "ok" and action.tool in ("range_from_last", "count_from_totals"):
                lookup_texts = [n.text for n in notes if n.tool in _LOOKUP_TOOLS]
                if action.tool == "range_from_last":
                    input_nums = [float(tool_args["value"])]
                else:
                    input_nums = [float(pair[1]) for pair in tool_args["totals"]]
                step_tool_log["inputs_in_notes"] = inputs_found(input_nums, lookup_texts)

            scrubbed_text, text_sha, hint_withheld = _process_tool_result(
                action.tool,
                res,
                extra_note=_CUT_ACTIONS_NOTE if cut_actions > 0 else None,
            )

            _emit_step(
                tool=action.tool,
                args=_logged_tool_args(action.tool, tool_args),
                status=res.status,
                seconds=tool_seconds,
                ask_seconds=ask_seconds,
                chars=len(scrubbed_text),
                text_sha256=text_sha,
                log=step_tool_log,
                cut_actions=cut_actions,
                hints=res.hint_names if res.hint else None,
                hint_withheld=hint_withheld,
            )
    except Exception as exc:
        err_text = clean(f"{type(exc).__name__}: {exc}")
        finished_error = err_text[:_MAX_LOG_ERROR_CHARS]
        is_unexpected = (not in_ask) and not isinstance(exc, (AgentFailed, TimeoutError))
        exc_type_name = type(exc).__name__

        def _note_unexpected() -> None:
            nonlocal unexpected_error
            if is_unexpected:
                unexpected_error = True
                logger.error("Early answer covered unexpected error (%s)", exc_type_name)

        usage_now = toolbox.usage()

        if not usage_now.evidence and held is not None and not another_try():
            _note_unexpected()
            used_early = True
            early_from = "earlier_try"
            kept_answer_used = True
            finished_ok = True
            no_evidence_reason = None
            return held

        if kept_answer is not None and kept_context is not None:
            kept_answer_used = True
            finished_ok = True
            if usage_now.lookups_useful == 0:
                no_evidence_reason = "search_failed" if usage_now.lookups_tried > 0 else "ignored"
            else:
                no_evidence_reason = None
            if early_after_kept and early_ans is not None:
                _note_unexpected()
                used_early = True
                early_from = "this_try"
                new_val = (
                    float(early_ans.prediction)
                    if isinstance(question, BinaryQuestion)
                    else kept_context.value
                )
                return AgentRun(
                    answer=early_ans,
                    usage=usage_now,
                    hosts=tuple(ok_hosts),
                    notes=tuple(notes),
                    context=replace(kept_context, value=new_val),
                    first_context=first_context,
                    early=True,
                )
            return AgentRun(
                answer=kept_answer,
                usage=usage_now,
                hosts=tuple(ok_hosts),
                notes=tuple(notes),
                context=kept_context,
                first_context=first_context,
            )

        candidate_early: AgentRun | None = None
        candidate_source: str | None = None
        if early_ans is not None:
            candidate_early = _build_this_try_early_run()
            candidate_source = "this_try"
        elif held is not None:
            candidate_early = held
            candidate_source = "earlier_try"

        if candidate_early is not None:
            if another_try():
                hold(candidate_early)
                raise
            _note_unexpected()
            used_early = True
            early_from = candidate_source
            kept_answer_used = True
            finished_ok = True
            no_evidence_reason = None
            return candidate_early

        raise
    except BaseException as exc:
        err_text = clean(f"{type(exc).__name__}: {exc}")
        finished_error = err_text[:_MAX_LOG_ERROR_CHARS]
        raise
    finally:
        usage_final = toolbox.usage()
        if usage_final.lookups_useful == 0:
            evidence_by = "none"
        elif usage_final.lookups_useful == auto_search_useful:
            evidence_by = "auto"
        else:
            evidence_by = "model"
        final_reason = no_evidence_reason if (finished_ok and evidence_by == "none") else None
        raw_rem = time_left()
        time_left_s = round(raw_rem, 1) if math.isfinite(raw_rem) else None
        record(
            "agent_finished",
            {
                "ok": finished_ok,
                "error": finished_error,
                "steps": step,
                "bad_replies": bad_replies,
                "bad_answers": bad_answers,
                "cut_replies": cut_replies,
                "unchecked": unchecked,
                "evidence_by": evidence_by,
                "no_evidence_reason": final_reason,
                "kept_answer": kept_answer_used,
                "early_answer": used_early,
                "early_step": early_step,
                "early_from": early_from,
                "time_left_s": time_left_s,
                "unexpected_error": unexpected_error,
                "forced_by": forced_by,
                "searches": usage_final.searches,
                "pages": usage_final.pages,
                "outcomes": usage_final.outcomes,
                "evidence": usage_final.evidence,
                "calcs": len(calcs),
                "number_problem_first": number_problem_first,
                "number_problem_last": number_problem_last,
                "number_check": number_check_state,
            },
        )
