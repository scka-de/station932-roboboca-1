"""Tool definitions, per-run quota tracking, and async dispatch for the forecasting agent.

Called by `bot_runtime.agent_bot` (`build_toolbox`) and `agent.loop`
(`Toolbox.call`, `Toolbox.describe`, `Toolbox.usage`). Runs blocking HTTP
backends in worker threads via `asyncio.to_thread` under per-call timeouts,
caches pages per run, enforces search/page caps, truncates oversized results,
and isolates unexpected backend crashes to type names only.
"""

from __future__ import annotations

import asyncio
import math
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from agent.calc import LEVELS, count_range, series_range, steps_between, summarize_values
from agent.fred import FredClient, FredError
from agent.limits import TOOL_NAMES, AgentLimits
from agent.search import SearchError, SearchHit
from agent.web import Page, PageError, PageRefused

_MAX_DESCRIBE_CHARS = 4000
_EVIDENCE_TOOLS = frozenset({"fred_series", "open_page", "web_search"})
_MAX_FIND_PASSAGES = 6
_FIND_PASSAGE_CHARS = 600
_MAX_SERIES_TAIL = 1300
_MAX_TITLE_CHARS = 200
_OPEN_PAGE_HINT = (
    "These are only excerpts. If none of them states the deciding fact together with its date, "
    "your next step should be open_page, not another search: first the source that decides the "
    "question, then an official or major news page, never a page with forecasts of this question. "
    'Use "find" for the key word.'
)
_FRED_HINT_NO_TARGET_DATE = (
    "No range or chance was calculated, because target_date was left out. "
    "If the question asks about this series on or before a date, call fred_series again "
    "with target_date, and with threshold if it asks whether the series is above, below or "
    "reaches a value. Do not copy the values into another tool."
)
_FRED_HINT_NO_THRESHOLD = (
    "No chance was calculated, because threshold was left out. "
    "If the question asks whether the series is above, below or reaches a value, "
    "call fred_series again with target_date and threshold. "
    "If it asks for a number, the percentiles are enough."
)


@dataclass(frozen=True)
class ToolResult:
    """Outcome of one tool invocation: status, text for the model, safe log metadata, archive flag, and optional next-call hint."""

    status: str
    text: str
    log: dict[str, Any]
    keep_text: bool
    hint: str | None = None
    hint_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class Tool:
    """One callable tool exposed to the agent (`name`, prompt `usage`, and async `run` coroutine)."""

    name: str
    usage: str
    run: Callable[[Mapping[str, Any]], Awaitable[ToolResult]]


@dataclass(frozen=True)
class ToolUsage:
    """Snapshot of search/page counters, remaining quotas, outcome counts, and lookup stats."""

    searches: int
    pages: int
    searches_left: int
    pages_left: int
    outcomes: dict[str, dict[str, int]]
    evidence: bool
    lookups_tried: int = 0
    lookups_useful: int = 0


def _truncate_result(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    marker = f"\n[cut: {len(text)} characters in total]"
    keep = max(0, max_chars - len(marker))
    return text[:keep] + marker


def fit_snippets(
    head_chars: Sequence[int],
    snippet_chars: Sequence[int],
    budget: int,
    *,
    floor: int = 300,
) -> list[int]:
    """Return how many characters of each search excerpt to keep within `budget`.

    Drops trailing hits when their headers alone cannot fit, guarantees each
    remaining excerpt up to `floor` characters (or an equal share of remaining
    room), and distributes leftover space in hit order. Returns a list shorter
    than the input when trailing hits are dropped. Pure. Raises `ValueError` if
    `head_chars` and `snippet_chars` have different lengths.
    """
    if len(head_chars) != len(snippet_chars):
        raise ValueError("head_chars and snippet_chars must have the same length")
    n = len(head_chars)
    if n == 0:
        return []

    heads = list(head_chars)
    snippets = list(snippet_chars)
    while sum(heads[:n]) + (n - 1) > budget and n > 1:
        n -= 1

    room = max(0, budget - sum(heads[:n]) - (n - 1))
    base = min(floor, room // n)
    kept = [min(snippets[i], base) for i in range(n)]
    rem = room - sum(kept)
    for i in range(n):
        if rem <= 0:
            break
        add = min(snippets[i] - kept[i], rem)
        kept[i] += add
        rem -= add
    return kept


def is_old_value(last: date, today: date, frequency: str) -> bool:
    """Return True when a daily FRED series lacks at least three weekdays before `today`.

    Holidays count as weekdays so a newer figure may exist outside FRED.
    Returns False for non-daily frequencies or when `today` is on or before
    `last`. Pure.
    """
    if not frequency.strip().startswith("Daily") or today <= last:
        return False
    weekdays = 0
    day = last + timedelta(days=1)
    while day < today:
        if day.weekday() < 5:
            weekdays += 1
            if weekdays >= 3:
                return True
        day += timedelta(days=1)
    return False


def _fmt_num(val: float | int) -> str:
    """Format a number with at least 10 significant digits and no exponent for ordinary sizes."""
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    num = float(val)
    if num == 0.0:
        return "0"
    abs_num = abs(num)
    if 1e-4 <= abs_num < 1e15:
        mag = math.floor(math.log10(abs_num))
        decimals = max(0, 10 - 1 - mag)
        text = f"{num:.{decimals}f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text
    return f"{num:.10g}"


def _format_percentiles(pcts: Mapping[float, float | int]) -> str:
    parts = []
    for lv in LEVELS:
        val = pcts[lv]
        label = f"p{round(lv * 100)}"
        parts.append(f"{label}={_fmt_num(val)}")
    return ", ".join(parts)


def _extract_passages(text: str, needle: str) -> tuple[str, int]:
    """Find case-insensitive occurrences of `needle` and return up to 6 surrounding passages."""
    matches = [m.start() for m in re.finditer(re.escape(needle), text, flags=re.IGNORECASE)]
    total = len(matches)
    if total == 0:
        return f"No matches for {needle!r} (page length: {len(text)} chars).", 0

    passages: list[str] = []
    last_end = -1
    for pos in matches:
        if len(passages) >= _MAX_FIND_PASSAGES:
            break
        if pos < last_end:
            continue
        lo = max(0, pos - 200)
        hi = min(len(text), lo + _FIND_PASSAGE_CHARS)
        snippet = text[lo:hi]
        passages.append(f"[chars {lo}..{hi}]\n{snippet}")
        last_end = hi

    header = (
        f"Found {total} match(es) for {needle!r} (showing {len(passages)}; "
        f"total length: {len(text)} chars):"
    )
    return header + "\n\n" + "\n\n".join(passages), total


class Toolbox:
    """Dispatches named tools with timeouts, output truncation, and usage accounting.

    One `Toolbox` instance belongs to a single agent run so its search/page
    counters and outcome map stay isolated to that run.
    """

    def __init__(
        self,
        tools: Sequence[Tool],
        limits: AgentLimits,
        *,
        counters: dict[str, int] | None = None,
    ) -> None:
        self._tools: dict[str, Tool] = {t.name: t for t in tools}
        self._ordered_tools: tuple[Tool, ...] = tuple(tools)
        self._limits = limits
        self._counters = counters if counters is not None else {"searches": 0, "pages": 0}
        self._outcomes: dict[str, dict[str, int]] = {}
        self._lookups_tried = 0
        self._lookups_useful = 0

    def has(self, name: str) -> bool:
        """Return True when a tool with `name` is available in this run."""
        return name in self._tools

    def describe(self) -> str:
        """Return compact tool documentation for the system prompt (at most 4,000 characters)."""
        lines = ["TOOLS (use one per reply):"]
        for tool in self._ordered_tools:
            lines.append(f"- {tool.name}: {tool.usage}")
        text = "\n".join(lines)
        if len(text) > _MAX_DESCRIBE_CHARS:
            raise ValueError(
                f"Toolbox description ({len(text)} chars) exceeds {_MAX_DESCRIBE_CHARS} chars"
            )
        return text

    def usage(self) -> ToolUsage:
        """Return a snapshot of current search/page usage, remaining quotas, and outcomes."""
        searches = self._counters.get("searches", 0)
        pages = self._counters.get("pages", 0)
        return ToolUsage(
            searches=searches,
            pages=pages,
            searches_left=max(0, self._limits.max_searches - searches),
            pages_left=max(0, self._limits.max_pages - pages),
            outcomes={k: dict(v) for k, v in self._outcomes.items()},
            evidence=self._lookups_useful > 0,
            lookups_tried=self._lookups_tried,
            lookups_useful=self._lookups_useful,
        )

    def _record(self, name: str, status: str, log: Mapping[str, Any] | None = None) -> None:
        bucket = self._outcomes.setdefault(name, {})
        bucket[status] = bucket.get(status, 0) + 1
        if name in self._tools and name in _EVIDENCE_TOOLS:
            self._lookups_tried += 1
            if status == "ok":
                if name == "web_search":
                    hits = log.get("hits") if isinstance(log, Mapping) else None
                    if isinstance(hits, list) and len(hits) > 0:
                        self._lookups_useful += 1
                else:
                    self._lookups_useful += 1

    async def call(
        self,
        name: str,
        args: Mapping[str, Any],
        *,
        timeout_s: float,
    ) -> ToolResult:
        """Run tool `name` asynchronously under `timeout_s`, returning a truncated `ToolResult`.

        Never raises except `asyncio.CancelledError`. Converts unknown tools,
        timeouts, and unexpected crashes into `status='error'` results whose
        messages expose only safe information (type name only on crashes).
        """
        tool = self._tools.get(name)
        if tool is None:
            valid = ", ".join(self._tools.keys())
            res = ToolResult(
                status="error",
                text=f"unknown tool {name!r}; available tools: {valid}",
                log={"error": f"unknown tool {name!r}"},
                keep_text=False,
            )
            self._record(name, res.status, res.log)
            return res

        try:
            async with asyncio.timeout(max(0.001, timeout_s)):
                raw_res = await tool.run(args)
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            res = ToolResult(
                status="error",
                text="tool timed out",
                log={"error": "timeout"},
                keep_text=False,
            )
        except Exception as exc:  # noqa: BLE001 - isolate unexpected backend crashes from the loop
            err_type = type(exc).__name__
            res = ToolResult(
                status="error",
                text=f"tool failed ({err_type})",
                log={"error": err_type},
                keep_text=False,
            )
        else:
            res = ToolResult(
                status=raw_res.status,
                text=_truncate_result(raw_res.text, self._limits.max_result_chars),
                log=dict(raw_res.log),
                keep_text=raw_res.keep_text,
                hint=raw_res.hint,
                hint_names=raw_res.hint_names,
            )

        self._record(name, res.status, res.log)
        return res


def _build_fred_tools(
    fred: FredClient,
    *,
    limits: AgentLimits,
    counters: dict[str, int],
    has_web_search: bool,
    today: date | None,
) -> list[Tool]:
    old_value_hinted: set[str] = set()

    async def run_fred_search(args: Mapping[str, Any]) -> ToolResult:
        text = args.get("text")
        if not isinstance(text, str) or not text.strip():
            return ToolResult(
                status="error",
                text="fred_search requires a non-empty string 'text'",
                log={"error": "invalid args"},
                keep_text=False,
            )
        try:
            items = await asyncio.to_thread(fred.search, text)
        except (FredError, ValueError) as exc:
            return ToolResult(
                status="error",
                text=f"FRED search error: {exc}",
                log={"error": str(exc)},
                keep_text=False,
            )
        if not items:
            return ToolResult(status="ok", text="No FRED series matched.", log={}, keep_text=False)
        lines = [
            f"{it['id']} | {it['title']} | units={it['units']} | freq={it['frequency']} | "
            f"{it['seasonal_adjustment']} | last={it['last_date']}"
            for it in items
        ]
        return ToolResult(status="ok", text="\n".join(lines), log={}, keep_text=False)

    async def run_fred_series(args: Mapping[str, Any]) -> ToolResult:
        series_id = args.get("series_id")
        if not isinstance(series_id, str) or not series_id.strip():
            return ToolResult(
                status="error",
                text="fred_series requires a string 'series_id'",
                log={"error": "invalid args"},
                keep_text=False,
            )
        raw_target = args.get("target_date")
        target_dt: date | None = None
        if raw_target is not None:
            if not isinstance(raw_target, str) or not raw_target.strip():
                return ToolResult(
                    status="error",
                    text="target_date must be an ISO date string like '2027-02-01'",
                    log={"error": "invalid target_date"},
                    keep_text=False,
                )
            try:
                target_dt = date.fromisoformat(raw_target.strip())
            except ValueError:
                return ToolResult(
                    status="error",
                    text=f"invalid target_date {raw_target!r}; use YYYY-MM-DD",
                    log={"error": "invalid target_date"},
                    keep_text=False,
                )
        threshold = args.get("threshold")
        if threshold is not None and (
            isinstance(threshold, bool) or not isinstance(threshold, (int, float))
        ):
            return ToolResult(
                status="error",
                text="threshold must be a number",
                log={"error": "invalid threshold"},
                keep_text=False,
            )

        try:
            series = await asyncio.to_thread(fred.series, series_id.strip())
        except (FredError, ValueError) as exc:
            return ToolResult(
                status="error",
                text=f"FRED series error: {exc}",
                log={"error": str(exc)},
                keep_text=False,
            )

        tail_dates = series.dates[-12:]
        tail_vals = series.values[-12:]
        obs_str = ", ".join(
            f"{d.isoformat()}: {_fmt_num(v)}" for d, v in zip(tail_dates, tail_vals, strict=True)
        )
        lines = [
            f"Series {series.series_id}: {series.title}",
            f"Units: {series.units} | Frequency: {series.frequency} | {series.seasonal_adjustment} | Updated: {series.last_updated}",
            f"Last {len(tail_vals)} values (oldest to newest): {obs_str}",
        ]
        log: dict[str, Any] = {"last_date": series.dates[-1].isoformat(), "steps": None}
        hints: list[str] = []
        hint_names: list[str] = []

        if target_dt is None:
            hints.append(_FRED_HINT_NO_TARGET_DATE)
            hint_names.append("no_target_date")
        else:
            try:
                steps = steps_between(series.dates[-1], target_dt, series.frequency)
                keep_trend = not series.frequency.strip().startswith(("Daily", "Weekly"))
                scale = "level" if "percent" in series.units.lower() else "auto"
                sr = series_range(
                    series.values[-_MAX_SERIES_TAIL:],
                    steps,
                    threshold=threshold,
                    scale=scale,
                    keep_trend=keep_trend,
                )
            except ValueError as exc:
                lines.append(f"Range note: {exc}")
                log["error"] = str(exc)
            else:
                log["steps"] = steps
                trend_note = "kept" if keep_trend else "removed"
                lines.append(
                    f"{steps} steps: from {series.dates[-1].isoformat()} to the value for {target_dt.isoformat()} "
                    f"(scale={sr.scale}, trend={trend_note}, windows={sr.windows}, independent={sr.independent_windows})"
                )
                lines.append(f"Percentiles: {_format_percentiles(sr.percentiles)}")
                if threshold is not None:
                    lines.append(
                        f"Threshold {_fmt_num(threshold)}: prob_above={sr.prob_above:.4f}, "
                        f"prob_at_least={sr.prob_at_least:.4f}, prob_touch={sr.prob_touch:.4f}"
                    )
                else:
                    hints.append(_FRED_HINT_NO_THRESHOLD)
                    hint_names.append("no_threshold")
                if sr.independent_windows < 10:
                    lines.append("Few independent past windows: widen the range.")
                lines.append(
                    "The range is already computed: do not copy the values into another tool."
                )
                if (
                    today is not None
                    and is_old_value(series.dates[-1], today, series.frequency)
                    and has_web_search
                    and counters["searches"] < limits.max_searches
                    and series.series_id not in old_value_hinted
                ):
                    old_value_hinted.add(series.series_id)
                    hints.append(
                        f"The last value is from {series.dates[-1].isoformat()}, and today is {today.isoformat()}. "
                        "Unless you already have a newer figure of this same series, search the web once for it. "
                        "If you find one, name both dates and correct the calculation: for a chance, call "
                        "fred_series again with threshold = your threshold + (old value - newer value); "
                        "for a number, add (newer value - old value) to every percentile. "
                        "If nothing newer is published, keep this result."
                    )
                    hint_names.append("old_value")

        hint = "\n".join(hints) if hints else None
        return ToolResult(
            status="ok",
            text="\n".join(lines),
            log=log,
            keep_text=False,
            hint=hint,
            hint_names=tuple(hint_names),
        )

    return [
        Tool(
            name="fred_search",
            usage='Search FRED series. Args: {"text": "consumer price index"}. Returns up to 8 series.',
            run=run_fred_search,
        ),
        Tool(
            name="fred_series",
            usage=(
                "Read a FRED series. If the question asks about it on or before a date, give target_date "
                "(the period date FRED uses, e.g. first of the month/quarter, not publication day): only then "
                "is a range calculated. If the question asks whether it is above, below or reaches a value, "
                'also give that value as threshold: only then is the chance calculated. Args: {"series_id": '
                '"CPIAUCSL", "target_date": "2027-02-01", "threshold": 320.0}. Leave both out only for '
                "background. It knows only the past: adjust for fresher data or a consensus."
            ),
            run=run_fred_series,
        ),
    ]


def _build_open_page_tool(
    read_page: Callable[[str], Page],
    limits: AgentLimits,
    counters: dict[str, int],
) -> Tool:
    cache: dict[str, Page] = {}

    async def run_open_page(args: Mapping[str, Any]) -> ToolResult:
        url = args.get("url")
        if not isinstance(url, str) or not url.strip():
            return ToolResult(
                status="error",
                text="open_page requires a non-empty string 'url'",
                log={"error": "invalid args"},
                keep_text=False,
            )
        url = url.strip()
        find = args.get("find")
        if find is not None and (not isinstance(find, str) or not find.strip()):
            return ToolResult(
                status="error",
                text="'find' must be a non-empty string",
                log={"error": "invalid find"},
                keep_text=False,
            )
        start = args.get("start", 0)
        if isinstance(start, bool) or not isinstance(start, int):
            return ToolResult(
                status="error",
                text="'start' must be an integer",
                log={"error": "invalid start"},
                keep_text=False,
            )

        page = cache.get(url)
        if page is None:
            if counters["pages"] >= limits.max_pages:
                return ToolResult(
                    status="limit",
                    text=f"page limit reached ({limits.max_pages})",
                    log={"error": "page limit reached"},
                    keep_text=False,
                )
            counters["pages"] += 1
            try:
                page = await asyncio.to_thread(read_page, url)
            except PageRefused as exc:
                return ToolResult(
                    status="refused",
                    text=f"page refused ({exc.reason}): {exc}",
                    log={"reason": exc.reason, "error": str(exc)},
                    keep_text=False,
                )
            except PageError as exc:
                return ToolResult(
                    status="error",
                    text=f"page error: {exc}",
                    log={"error": str(exc), "attempts": exc.attempts},
                    keep_text=False,
                )
            cache[url] = page
            cache[page.url] = page

        find_matches: int | None = None
        if find is not None:
            body, find_matches = _extract_passages(page.text, find.strip())
        else:
            total = len(page.text)
            offset = max(0, total + start) if start < 0 else min(total, start)
            max_chars = limits.max_result_chars
            if offset >= total:
                body = f"[chars {offset}..{total} of {total} total]"
            else:
                full_header = f"[chars {offset}..{total} of {total} total]\n"
                if len(full_header) + (total - offset) <= max_chars:
                    body = full_header + page.text[offset:]
                else:
                    max_overhead = len(
                        f"[chars {offset}..{total} of {total} total]\n"
                        f"\n[more text: use start={total} to continue]"
                    )
                    end = min(total, offset + max(1, max_chars - max_overhead))
                    body = ""
                    while end > offset:
                        header = f"[chars {offset}..{end} of {total} total]\n"
                        if end >= total:
                            candidate = header + page.text[offset:end]
                        else:
                            footer = f"\n[more text: use start={end} to continue]"
                            candidate = header + page.text[offset:end] + footer
                        if len(candidate) <= max_chars:
                            body = candidate
                            break
                        end -= 1
                    if not body:
                        body = f"[chars {offset}..{offset} of {total} total]"

        counters["pages_ok"] = counters.get("pages_ok", 0) + 1
        page_log: dict[str, Any] = {
            "final_url": page.url,
            "attempts": page.attempts,
            "truncated": page.truncated,
            "page_chars": len(page.text),
        }
        if find_matches is not None:
            page_log["find_matches"] = find_matches

        return ToolResult(
            status="ok",
            text=body,
            log=page_log,
            keep_text=True,
        )

    return Tool(
        name="open_page",
        usage=(
            "Read a public web page or catalog API. Cached for the run so re-reading with 'find' or "
            '\'start\' costs no page. Args: {"url": "https://...", "find": "2027-01", "start": 0} '
            "(find and start optional; negative start reads from the end)."
        ),
        run=run_open_page,
    )


def _build_search_tool(
    search: Callable[..., list[SearchHit]],
    limits: AgentLimits,
    counters: dict[str, int],
    *,
    has_open_page: bool,
) -> Tool:
    open_page_hints_given = 0

    async def run_web_search(args: Mapping[str, Any]) -> ToolResult:
        nonlocal open_page_hints_given
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(
                status="error",
                text="web_search requires a non-empty string 'query'",
                log={"error": "invalid args"},
                keep_text=False,
            )
        recent_days = args.get("recent_days")
        if recent_days is not None and (
            isinstance(recent_days, bool) or not isinstance(recent_days, int) or recent_days < 1
        ):
            return ToolResult(
                status="error",
                text="'recent_days' must be a positive integer",
                log={"error": "invalid recent_days"},
                keep_text=False,
            )
        if counters["searches"] >= limits.max_searches:
            return ToolResult(
                status="limit",
                text=f"search limit reached ({limits.max_searches})",
                log={"error": "search limit reached"},
                keep_text=False,
            )
        counters["searches"] += 1
        try:
            hits = await asyncio.to_thread(search, query.strip(), recent_days=recent_days)
        except (SearchError, ValueError) as exc:
            return ToolResult(
                status="error",
                text=f"search error: {exc}",
                log={"error": str(exc)},
                keep_text=False,
            )

        if not hits:
            return ToolResult(
                status="ok",
                text="No search results.",
                log={"hits": [], "excerpt_chars": [], "kept_chars": [], "hits_dropped": 0},
                keep_text=True,
            )

        heads: list[str] = []
        for idx, hit in enumerate(hits, start=1):
            title = (
                hit.title
                if len(hit.title) <= _MAX_TITLE_CHARS
                else hit.title[: _MAX_TITLE_CHARS - 1] + "…"
            )
            pub = f" ({hit.published})" if hit.published else ""
            heads.append(f"{idx}. {title}{pub}\n   {hit.url}\n   ")

        kept = fit_snippets(
            [len(h) for h in heads],
            [len(hit.snippet) for hit in hits],
            limits.max_result_chars,
        )
        shown_hits = hits[: len(kept)]
        hits_dropped = len(hits) - len(shown_hits)

        lines: list[str] = []
        urls: list[str] = []
        excerpt_chars: list[int] = []
        kept_chars: list[int] = []
        for head, hit, keep_len in zip(heads[: len(kept)], shown_hits, kept, strict=True):
            urls.append(hit.url)
            excerpt_chars.append(len(hit.snippet))
            if len(hit.snippet) <= keep_len:
                excerpt = hit.snippet
            elif keep_len <= 0:
                excerpt = ""
            else:
                excerpt = hit.snippet[: keep_len - 1] + "…"
            kept_chars.append(len(excerpt))
            lines.append(f"{head}{excerpt}")

        hint: str | None = None
        hint_names: tuple[str, ...] = ()
        if (
            has_open_page
            and counters["pages"] < limits.max_pages
            and counters.get("pages_ok", 0) == 0
            and open_page_hints_given < 2
        ):
            open_page_hints_given += 1
            hint = _OPEN_PAGE_HINT
            hint_names = ("open_page",)

        return ToolResult(
            status="ok",
            text="\n".join(lines),
            log={
                "hits": urls,
                "excerpt_chars": excerpt_chars,
                "kept_chars": kept_chars,
                "hits_dropped": hits_dropped,
            },
            keep_text=True,
            hint=hint,
            hint_names=hint_names,
        )

    return Tool(
        name="web_search",
        usage=(
            'Search the web for news, polls, or sources. Args: {"query": "..."}. '
            'Optional "recent_days": a whole number, for the present state of something '
            "that changes (a war, a bill, a price); leave it out for history, rules and background."
        ),
        run=run_web_search,
    )


def _build_calc_tools() -> list[Tool]:
    async def run_range_from_values(args: Mapping[str, Any]) -> ToolResult:
        values = args.get("values")
        steps = args.get("steps")
        if not isinstance(values, list):
            return ToolResult(
                status="error",
                text="'values' must be a list of numbers in time order",
                log={"error": "invalid values"},
                keep_text=False,
            )
        threshold = args.get("threshold")
        scale = args.get("scale", "auto")
        keep_trend = args.get("keep_trend", True)
        if not isinstance(keep_trend, bool):
            return ToolResult(
                status="error",
                text="'keep_trend' must be a boolean",
                log={"error": "invalid keep_trend"},
                keep_text=False,
            )
        try:
            sr = series_range(
                values[-_MAX_SERIES_TAIL:],
                steps,  # type: ignore[arg-type]
                threshold=threshold,
                scale=scale,
                keep_trend=keep_trend,
            )
        except ValueError as exc:
            return ToolResult(
                status="error", text=str(exc), log={"error": str(exc)}, keep_text=False
            )

        lines = [
            f"Series range (scale={sr.scale}, windows={sr.windows}, independent={sr.independent_windows}):",
            f"Percentiles: {_format_percentiles(sr.percentiles)}",
        ]
        if threshold is not None:
            lines.append(
                f"Threshold {_fmt_num(threshold)}: prob_above={sr.prob_above:.4f}, "
                f"prob_at_least={sr.prob_at_least:.4f}, prob_touch={sr.prob_touch:.4f}"
            )
        if sr.independent_windows < 10:
            lines.append("Few independent past windows: widen the range.")
        return ToolResult(status="ok", text="\n".join(lines), log={}, keep_text=True)

    async def run_summarize_values(args: Mapping[str, Any]) -> ToolResult:
        values = args.get("values")
        if not isinstance(values, list):
            return ToolResult(
                status="error",
                text="'values' must be a list of at least 5 numbers",
                log={"error": "invalid values"},
                keep_text=False,
            )
        threshold = args.get("threshold")
        try:
            vs = summarize_values(values, threshold=threshold)
        except ValueError as exc:
            return ToolResult(
                status="error", text=str(exc), log={"error": str(exc)}, keep_text=False
            )

        lines = [
            f"Summary of {len(values)} values: {_format_percentiles(vs.percentiles)}",
            "Note: raw ensembles are usually too narrow; widen the tails.",
        ]
        if threshold is not None:
            lines.append(
                f"Threshold {_fmt_num(threshold)}: share_above={vs.share_above:.4f}, "
                f"share_at_least={vs.share_at_least:.4f}"
            )
        return ToolResult(status="ok", text="\n".join(lines), log={}, keep_text=True)

    async def run_count_range(args: Mapping[str, Any]) -> ToolResult:
        history = args.get("history")
        if not isinstance(history, list):
            return ToolResult(
                status="error",
                text="'history' must be a list of at least 4 whole period counts",
                log={"error": "invalid history"},
                keep_text=False,
            )
        so_far = args.get("so_far")
        remaining = args.get("remaining_periods")
        threshold = args.get("threshold")
        try:
            cr = count_range(
                history,
                so_far,  # type: ignore[arg-type]
                remaining,  # type: ignore[arg-type]
                threshold=threshold,
            )
        except ValueError as exc:
            return ToolResult(
                status="error", text=str(exc), log={"error": str(exc)}, keep_text=False
            )

        lines = [
            f"Count range (mean={cr.mean:.2f}, dispersion={cr.dispersion:.2f}):",
            f"Percentiles: {_format_percentiles(cr.percentiles)}",
            "Note: give only past periods since any change of pace.",
        ]
        if threshold is not None:
            lines.append(f"Threshold {_fmt_num(threshold)}: prob_at_least={cr.prob_at_least:.4f}")
        return ToolResult(status="ok", text="\n".join(lines), log={}, keep_text=True)

    return [
        Tool(
            name="range_from_values",
            usage=(
                'Empirical range from a chronological list of values. Args: {"values": [...], '
                '"steps": 5, "threshold": 100.0, "scale": "auto", "keep_trend": true}.'
            ),
            run=run_range_from_values,
        ),
        Tool(
            name="summarize_values",
            usage='Percentiles and threshold shares for unordered values (e.g. ensemble or polls). Args: {"values": [...], "threshold": 32.0}.',
            run=run_summarize_values,
        ),
        Tool(
            name="count_range",
            usage='Forecast a total count from past equal periods. Args: {"history": [2,4,3,5], "so_far": 1, "remaining_periods": 3, "threshold": 15}.',
            run=run_count_range,
        ),
    ]


def build_toolbox(
    names: Sequence[str],
    limits: AgentLimits,
    *,
    read_page: Callable[[str], Page],
    search: Callable[..., list[SearchHit]] | None,
    fred: FredClient | None,
    today: date | None = None,
) -> Toolbox:
    """Create a fresh per-run `Toolbox` containing the tools listed in `names`.

    When `today` is given, `fred_series` may attach an old-value hint for daily
    series lacking at least three weekdays before `today`; without `today` no
    old-value hint is ever given. Raises `ValueError` if an unknown tool group
    name is passed or a requested tool (`web_search` or `fred`) has no backend
    client.
    """
    counters = {"searches": 0, "pages": 0, "pages_ok": 0}
    name_set = set(names)
    tools: list[Tool] = []

    for name in names:
        if name not in TOOL_NAMES:
            raise ValueError(f"unknown tool group {name!r}")
        if name == "fred":
            if fred is None:
                raise ValueError("tool 'fred' requires a FredClient")
            tools.extend(
                _build_fred_tools(
                    fred,
                    limits=limits,
                    counters=counters,
                    has_web_search="web_search" in name_set,
                    today=today,
                )
            )
        elif name == "open_page":
            tools.append(_build_open_page_tool(read_page, limits, counters))
        elif name == "web_search":
            if search is None:
                raise ValueError("tool 'web_search' requires a search backend")
            tools.append(
                _build_search_tool(
                    search,
                    limits,
                    counters,
                    has_open_page="open_page" in name_set,
                )
            )
        elif name == "calc":
            tools.extend(_build_calc_tools())

    return Toolbox(tools, limits, counters=counters)
