"""Format per-question `CHECKS` blocks and end-of-run summary lines for the terminal.

Called by `run_bot._print_summary()` and exported from `forecast_log`. Pure
rendering over saved `ForecastRecord` entries and `agent_finished` event data:
imports nothing from `bot_runtime` or `agent`, cleans untrusted strings before
redaction, and never claims a call without a cost report was free.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from forecast_log.display import RunTotals, clean_for_terminal, run_totals
from forecast_log.records import ForecastRecord, degraded_reasons

_LABEL_WIDTH = 15
_MAX_ERROR_CHARS = 300
_LOOKUP_FAILURE_TOOLS = ("web_search", "open_page", "fred_search", "fred_series")
_NONE_REASONS: dict[str, str] = {
    "forced": "NONE: the agent had to stop early",
    "no_tool": "NONE: this profile has no source to read",
    "no_time": "NONE: no time left",
    "ignored": "NONE: the model did not check",
    "search_failed": "NONE: the search failed or found nothing",
}


@dataclass(frozen=True)
class RunCounts:
    """Aggregate counts, warnings, and money alarms for one completed run."""

    attempted: int
    failed: int
    skipped: int
    deferred: int
    missing_ids: tuple[int, ...]
    log_failures: int
    money_alarms: tuple[str, ...]
    unreadable_lines: int


def _clean_inline(text: str) -> str:
    return clean_for_terminal(text).replace("\n", " ").replace("\t", " ")


def _plural(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def _row(label: str, text: str) -> str:
    return f"  {label:<{_LABEL_WIDTH}}{text}"


def evidence_status(event_data: Mapping[str, Any]) -> tuple[str, str | None]:
    """Read `(evidence_by, no_evidence_reason)` from an `agent_finished` payload with legacy fallback.

    Shared by `describe_checks` and `run_bot._format_agent_finished_line` so
    the report and the technical lines always classify evidence the same way.
    """
    raw_by = event_data.get("evidence_by")
    if raw_by in ("model", "auto", "none"):
        reason = event_data.get("no_evidence_reason")
        clean_reason = reason if isinstance(reason, str) and reason.strip() else None
        return raw_by, (clean_reason if raw_by == "none" else None)
    if event_data.get("evidence"):
        return "model", None
    return "none", None


def _format_sources_text(event_data: Mapping[str, Any]) -> str:
    if event_data.get("early_from") == "earlier_try":
        return "only in the first try"
    ev_by, reason = evidence_status(event_data)
    if ev_by == "model":
        outcomes = event_data.get("outcomes")
        parts: list[str] = []
        if isinstance(outcomes, Mapping):
            for tool_name, singular, plural in (
                ("web_search", "search made", "searches made"),
                ("open_page", "page opened", "pages opened"),
                ("fred_series", "data series read", "data series read"),
            ):
                bucket = outcomes.get(tool_name)
                if isinstance(bucket, Mapping):
                    ok_count = bucket.get("ok", 0)
                    if isinstance(ok_count, int) and ok_count > 0:
                        parts.append(_plural(ok_count, singular, plural))
        return ", ".join(parts) if parts else "yes"

    if ev_by == "auto":
        return "only a search made by the code; the model checked nothing"

    if reason in _NONE_REASONS:
        return _NONE_REASONS[reason]
    if event_data.get("ok") is False:
        return "NONE"
    return "NONE: answered from memory"


def _format_duration(started_at: str, finished_at: str) -> str | None:
    try:
        start_dt = datetime.fromisoformat(started_at)
        end_dt = datetime.fromisoformat(finished_at)
        delta = (end_dt - start_dt).total_seconds()
    except (ValueError, TypeError):
        return None
    if delta < 0:
        return None
    secs = round(delta)
    if secs < 60:
        return f"{secs} s"
    mins, rem = divmod(secs, 60)
    return f"{mins} min {rem} s"


def _format_estimate(usd: float) -> str:
    if usd < 0.005:
        return "less than $0.01"
    return f"about ${usd:.2f}"


def _format_cost(totals: RunTotals) -> str:
    """Render `RunTotals` cost text, with the upper bound of paid calls that reported no cost."""
    text = _format_known_cost(totals)
    if totals.reserved_usd is not None:
        text += f"; at most ${totals.reserved_usd:.6f} more for calls without a cost report"
    return text


def _format_known_cost(totals: RunTotals) -> str:
    """Render reported and estimated costs without ever claiming an unreported call was free."""
    rep = totals.reported_usd
    af = totals.assumed_free_calls
    lp = totals.list_price_usd

    if rep is not None and lp is None and af == 0:
        if rep == 0.0:
            return "$0.00"
        return f"${rep:.6f}, reported by the provider"

    if rep is not None and lp is None and af > 0:
        rep_str = "$0.00 reported" if rep == 0.0 else f"${rep:.6f} reported"
        calls_str = _plural(af, "call", "calls")
        return f"{rep_str}; {calls_str} without a cost report, free only while billing is off"

    if rep is None and lp is not None:
        return (
            f"no charge reported; {_format_estimate(lp)} at public prices, "
            "free only while billing is off"
        )

    if rep is not None and lp is not None:
        rep_str = "$0.00 reported" if rep == 0.0 else f"${rep:.6f} reported"
        est_str = "less than $0.01" if lp < 0.005 else f"about ${lp:.2f}"
        return f"{rep_str}; {est_str} more at public prices, free only while billing is off"

    if af > 0:
        calls_str = _plural(af, "call", "calls")
        return (
            f"no charge reported; {calls_str} without a cost report, free only while billing is off"
        )

    return "not reported"


def _format_calls(record: ForecastRecord) -> str | None:
    if record.llm_calls is None:
        return None
    real_calls = [c for c in record.llm_calls if c.attempt >= 1]
    total = len(real_calls)
    failed = Counter(c.outcome for c in real_calls if c.outcome != "ok")
    if not failed:
        return str(total)
    failed_total = sum(failed.values())
    ordered = sorted(failed.items(), key=lambda kv: (-kv[1], kv[0]))
    details = ", ".join(f"{_clean_inline(name)} {cnt}" for name, cnt in ordered)
    return f"{total} ({failed_total} failed: {details})"


def _format_models(record: ForecastRecord) -> str:
    models = sorted({m.model for m in record.members if m.status == "ok" and m.model})
    if not models and record.llm_calls:
        models = sorted({c.model for c in record.llm_calls if c.outcome == "ok" and c.model})
    if not models:
        return "none answered"
    return ", ".join(_clean_inline(m) for m in models)


def _collect_problems(
    record: ForecastRecord, agent_events: Sequence[Mapping[str, Any]]
) -> list[str]:
    problems: list[str] = []
    reasons = degraded_reasons(record)
    if "fallback_model" in reasons:
        problems.append("a reserve model answered")
    if "research_error" in reasons:
        problems.append("the research failed")
    if "missing_members" in reasons:
        missing = max(0, record.members_configured - record.members_used)
        problems.append(f"{missing} of {record.members_configured} forecasts are missing")
    if "budget_exhausted" in reasons:
        problems.append("a money cap stopped a call")

    for ev in agent_events:
        forced_by = ev.get("forced_by")
        if forced_by:
            problems.append(f"the agent had to stop early ({_clean_inline(str(forced_by))})")

        outcomes = ev.get("outcomes")
        failed_lookups = 0
        if isinstance(outcomes, Mapping):
            for tool_name in _LOOKUP_FAILURE_TOOLS:
                bucket = outcomes.get(tool_name)
                if isinstance(bucket, Mapping):
                    for status, count in bucket.items():
                        if status != "ok" and isinstance(count, int):
                            failed_lookups += count
        if failed_lookups > 0:
            problems.append(f"{_plural(failed_lookups, 'lookup', 'lookups')} failed")

        bad_replies = ev.get("bad_replies")
        bad_answers = ev.get("bad_answers")
        bad_total = (bad_replies if isinstance(bad_replies, int) else 0) + (
            bad_answers if isinstance(bad_answers, int) else 0
        )
        if bad_total > 0:
            problems.append(f"{_plural(bad_total, 'reply', 'replies')} could not be used")

        cut_replies = ev.get("cut_replies")
        if isinstance(cut_replies, int) and not isinstance(cut_replies, bool) and cut_replies > 0:
            problems.append(
                f"the model wrote past its first action in {_plural(cut_replies, 'reply', 'replies')}; "
                "the rest was removed"
            )

        unchecked = ev.get("unchecked")
        if isinstance(unchecked, int) and not isinstance(unchecked, bool) and unchecked > 0:
            problems.append("the model first answered without checking anything")

        if ev.get("early_answer"):
            err = _clean_inline(str(ev.get("error") or ""))[:_MAX_ERROR_CHARS]
            early_from = ev.get("early_from")
            early_step = ev.get("early_step")
            steps = ev.get("steps")
            bracket = ""
            if early_from == "earlier_try":
                bracket = " (from the first try)"
            elif (
                isinstance(early_step, int)
                and not isinstance(early_step, bool)
                and early_step > 0
                and isinstance(steps, int)
                and not isinstance(steps, bool)
                and steps > 0
            ):
                bracket = f" (from reply {early_step} of {steps})"
            base = f"the run broke off; an early forecast was used{bracket}"
            if err:
                problems.append(f"{base}: {err}")
            else:
                problems.append(base)
        elif ev.get("kept_answer"):
            err = _clean_inline(str(ev.get("error") or ""))[:_MAX_ERROR_CHARS]
            if err:
                problems.append(f"the run failed later; the last valid answer was used: {err}")
            else:
                problems.append("the run failed later; the last valid answer was used")

    return problems


def _fmt_pct_short(prob: float) -> str:
    return f"{prob * 100.0:.1f}".rstrip("0").rstrip(".")


def _fmt_points(distance: float) -> str:
    pts = float(distance) * 100.0
    if round(pts) == 20:
        return f"{pts:.1f}"
    return str(round(pts))


def _format_distance_price(ev: Mapping[str, Any]) -> str:
    dist = ev.get("distance")
    price = ev.get("price")
    if (
        isinstance(dist, (int, float))
        and not isinstance(dist, bool)
        and math.isfinite(dist)
        and isinstance(price, (int, float))
        and not isinstance(price, bool)
        and math.isfinite(price)
    ):
        return f"{_fmt_points(float(dist))} points from a price of {_fmt_pct_short(float(price))}%"
    return "far from a price"


def _format_release_text(ev: Mapping[str, Any]) -> str | None:
    """Format one `release_decision` payload into the plain-English `Decision` row, or None."""
    action = ev.get("action")
    reason = ev.get("reason")
    publish = ev.get("publish")

    if publish is False and action in ("postpone", "withhold"):
        return f"would not be sent: {_format_distance_price(ev)}"
    if action == "postpone":
        return f"not sent: {_format_distance_price(ev)}; one more try follows"
    if action == "withhold":
        if ev.get("try") == 2:
            return f"not sent: still {_format_distance_price(ev)}; final"
        return f"not sent: {_format_distance_price(ev)}, no time for another try; final"
    if reason == "limit_reached":
        return f"{_format_distance_price(ev)}, but too many were withheld today"
    if reason == "price_dropped":
        return "the agent dropped the price it was far from"
    if reason == "price_lost":
        return "no price in the second try"
    if reason in ("not_judged", "error"):
        return "could not be judged"
    return None


def _format_confidence_text(ev: Mapping[str, Any]) -> str:
    """Format one `forecast_confidence` payload into the plain-English `Confidence` row."""
    reason = ev.get("reason")
    level = _clean_inline(str(ev.get("level") or "unknown"))

    if (
        reason == "price"
        and isinstance(ev.get("distance"), (int, float))
        and not isinstance(ev.get("distance"), bool)
        and isinstance(ev.get("price"), (int, float))
        and not isinstance(ev.get("price"), bool)
    ):
        pts = round(float(ev["distance"]) * 100.0)
        base = f"{level}: {pts} points from a price of {_fmt_pct_short(float(ev['price']))}%"
    elif reason == "no_price":
        raw_cls = ev.get("class")
        cls_label = (
            _clean_inline(raw_cls) if isinstance(raw_cls, str) and raw_cls.strip() else "no class"
        )
        base = f"unknown: no price for this question ({cls_label})"
    elif reason == "not_asked":
        base = "unknown: this profile does not ask for a price"
    elif reason == "early_answer":
        base = "unknown: the run broke off before the final answer"
    elif reason == "question_type":
        base = "unknown: not measured for this question type"
    else:
        base = "unknown: could not be computed"

    second = ev.get("second")
    if isinstance(second, Mapping):
        sec_val = second.get("value")
        ag_val = ev.get("agent_value")
        if (
            isinstance(sec_val, (int, float))
            and not isinstance(sec_val, bool)
            and isinstance(ag_val, (int, float))
            and not isinstance(ag_val, bool)
        ):
            base += (
                f"; second model {_fmt_pct_short(float(sec_val))}%, "
                f"agent {_fmt_pct_short(float(ag_val))}%"
            )
        else:
            base += "; second model did not answer"

    return base


def describe_checks(
    record: ForecastRecord,
    agent_events: Sequence[Mapping[str, Any]],
    confidence_events: Sequence[Mapping[str, Any]] = (),
    release_events: Sequence[Mapping[str, Any]] = (),
) -> list[str]:
    """Return lines saying how far to trust one forecast: sources, confidence, decision, model, calls, time, cost, problems."""
    lines: list[str] = ["CHECKS"]

    if agent_events:
        for ev in agent_events:
            lines.append(_row("Sources read", _format_sources_text(ev)))
    else:
        research_text = (
            ", ".join(_clean_inline(r.status) for r in record.research)
            if record.research
            else "none"
        )
        lines.append(_row("Research", research_text))

    for cev in confidence_events:
        lines.append(_row("Confidence", _format_confidence_text(cev)))

    for rev in release_events:
        decision_text = _format_release_text(rev)
        if decision_text is not None:
            lines.append(_row("Decision", decision_text))

    lines.append(_row("Model", _format_models(record)))

    calls_text = _format_calls(record)
    if calls_text is not None:
        lines.append(_row("Calls", calls_text))

    duration = _format_duration(record.started_at, record.finished_at)
    if duration is not None:
        lines.append(_row("Time", duration))

    lines.append(_row("Cost", _format_cost(run_totals([record]))))

    for problem in _collect_problems(record, agent_events):
        lines.append(_row("Problem", problem))

    return lines


def describe_run(
    run_id: str | None,
    counts: RunCounts,
    records: Sequence[ForecastRecord],
    log_dir: str,
    *,
    verbose_hint: bool = False,
) -> list[str]:
    """Return the last lines of a run: result, total cost, warnings, alarms, and log folder."""
    lines: list[str] = []

    prefix = f"Run {_clean_inline(run_id)}" if run_id else "Run without an ID"
    summary_parts = [
        _plural(counts.attempted, "question", "questions"),
        f"{counts.failed} failed",
    ]
    if counts.deferred > 0:
        summary_parts.append(f"{counts.deferred} left for later (--limit)")
    if counts.skipped > 0:
        summary_parts.append(f"{counts.skipped} already forecast")
    lines.append(f"{prefix}: {', '.join(summary_parts)}")

    if len(records) > 1:
        lines.append(f"Total cost: {_format_cost(run_totals(records))}")

    if counts.missing_ids:
        n_miss = len(counts.missing_ids)
        ids_text = ", ".join(str(qid) for qid in counts.missing_ids)
        q_word = "question" if n_miss == 1 else "questions"
        lines.append(f"WARNING: {n_miss} {q_word} left no record: {ids_text}.")

    if counts.log_failures > 0:
        writes = _plural(counts.log_failures, "log write", "log writes")
        lines.append(f"WARNING: {writes} failed. What is saved may be incomplete.")

    if counts.unreadable_lines > 0:
        bad_lines = _plural(counts.unreadable_lines, "line", "lines")
        lines.append(f"WARNING: {bad_lines} of the log could not be read.")

    for alarm in counts.money_alarms:
        lines.append(f"MONEY ALARM: {_clean_inline(alarm)}. Unexpected cost. Stop and check.")

    saved = f"Saved in {_clean_inline(log_dir)}."
    if verbose_hint:
        saved += " Add --verbose for the technical lines."
    lines.append(saved)

    return lines
