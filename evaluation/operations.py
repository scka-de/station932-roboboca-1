"""Pure operational reports for forecasting profiles and side-by-side pair views.

Called by `evaluation.__main__` (`python -m evaluation profiles`) and unit
tests. Computes coverage, timing, fallback shares, model telemetry, failure
breakdowns, and cost directly from logged `ForecastRecord` and `LogEvent` rows
without showing forecast quality scores or performing any I/O.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from bot_runtime.profiles import differences
from evaluation.records import parse_utc_datetime
from forecast_log.records import ForecastRecord, LlmCall, LogEvent, degraded_reasons

_REFUSED_PREFIXES = ("UnknownForecastState", "PublishNotAllowed", "ClosesTooSoon")
_MIN_FORECASTS_FOR_3H = 10
_THREE_HOURS_S = 10_800.0
_MIN_DAYS_FOR_EVIDENCE = 5

_FIXED_NOTES = (
    "Operations only, not forecast quality: use `score`, and `compare` once available.",
    "Profiles that ran at different times met different outages.",
    "Choose the pair to compare before looking: the best of several profiles looks better than it is.",
)

GroupKey = tuple[str, str, str | None]


@dataclass(frozen=True)
class _Attempt:
    """One question attempt in a run, paired with its `ForecastRecord` if one was written.

    Represents a single entry from `run_started.data['question_ids']` (or an
    orphan `ForecastRecord` when no `run_started` event exists). Missing
    records have `record=None` and count toward `no_record`.
    """

    group: GroupKey
    run_id: str
    question_id: int | None
    at: datetime | None
    record: ForecastRecord | None
    run_started: LogEvent | None


@dataclass(frozen=True)
class _SummaryStats:
    """Aggregated operational counts, durations, fallback shares, and costs for a set of attempts."""

    distinct_questions: int
    runs: int
    utc_days: int
    attempts: int
    made: int
    no_record: int
    refused: int
    submit_failed: int
    full_ensemble: int
    forecast_fallback_ok: int
    forecast_ok: int
    parser_fallback_ok: int
    parser_ok: int
    made_seconds: list[float]
    failed_seconds: list[float]
    charged_usd: float
    bounded_usd: float
    has_any_cost: bool
    has_assumed_free: bool


def questions_in_three_hours(seconds: Sequence[float]) -> int | None:
    """Estimate how many sequential forecasts fit in 3 hours from made-forecast durations.

    Returns `floor(10800 / mean(seconds))` when at least 10 made forecasts are
    available and the mean is positive; otherwise returns `None`.
    """
    if len(seconds) < _MIN_FORECASTS_FOR_3H:
        return None
    mean_s = sum(seconds) / len(seconds)
    if mean_s <= 0.0 or not math.isfinite(mean_s):
        return None
    return math.floor(_THREE_HOURS_S / mean_s)


def _normalize_since(since: datetime | None) -> datetime | None:
    if since is None:
        return None
    if since.tzinfo is None:
        return since.replace(tzinfo=UTC)
    return since.astimezone(UTC)


def _is_refused(rec: ForecastRecord | None) -> bool:
    """Return True when a question was stopped by our pre-flight safety checks before any LLM call.

    Refused questions (`UnknownForecastState`, `PublishNotAllowed`,
    `ClosesTooSoon`) are reported in their own column and excluded from the
    attempt denominator and degraded counts.
    """
    if rec is None or rec.status != "failed":
        return False
    if rec.llm_calls:
        return False
    err = (rec.error or "").strip()
    return err.startswith(_REFUSED_PREFIXES)


def _is_made(rec: ForecastRecord | None) -> bool:
    """Return True when the bot produced a valid forecast payload, even if submission failed."""
    if rec is None:
        return False
    if rec.payload is None or rec.payload_problems:
        return False
    return rec.status == "ok" or rec.submit_status == "failed"


def _duration_seconds(rec: ForecastRecord | None) -> float | None:
    if rec is None:
        return None
    start = parse_utc_datetime(rec.started_at)
    end = parse_utc_datetime(rec.finished_at)
    if start is None or end is None:
        return None
    diff = (end - start).total_seconds()
    return diff if diff >= 0.0 else None


def _is_skip_call(call: LlmCall) -> bool:
    """Return True for non-network skip entries (`attempt == 0` or `skipped_*` outcome)."""
    return call.attempt == 0 or call.outcome.startswith("skipped_")


def _format_pct(num: int, den: int) -> str:
    if den <= 0:
        return "n/a"
    return f"{num}/{den} ({100.0 * num / den:.1f}%)"


def _format_minutes(seconds: Sequence[float], *, agg: str) -> str:
    if not seconds:
        return "n/a"
    val = statistics.median(seconds) if agg == "median" else max(seconds)
    return f"{val / 60.0:.1f} min"


def _format_cost(charged: float, bounded: float, has_any_cost: bool) -> str:
    if not has_any_cost:
        return "n/a"
    if bounded > 0.0:
        return f"charged {charged:.6f} (at most +{bounded:.6f})"
    return f"charged {charged:.6f}"


def _build_attempts(
    forecasts: Sequence[ForecastRecord],
    events: Sequence[LogEvent],
    *,
    since: datetime | None,
) -> tuple[list[_Attempt], dict[str, LogEvent], set[str], int]:
    """Build per-question attempts from `run_started` events and orphan `ForecastRecord`s."""
    since_utc = _normalize_since(since)
    run_started_by_id: dict[str, LogEvent] = {}
    run_finished_ids: set[str] = set()
    fetch_failed_count = 0

    for ev in events:
        if ev.event == "run_started":
            run_started_by_id[ev.run_id] = ev
        elif ev.event == "run_finished":
            run_finished_ids.add(ev.run_id)
        elif ev.event == "fetch_failed":
            ev_dt = parse_utc_datetime(ev.at)
            if since_utc is None or ev_dt is None or ev_dt >= since_utc:
                fetch_failed_count += 1

    # Queue records by (run_id, question_id) so each attempt consumes at most one record.
    records_by_key: dict[tuple[str, int], list[ForecastRecord]] = defaultdict(list)
    for rec in forecasts:
        records_by_key[(rec.run_id, rec.question_id)].append(rec)

    attempts: list[_Attempt] = []
    consumed_ids: set[int] = set()

    for run_id, started in run_started_by_id.items():
        run_dt = parse_utc_datetime(started.at)
        if since_utc is not None and run_dt is not None and run_dt < since_utc:
            # Also mark records of this older run as consumed so they do not become orphans.
            for rec in forecasts:
                if rec.run_id == run_id:
                    consumed_ids.add(id(rec))
            continue

        data = started.data if isinstance(started.data, dict) else {}
        variant = str(data.get("variant") or "")
        cfg_hash = str(data.get("config_hash") or "unknown")
        raw_src = data.get("source_hash")
        src_hash = str(raw_src) if isinstance(raw_src, str) and raw_src else None
        group: GroupKey = (variant, cfg_hash, src_hash)

        raw_qids = data.get("question_ids")
        qids = raw_qids if isinstance(raw_qids, list) else []
        for qid in qids:
            rec: ForecastRecord | None = None
            if isinstance(qid, int) and not isinstance(qid, bool):
                bucket = records_by_key.get((run_id, qid))
                if bucket:
                    rec = bucket.pop(0)
                    consumed_ids.add(id(rec))
            attempt_dt = (parse_utc_datetime(rec.started_at) if rec is not None else None) or run_dt
            attempts.append(
                _Attempt(
                    group=group,
                    run_id=run_id,
                    question_id=qid if isinstance(qid, int) and not isinstance(qid, bool) else None,
                    at=attempt_dt,
                    record=rec,
                    run_started=started,
                )
            )

    # Orphan records (no run_started event, or not listed in run_started.question_ids).
    for rec in forecasts:
        if id(rec) in consumed_ids:
            continue
        rec_dt = parse_utc_datetime(rec.started_at) or parse_utc_datetime(rec.finished_at)
        if since_utc is not None and rec_dt is not None and rec_dt < since_utc:
            continue
        group = (rec.variant, rec.config_hash, rec.source_hash)
        attempts.append(
            _Attempt(
                group=group,
                run_id=rec.run_id,
                question_id=rec.question_id,
                at=rec_dt,
                record=rec,
                run_started=run_started_by_id.get(rec.run_id),
            )
        )

    return attempts, run_started_by_id, run_finished_ids, fetch_failed_count


def _group_attempts(attempts: Sequence[_Attempt]) -> list[tuple[GroupKey, list[_Attempt]]]:
    """Group attempts by `(variant, config_hash, source_hash)` and sort newest group first."""
    by_group: dict[GroupKey, list[_Attempt]] = defaultdict(list)
    for att in attempts:
        by_group[att.group].append(att)

    min_dt = datetime.min.replace(tzinfo=UTC)

    def _newest_ts(items: list[_Attempt]) -> datetime:
        dts = [a.at for a in items if a.at is not None]
        return max(dts) if dts else min_dt

    return sorted(
        by_group.items(),
        key=lambda kv: (_newest_ts(kv[1]), kv[0][0], kv[0][1], kv[0][2] or ""),
        reverse=True,
    )


def _compute_summary(attempts: Sequence[_Attempt]) -> _SummaryStats:
    """Compute counts, fallback shares, durations, and cost totals for `attempts`.

    Excludes refused attempts from the denominator (`attempts`), counts failed
    submissions as made when a valid payload exists, and splits costs into
    `reported` versus upper-bounded (`ceiling` and `reserved`).
    """
    distinct_qids: set[int] = set()
    run_ids: set[str] = set()
    utc_days: set[str] = set()
    made = 0
    no_record = 0
    refused = 0
    submit_failed = 0
    full_ensemble = 0
    forecast_fallback_ok = 0
    forecast_ok = 0
    parser_fallback_ok = 0
    parser_ok = 0
    made_seconds: list[float] = []
    failed_seconds: list[float] = []
    charged_usd = 0.0
    bounded_usd = 0.0
    has_any_cost = False
    has_assumed_free = False

    for att in attempts:
        if att.question_id is not None:
            distinct_qids.add(att.question_id)
        if att.run_id:
            run_ids.add(att.run_id)
        if att.at is not None:
            utc_days.add(att.at.astimezone(UTC).date().isoformat())

        rec = att.record
        if rec is None:
            no_record += 1
            continue

        if _is_refused(rec):
            refused += 1
            continue

        if rec.submit_status == "failed":
            submit_failed += 1

        dur = _duration_seconds(rec)
        if _is_made(rec):
            made += 1
            if rec.members_configured > 0 and rec.members_used == rec.members_configured:
                full_ensemble += 1
            if dur is not None:
                made_seconds.append(dur)
        elif dur is not None:
            failed_seconds.append(dur)

        for call in rec.llm_calls or ():
            if call.cost_source == "assumed_free":
                has_assumed_free = True
            if call.cost_usd is not None:
                has_any_cost = True
                if call.cost_source == "reported":
                    charged_usd += call.cost_usd
                elif call.cost_source in ("ceiling", "reserved"):
                    bounded_usd += call.cost_usd
            if call.outcome == "ok":
                if call.role == "default":
                    forecast_ok += 1
                    if call.link > 0:
                        forecast_fallback_ok += 1
                elif call.role == "parser":
                    parser_ok += 1
                    if call.link > 0:
                        parser_fallback_ok += 1

    non_refused = len(attempts) - refused
    return _SummaryStats(
        distinct_questions=len(distinct_qids),
        runs=len(run_ids),
        utc_days=len(utc_days),
        attempts=non_refused,
        made=made,
        no_record=no_record,
        refused=refused,
        submit_failed=submit_failed,
        full_ensemble=full_ensemble,
        forecast_fallback_ok=forecast_fallback_ok,
        forecast_ok=forecast_ok,
        parser_fallback_ok=parser_fallback_ok,
        parser_ok=parser_ok,
        made_seconds=made_seconds,
        failed_seconds=failed_seconds,
        charged_usd=charged_usd,
        bounded_usd=bounded_usd,
        has_any_cost=has_any_cost,
        has_assumed_free=has_assumed_free,
    )


def _summary_lines(stats: _SummaryStats, *, label: str | None = None) -> list[str]:
    """Render `_SummaryStats` as a Markdown table plus an assumed-free note when applicable."""
    q3h = questions_in_three_hours(stats.made_seconds)
    q3h_str = str(q3h) if q3h is not None else "n/a"
    cost_str = _format_cost(stats.charged_usd, stats.bounded_usd, stats.has_any_cost)
    prefix = f"{label} | " if label is not None else ""
    lines = [
        f"| {prefix}questions | runs | days | attempts | made | no_record | refused | "
        "submit_failed | full_ensemble | forecast_fallback | parser_fallback | "
        "made_median | made_longest | failed_median | q_in_3h | cost |",
        f"| {'--- | ' if label is not None else ''}" + " | ".join(["---"] * 16) + " |",
        f"| {prefix}{stats.distinct_questions} | {stats.runs} | {stats.utc_days} | "
        f"{stats.attempts} | {_format_pct(stats.made, stats.attempts)} | "
        f"{stats.no_record} | {stats.refused} | {stats.submit_failed} | "
        f"{_format_pct(stats.full_ensemble, stats.made)} | "
        f"{_format_pct(stats.forecast_fallback_ok, stats.forecast_ok)} | "
        f"{_format_pct(stats.parser_fallback_ok, stats.parser_ok)} | "
        f"{_format_minutes(stats.made_seconds, agg='median')} | "
        f"{_format_minutes(stats.made_seconds, agg='max')} | "
        f"{_format_minutes(stats.failed_seconds, agg='median')} | "
        f"{q3h_str} | {cost_str} |",
    ]
    if stats.has_assumed_free:
        lines.append("Note: Google cost is assumed zero, not measured.")
    return lines


def _flatten_operation(op: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten an operation dict so nested per-model fields appear as `<model_key>.<field>`."""
    flat: dict[str, Any] = {}
    for key, val in op.items():
        if key == "models" and isinstance(val, Mapping):
            for mkey, mval in val.items():
                if isinstance(mval, Mapping):
                    for sub_k, sub_v in mval.items():
                        flat[f"{mkey}.{sub_k}"] = sub_v
                else:
                    flat[f"models.{mkey}"] = mval
        else:
            flat[key] = val
    return flat


def _extract_profile_meta(attempts: Sequence[_Attempt]) -> list[dict[str, Any]]:
    """Collect unique non-empty `run_started.data['profile']` dicts across runs in `attempts`.

    Returns one metadata dict per run that recorded profile metadata; older
    runs without metadata are skipped.
    """
    seen_runs: set[str] = set()
    metas: list[dict[str, Any]] = []
    for att in attempts:
        if att.run_id in seen_runs or att.run_started is None:
            continue
        seen_runs.add(att.run_id)
        prof = (
            att.run_started.data.get("profile") if isinstance(att.run_started.data, dict) else None
        )
        if isinstance(prof, dict) and prof:
            metas.append(prof)
    return metas


def _render_type_table(attempts: Sequence[_Attempt]) -> list[str]:
    """Render made/attempted counts grouped by question type (missing records as `unknown`)."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [made, attempts]
    for att in attempts:
        rec = att.record
        if _is_refused(rec):
            continue
        qtype = rec.question_type if rec is not None else "unknown"
        counts[qtype][1] += 1
        if _is_made(rec):
            counts[qtype][0] += 1

    lines = ["### By question type", "| type | made | attempts |", "| --- | --- | --- |"]
    for qtype in sorted(counts.keys()):
        made, total = counts[qtype]
        lines.append(f"| {qtype} | {made} | {total} |")
    return lines


def _render_models_table(attempts: Sequence[_Attempt]) -> list[str]:
    """Render per-(model, role) call counts, skips, outcomes, latency, tokens, share, and cost."""
    calls_by_mr: dict[tuple[str, str], list[LlmCall]] = defaultdict(list)
    other_outcomes: set[str] = set()
    member_by_model: Counter[str] = Counter()
    total_used_members = 0

    for att in attempts:
        rec = att.record
        if rec is None:
            continue
        for member in rec.members:
            if member.status == "ok":
                total_used_members += 1
                if member.model:
                    member_by_model[member.model] += 1
        for call in rec.llm_calls or ():
            calls_by_mr[(call.model, call.role)].append(call)
            if not _is_skip_call(call) and call.outcome != "ok":
                other_outcomes.add(call.outcome)

    if not calls_by_mr:
        return ["### Models", "no model calls recorded"]

    extra_cols = sorted(other_outcomes)
    headers = [
        "model",
        "role",
        "calls",
        "answered",
        "skips",
        *extra_cols,
        "median_s",
        "mean_in",
        "mean_out",
        "mean_reasoning",
        "member_share",
        "cost",
    ]
    lines = [
        "### Models",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for model, role in sorted(calls_by_mr.keys()):
        all_calls = calls_by_mr[(model, role)]
        skips = [c for c in all_calls if _is_skip_call(c)]
        non_skips = [c for c in all_calls if not _is_skip_call(c)]
        answered = [c for c in non_skips if c.outcome == "ok"]
        outcome_counts = Counter(c.outcome for c in non_skips if c.outcome != "ok")

        med_s = f"{statistics.median([c.seconds for c in answered]):.1f}" if answered else "n/a"
        in_toks = [c.prompt_tokens for c in answered if c.prompt_tokens is not None]
        out_toks = [c.completion_tokens for c in answered if c.completion_tokens is not None]
        reas_toks = [c.reasoning_tokens for c in answered if c.reasoning_tokens is not None]
        mean_in = f"{sum(in_toks) / len(in_toks):.0f}" if in_toks else "n/a"
        mean_out = f"{sum(out_toks) / len(out_toks):.0f}" if out_toks else "n/a"
        mean_reas = f"{sum(reas_toks) / len(reas_toks):.0f}" if reas_toks else "n/a"

        if role == "default" and total_used_members > 0:
            share = _format_pct(member_by_model.get(model, 0), total_used_members)
        else:
            share = "n/a"

        charged = sum(
            c.cost_usd for c in all_calls if c.cost_usd is not None and c.cost_source == "reported"
        )
        bounded = sum(
            c.cost_usd
            for c in all_calls
            if c.cost_usd is not None and c.cost_source in ("ceiling", "reserved")
        )
        has_cost = any(c.cost_usd is not None for c in all_calls)
        cost_str = _format_cost(charged, bounded, has_cost)

        row_vals = [
            model,
            role,
            str(len(non_skips)),
            str(len(answered)),
            str(len(skips)),
            *(str(outcome_counts.get(col, 0)) for col in extra_cols),
            med_s,
            mean_in,
            mean_out,
            mean_reas,
            share,
            cost_str,
        ]
        lines.append("| " + " | ".join(row_vals) + " |")

    return lines


def _render_failure_breakdown(attempts: Sequence[_Attempt]) -> list[str]:
    """Render degraded-record counts, lost members by stage, and truncated distinct errors.

    Refused questions are excluded from degraded-record counts (they reflect
    pre-flight safety checks rather than model degradation), while their error
    text is still listed so refusals remain visible.
    """
    degraded_counts: Counter[str] = Counter()
    lost_by_stage: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()

    for att in attempts:
        rec = att.record
        if rec is None:
            continue
        if not _is_refused(rec):
            for reason in degraded_reasons(rec):
                degraded_counts[reason] += 1
        if rec.status != "ok" and rec.error:
            error_counts[rec.error[:100]] += 1
        for member in rec.members:
            if member.status == "error":
                lost_by_stage[member.error_stage or "unknown"] += 1
                if member.error:
                    error_counts[member.error[:100]] += 1
        for res in rec.research:
            if res.status == "error" and res.error:
                error_counts[res.error[:100]] += 1

    lines = ["### Why it failed"]
    if degraded_counts:
        deg_str = ", ".join(f"{k}={v}" for k, v in sorted(degraded_counts.items()))
    else:
        deg_str = "none"
    lines.append(f"- Degraded records: {deg_str}")

    if lost_by_stage:
        stage_str = ", ".join(f"{k}={v}" for k, v in sorted(lost_by_stage.items()))
    else:
        stage_str = "none"
    lines.append(f"- Lost members by stage: {stage_str}")

    if error_counts:
        lines.append("- Distinct errors (first 100 chars):")
        for msg, count in sorted(error_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"  - ({count}) {msg}")
    else:
        lines.append("- Distinct errors: none")
    return lines


def _render_group_warnings(
    attempts: Sequence[_Attempt],
    stats: _SummaryStats,
    run_finished_ids: set[str],
) -> list[str]:
    """Build warning lines for short observation windows, mixed operation hashes, and unfinished runs."""
    warnings: list[str] = []
    if stats.utc_days < _MIN_DAYS_FOR_EVIDENCE:
        warnings.append(
            "WARNING: outages hit many questions at once: "
            f"this is closer to {stats.utc_days} days of evidence "
            f"than to {stats.distinct_questions} questions."
        )

    metas = _extract_profile_meta(attempts)
    op_hashes: dict[str, dict[str, Any]] = {}
    for meta in metas:
        op_hash = meta.get("operation_hash")
        op = meta.get("operation")
        if isinstance(op_hash, str) and isinstance(op, dict):
            op_hashes.setdefault(op_hash, op)
    if len(op_hashes) > 1:
        ordered_ops = list(op_hashes.values())
        base_flat = _flatten_operation(ordered_ops[0])
        changed_fields: set[str] = set()
        for other in ordered_ops[1:]:
            other_flat = _flatten_operation(other)
            for field, _, _ in differences(base_flat, other_flat):
                changed_fields.add(field)
        fields_str = ", ".join(sorted(changed_fields)) if changed_fields else "unknown"
        warnings.append(
            f"WARNING: {len(op_hashes)} distinct operation_hash values mixed in this group "
            f"(changed: {fields_str})."
        )

    started_runs = {a.run_id for a in attempts if a.run_started is not None}
    unfinished = sorted(started_runs - run_finished_ids)
    if unfinished:
        warnings.append(f"WARNING: {len(unfinished)} run(s) without run_finished.")
    return warnings


def profile_report(
    forecasts: list[ForecastRecord],
    events: list[LogEvent],
    *,
    variant: str | None,
    since: datetime | None,
) -> str:
    """Format a Markdown-friendly operational report grouped by `(variant, config_hash, source_hash)`.

    Groups are ordered newest first. Optionally filters to `variant` and/or
    runs starting at or after `since`. Returns `"no data"` when no attempts
    match. Never prints forecast quality scores.
    """
    attempts, _, run_finished_ids, fetch_failed_count = _build_attempts(
        forecasts, events, since=since
    )
    if variant is not None:
        attempts = [a for a in attempts if a.group[0] == variant]

    if not attempts:
        return "no data"

    grouped = _group_attempts(attempts)
    sections: list[str] = []

    if fetch_failed_count > 0:
        sections.append(f"WARNING: {fetch_failed_count} fetch_failed event(s) in log.")

    for (var_name, cfg_hash, src_hash), group_attempts in grouped:
        stats = _compute_summary(group_attempts)
        lines: list[str] = [
            f"## {var_name or 'unknown'} (config_hash={cfg_hash} source_hash={src_hash or 'null'})",
            *_summary_lines(stats),
            "",
            *_render_type_table(group_attempts),
            "",
            *_render_models_table(group_attempts),
            "",
            *_render_failure_breakdown(group_attempts),
        ]
        group_warnings = _render_group_warnings(group_attempts, stats, run_finished_ids)
        if group_warnings:
            lines.append("")
            lines.append("### Warnings")
            lines.extend(group_warnings)
        sections.append("\n".join(lines))

    notes_block = "\n".join(["### Notes", *(f"- {n}" for n in _FIXED_NOTES)])
    sections.append(notes_block)
    return "\n\n".join(sections)


def _count_changed_links(val_a: Any, val_b: Any) -> int:
    list_a = val_a if isinstance(val_a, list) else []
    list_b = val_b if isinstance(val_b, list) else []
    n = max(len(list_a), len(list_b))
    changed = 0
    for idx in range(n):
        item_a = list_a[idx] if idx < len(list_a) else None
        item_b = list_b[idx] if idx < len(list_b) else None
        if item_a != item_b:
            changed += 1
    return changed


def _first_attempts_by_question(
    attempts: Sequence[_Attempt],
) -> tuple[dict[int, _Attempt], dict[int, int]]:
    """Return `(first_attempt_by_qid, reruns_by_qid)` ordered chronologically."""
    min_dt = datetime.min.replace(tzinfo=UTC)
    by_qid: dict[int, list[tuple[datetime, int, _Attempt]]] = defaultdict(list)
    for idx, att in enumerate(attempts):
        if att.question_id is None:
            continue
        by_qid[att.question_id].append((att.at or min_dt, idx, att))

    firsts: dict[int, _Attempt] = {}
    reruns: dict[int, int] = {}
    for qid, items in by_qid.items():
        items.sort(key=lambda t: (t[0], t[1]))
        firsts[qid] = items[0][2]
        reruns[qid] = len(items) - 1
    return firsts, reruns


def pair_report(
    forecasts: list[ForecastRecord],
    events: list[LogEvent],
    a: str,
    b: str,
    *,
    since: datetime | None,
) -> str:
    """Compare two profiles' newest groups side by side on their shared questions.

    Uses only each profile's first attempt at every shared question so reruns
    cannot cherry-pick outcomes. Reports strategy/code differences, operational
    differences, shared-question overlap, timing gaps, and summary rows.
    Raises `ValueError` if profile `a` or `b` has no matching attempts.
    """
    attempts, _, _, _ = _build_attempts(forecasts, events, since=since)
    groups_a = _group_attempts([att for att in attempts if att.group[0] == a])
    groups_b = _group_attempts([att for att in attempts if att.group[0] == b])

    if not groups_a:
        raise ValueError(f"Profile {a!r} has no attempts")
    if not groups_b:
        raise ValueError(f"Profile {b!r} has no attempts")

    key_a, atts_a = groups_a[0]
    key_b, atts_b = groups_b[0]

    lines: list[str] = [
        f"## Pair: {a} vs {b}",
        f"- {a}: config_hash={key_a[1]} source_hash={key_a[2] or 'null'}",
        f"- {b}: config_hash={key_b[1]} source_hash={key_b[2] or 'null'}",
    ]
    if len(groups_a) > 1:
        lines.append(
            f"- Note: using newest group for {a} ({len(groups_a) - 1} older group(s) ignored)."
        )
    if len(groups_b) > 1:
        lines.append(
            f"- Note: using newest group for {b} ({len(groups_b) - 1} older group(s) ignored)."
        )

    # What differs: strategy identity + source_hash, then operational differences
    metas_a = _extract_profile_meta(atts_a)
    metas_b = _extract_profile_meta(atts_b)
    id_a = metas_a[-1].get("identity") if metas_a else None
    id_b = metas_b[-1].get("identity") if metas_b else None
    op_a = metas_a[-1].get("operation") if metas_a else None
    op_b = metas_b[-1].get("operation") if metas_b else None

    lines.append("")
    lines.append("### What differs")
    diff_lines: list[str] = []
    if isinstance(id_a, dict) and isinstance(id_b, dict):
        for field, val_a, val_b in differences(id_a, id_b):
            if field in ("forecast", "parser"):
                n_changed = _count_changed_links(val_a, val_b)
                diff_lines.append(
                    f"- {field} ({n_changed} changed link(s)): {val_a!r} vs {val_b!r}"
                )
            else:
                diff_lines.append(f"- {field}: {val_a!r} vs {val_b!r}")
    else:
        diff_lines.append("- strategy identity: unknown")

    if key_a[2] != key_b[2]:
        diff_lines.append(f"- source_hash: {key_a[2] or 'null'} vs {key_b[2] or 'null'}")

    if diff_lines:
        lines.extend(diff_lines)
    else:
        lines.append("- none")

    if len(diff_lines) > 1:
        lines.append(
            "WARNING: More than one thing changed: a difference in results cannot be attributed to one of them."
        )

    lines.append("")
    lines.append("### Operational differences (which can change reliability)")
    if isinstance(op_a, dict) and isinstance(op_b, dict):
        op_diffs = differences(_flatten_operation(op_a), _flatten_operation(op_b))
        if op_diffs:
            for field, val_a, val_b in op_diffs:
                lines.append(f"- {field}: {val_a!r} vs {val_b!r}")
        else:
            lines.append("- none")
    else:
        lines.append("- unknown")

    # Shared questions (first attempt only)
    first_a, reruns_a = _first_attempts_by_question(atts_a)
    first_b, reruns_b = _first_attempts_by_question(atts_b)
    qids_a = set(first_a.keys())
    qids_b = set(first_b.keys())
    shared_qids = sorted(qids_a & qids_b)
    only_a = len(qids_a - qids_b)
    only_b = len(qids_b - qids_a)

    made_both = 0
    made_only_a = 0
    made_only_b = 0
    made_neither = 0
    gaps_min: list[float] = []
    a_first = 0
    over_60_min = 0

    shared_atts_a: list[_Attempt] = []
    shared_atts_b: list[_Attempt] = []
    shared_reruns_a = 0
    shared_reruns_b = 0

    for qid in shared_qids:
        att_a = first_a[qid]
        att_b = first_b[qid]
        shared_atts_a.append(att_a)
        shared_atts_b.append(att_b)
        shared_reruns_a += reruns_a.get(qid, 0)
        shared_reruns_b += reruns_b.get(qid, 0)

        ok_a = _is_made(att_a.record)
        ok_b = _is_made(att_b.record)
        if ok_a and ok_b:
            made_both += 1
        elif ok_a:
            made_only_a += 1
        elif ok_b:
            made_only_b += 1
        else:
            made_neither += 1

        if att_a.at is not None and att_b.at is not None:
            gap_min = (att_b.at - att_a.at).total_seconds() / 60.0
            gaps_min.append(gap_min)
            if abs(gap_min) > 60.0:
                over_60_min += 1
            if att_a.at < att_b.at:
                a_first += 1

    lines.append("")
    lines.append("### Same questions (first attempt only)")
    lines.append(
        f"- Shared questions: {len(shared_qids)} "
        f"(only {a}: {only_a}, only {b}: {only_b}; reruns on shared: {a}={shared_reruns_a}, {b}={shared_reruns_b})"
    )
    lines.append(
        f"- Outcomes on shared: both made={made_both}, only {a} made={made_only_a}, "
        f"only {b} made={made_only_b}, neither made={made_neither}"
    )

    lines.append("")
    lines.append("### Timing")
    if gaps_min:
        med_gap = statistics.median(gaps_min)
        lines.append(
            f"- Median gap ({b} - {a}): {med_gap:+.1f} min | "
            f"pairs > 60 min apart: {over_60_min}/{len(gaps_min)} | "
            f"{a} ran first: {a_first}/{len(gaps_min)}"
        )
    else:
        lines.append("- Timing: n/a")

    lines.append("")
    lines.append("### Summary on shared questions")
    if shared_qids:
        stats_a = _compute_summary(shared_atts_a)
        stats_b = _compute_summary(shared_atts_b)
        row_a = _summary_lines(stats_a, label=a)
        row_b = _summary_lines(stats_b, label=b)
        # Share one header for both rows, then any assumed-free note once.
        lines.append(row_a[0])
        lines.append(row_a[1])
        lines.append(row_a[2])
        lines.append(row_b[2])
        if stats_a.has_assumed_free or stats_b.has_assumed_free:
            lines.append("Note: Google cost is assumed zero, not measured.")
    else:
        lines.append("no shared questions")

    lines.append("")
    lines.append("### Notes")
    lines.extend(f"- {n}" for n in _FIXED_NOTES)
    return "\n".join(lines)
