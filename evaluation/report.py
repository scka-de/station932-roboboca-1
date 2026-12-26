"""Join forecast logs with resolutions and render plain-text evaluation reports.

Called by `evaluation.__main__` (`score`) and the test suite. Groups forecasts
by `(variant, config_hash, source_hash)`, selects each question's latest valid
in-time forecast, computes baseline/Brier/calibration diagnostics, cross-checks
against Metaculus's official scores, and lists the worst questions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from evaluation.records import ResolutionRecord, parse_utc_datetime
from evaluation.resolutions import resolution_for
from evaluation.scores import (
    SCORABLE_TYPES,
    Unscorable,
    baseline_score,
    brier,
    calibration_table,
    outcome_probability,
)
from forecast_log.records import ForecastRecord, payload_problems

_SELF_CHECK_TOLERANCE = 0.1


@dataclass(frozen=True)
class _ScoredRow:
    record: ForecastRecord
    p: float
    baseline: float
    official_spot_peer: float | None
    official_spot_baseline: float | None
    question_weight: float
    p_yes: float | None
    happened: bool | None


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def forecast_time(record: ForecastRecord) -> datetime | None:
    """Return the effective UTC timestamp of `record` (`submitted_at` if submitted, else `predicted_at`)."""
    if record.submit_status == "submitted" and record.submitted_at:
        return parse_utc_datetime(record.submitted_at)
    return parse_utc_datetime(record.predicted_at)


def question_cutoff(record: ForecastRecord, resolution: ResolutionRecord | None) -> datetime | None:
    """Return the UTC spot-scoring cutoff for a question, or None if unknown.

    Forecasts made at or after this time are excluded as `late`. Uses the first
    one available: spot scoring time, reveal time (from the resolution or the log,
    ignored if not after the open time), actual close time, scheduled close time.
    The result is never later than `actual_close_time`, when that is known.
    """
    open_dt = parse_utc_datetime(record.question.get("open_time"))
    actual_close = (
        parse_utc_datetime(resolution.actual_close_time) if resolution is not None else None
    )
    scheduled_close = parse_utc_datetime(record.question.get("close_time"))
    spot_scoring = (
        parse_utc_datetime(resolution.spot_scoring_time) if resolution is not None else None
    )
    cp_reveal = (
        parse_utc_datetime(resolution.cp_reveal_time) if resolution is not None else None
    ) or parse_utc_datetime(record.question.get("cp_reveal_time"))

    if spot_scoring is not None:
        spot: datetime | None = spot_scoring
    elif cp_reveal is not None and (open_dt is None or cp_reveal > open_dt):
        spot = cp_reveal
    elif actual_close is not None:
        spot = actual_close
    else:
        spot = scheduled_close

    if spot is not None and actual_close is not None:
        return min(spot, actual_close)
    return spot or actual_close


def _is_before_cutoff(record: ForecastRecord, resolution: ResolutionRecord | None) -> bool:
    ft = forecast_time(record)
    if ft is None:
        return False
    cutoff = question_cutoff(record, resolution)
    if cutoff is None:
        return True
    return ft < cutoff


def _rec_sort_key(record: ForecastRecord) -> tuple[datetime, str]:
    min_dt = datetime.min.replace(tzinfo=UTC)
    ft = forecast_time(record) or parse_utc_datetime(record.finished_at) or min_dt
    return (ft, record.finished_at)


def _format_hashes(hashes: list[str]) -> str:
    unique: list[str] = []
    for h in hashes:
        if h not in unique:
            unique.append(h)
    return ",".join(unique) if unique else "none"


def _record_payload_state(record: ForecastRecord) -> str:
    if record.question_type not in SCORABLE_TYPES:
        return "valid"
    if record.payload is None:
        return "no_payload"
    if record.payload_problems:
        return "invalid_payload"
    if payload_problems(record.payload, record.question):
        return "invalid_payload"
    return "valid"


def score_report(
    forecasts: list[ForecastRecord],
    latest: dict[tuple[int, str], ResolutionRecord],
    *,
    variant: str | None,
    worst: int = 10,
) -> str:
    """Join forecast log records with resolutions and return a plain-text score report.

    Warns if any `(question_id, account)` has multiple submitted records across
    all logs, optionally filters to `variant`, groups records by
    `(variant, config_hash, source_hash)`, and renders each group. Returns
    `"no data"` (after any warnings) when no forecasts match.
    """
    # Count submitted records per (question_id, account) over ALL forecasts before filtering/grouping
    submitted_by_qa: dict[tuple[int, str], int] = {}
    for rec in forecasts:
        if rec.submit_status == "submitted":
            qa = (rec.question_id, rec.account)
            submitted_by_qa[qa] = submitted_by_qa.get(qa, 0) + 1
    dup_warnings = [
        f"WARNING: question {qid} (account={acct}) has {count} submitted records; "
        "repeated runs should be dry runs"
        for (qid, acct), count in sorted(submitted_by_qa.items())
        if count > 1
    ]

    filtered = (
        [r for r in forecasts if r.variant == variant] if variant is not None else list(forecasts)
    )
    if not filtered:
        if dup_warnings:
            return "\n".join([*dup_warnings, "no data"])
        return "no data"

    groups: dict[tuple[str, str, str | None], list[ForecastRecord]] = {}
    for rec in filtered:
        key = (rec.variant, rec.config_hash, rec.source_hash)
        groups.setdefault(key, []).append(rec)

    sections: list[str] = []
    for key in sorted(groups.keys(), key=lambda k: (k[0], k[1], k[2] or "")):
        var_name, cfg_hash, src_hash = key
        recs = groups[key]
        sections.append(
            _render_group(
                var_name=var_name,
                cfg_hash=cfg_hash,
                src_hash=src_hash,
                recs=recs,
                latest=latest,
                worst=worst,
            )
        )

    body = "\n\n".join(sections)
    if dup_warnings:
        return "\n".join(dup_warnings) + "\n\n" + body
    return body


def _render_group(
    *,
    var_name: str,
    cfg_hash: str,
    src_hash: str | None,
    recs: list[ForecastRecord],
    latest: dict[tuple[int, str], ResolutionRecord],
    worst: int,
) -> str:
    """Render one `(variant, config_hash, source_hash)` section of the score report.

    Picks the latest valid in-time forecast per question (preferring submitted
    over dry-run), tallies failed and unscorable counts, computes per-type
    baseline means, official weighted spot-peer sum, self-check against
    Metaculus's `spot_baseline_score`, binary Brier/calibration, and worst rows.
    """
    lines: list[str] = [
        f"=== variant={var_name} config_hash={cfg_hash} source_hash={src_hash or 'null'} ==="
    ]

    # Official weighted spot peer sum: every (question_id, account) with a submitted record
    # and a finite spot_peer_score in that account's score_data, once per group.
    official_peers: dict[tuple[int, str], tuple[float, float]] = {}
    for rec in sorted(recs, key=_rec_sort_key):
        if rec.submit_status != "submitted":
            continue
        own_res = latest.get((rec.question_id, rec.account))
        if own_res is None or not isinstance(own_res.score_data, dict):
            continue
        raw_peer = own_res.score_data.get("spot_peer_score")
        if not _is_finite_number(raw_peer):
            continue
        raw_weight = rec.question.get("question_weight")
        weight = float(raw_weight) if _is_finite_number(raw_weight) else 1.0
        official_peers[(rec.question_id, rec.account)] = (float(raw_peer), weight)

    if official_peers:
        weighted_sum = sum(peer * weight for peer, weight in official_peers.values())
        official_peer_line = (
            f"Official weighted spot peer sum: {weighted_sum:.4f} (n={len(official_peers)})"
        )
    else:
        official_peer_line = "Official weighted spot peer sum: no data"

    by_question: dict[int, list[ForecastRecord]] = {}
    for rec in recs:
        by_question.setdefault(rec.question_id, []).append(rec)

    attempted = len(by_question)
    failed = 0
    withheld = 0
    unscorable_counts: dict[str, int] = {}
    scored_rows: list[_ScoredRow] = []

    for qid in sorted(by_question.keys()):
        q_recs = by_question[qid]
        res = resolution_for(latest, qid)

        submitted_recs = [r for r in q_recs if r.submit_status == "submitted"]
        dry_run_recs = [r for r in q_recs if r.submit_status == "dry_run"]

        if not submitted_recs and not dry_run_recs:
            if any(r.submit_status == "withheld" for r in q_recs):
                withheld += 1
            else:
                failed += 1
            continue

        intime_submitted = [r for r in submitted_recs if _is_before_cutoff(r, res)]
        intime_dry = [r for r in dry_run_recs if _is_before_cutoff(r, res)]

        if not intime_submitted and not intime_dry:
            unscorable_counts["late"] = unscorable_counts.get("late", 0) + 1
            continue

        valid_submitted = [r for r in intime_submitted if _record_payload_state(r) == "valid"]
        valid_dry = [r for r in intime_dry if _record_payload_state(r) == "valid"]

        if valid_submitted:
            selected = max(valid_submitted, key=_rec_sort_key)
        elif valid_dry:
            selected = max(valid_dry, key=_rec_sort_key)
        else:
            fallback = max(intime_submitted or intime_dry, key=_rec_sort_key)
            reason = _record_payload_state(fallback)
            unscorable_counts[reason] = unscorable_counts.get(reason, 0) + 1
            continue

        if selected.question_type not in SCORABLE_TYPES:
            unscorable_counts["unsupported_type"] = unscorable_counts.get("unsupported_type", 0) + 1
            continue

        if res is None:
            unscorable_counts["not_resolved"] = unscorable_counts.get("not_resolved", 0) + 1
            continue

        try:
            outcome = outcome_probability(
                selected.question_type,
                selected.question,
                selected.payload,
                res,
            )
            b_score = baseline_score(selected.question_type, outcome)
        except Unscorable as exc:
            unscorable_counts[exc.reason] = unscorable_counts.get(exc.reason, 0) + 1
            continue

        official_spot_peer: float | None = None
        official_spot_baseline: float | None = None
        if selected.submit_status == "submitted":
            own_res = latest.get((selected.question_id, selected.account))
            if own_res is not None and isinstance(own_res.score_data, dict):
                raw_peer = own_res.score_data.get("spot_peer_score")
                raw_base = own_res.score_data.get("spot_baseline_score")
                if _is_finite_number(raw_peer):
                    official_spot_peer = float(raw_peer)
                if _is_finite_number(raw_base):
                    official_spot_baseline = float(raw_base)

        raw_weight = selected.question.get("question_weight")
        weight = float(raw_weight) if _is_finite_number(raw_weight) else 1.0

        p_yes: float | None = None
        happened: bool | None = None
        if selected.question_type == "binary" and selected.payload is not None:
            p_yes = float(selected.payload["probability_yes"])
            happened = (res.resolution or "").strip().lower() == "yes"

        scored_rows.append(
            _ScoredRow(
                record=selected,
                p=outcome.p,
                baseline=b_score,
                official_spot_peer=official_spot_peer,
                official_spot_baseline=official_spot_baseline,
                question_weight=weight,
                p_yes=p_yes,
                happened=happened,
            )
        )

    unscorable_str = (
        ", ".join(f"{k}={v}" for k, v in sorted(unscorable_counts.items()))
        if unscorable_counts
        else "none"
    )
    withheld_part = f" withheld={withheld}" if withheld > 0 else ""
    lines.append(
        f"Counts: attempted={attempted} scored={len(scored_rows)} failed={failed}"
        f"{withheld_part} unscorable=({unscorable_str})"
    )
    if withheld > 0:
        lines.append(
            f"Note: {withheld} withheld questions are left out; "
            "do not compare these means with a profile that withheld another number."
        )

    if not scored_rows:
        lines.append("Baseline means by type: no data")
        lines.append(official_peer_line)
        lines.append("Binary Brier: no data")
        return "\n".join(lines)

    # Per-type means
    by_type: dict[str, list[float]] = {}
    for row in scored_rows:
        by_type.setdefault(row.record.question_type, []).append(row.baseline)
    type_parts = [
        f"{qtype}: mean={sum(vals) / len(vals):.4f} (n={len(vals)})"
        for qtype, vals in sorted(by_type.items())
    ]
    lines.append("Baseline means by type: " + "; ".join(type_parts))

    # Official weighted spot peer sum
    lines.append(official_peer_line)

    # Self-check against Metaculus spot_baseline_score
    check_rows = [r for r in scored_rows if r.official_spot_baseline is not None]
    if check_rows:
        our_mean = sum(r.baseline for r in check_rows) / len(check_rows)
        their_mean = sum(r.official_spot_baseline or 0.0 for r in check_rows) / len(check_rows)
        max_diff = max(abs(r.baseline - (r.official_spot_baseline or 0.0)) for r in check_rows)
        lines.append(
            f"Self-check (n={len(check_rows)}): ours={our_mean:.4f} metaculus={their_mean:.4f} "
            f"max_abs_diff={max_diff:.4f}"
        )
        if max_diff > _SELF_CHECK_TOLERANCE:
            lines.append(
                f"WARNING: baseline self-check max_abs_diff {max_diff:.4f} exceeds {_SELF_CHECK_TOLERANCE}"
            )

    # Binary diagnostics
    binary_pairs = [
        (r.p_yes, r.happened) for r in scored_rows if r.p_yes is not None and r.happened is not None
    ]
    if binary_pairs:
        brier_mean = sum(brier(p, y) for p, y in binary_pairs) / len(binary_pairs)
        lines.append(f"Binary Brier: {brier_mean:.6f} (n={len(binary_pairs)})")
        lines.append("Calibration:")
        for bucket, n, mean_p, obs_rate in calibration_table(binary_pairs):
            lo_pct = bucket * 10
            hi_pct = (bucket + 1) * 10
            lines.append(
                f"  [{lo_pct:2d}%-{hi_pct:3d}%): n={n} mean={mean_p:.4f} observed={obs_rate:.4f}"
            )
    else:
        lines.append("Binary Brier: no data")

    # Worst table
    if worst > 0:
        worst_rows = sorted(scored_rows, key=lambda r: (r.baseline, r.record.question_id))[:worst]
        lines.append(f"Worst {len(worst_rows)}:")
        lines.append(
            "  question_id | type | p | baseline | spot_peer | members | mark | record_id | research_hashes | reasoning_hashes"
        )
        for row in worst_rows:
            rec = row.record
            peer_str = (
                f"{row.official_spot_peer:.4f}" if row.official_spot_peer is not None else "n/a"
            )
            members_str = f"{rec.members_used}/{rec.members_configured}"
            mark = "0.5!" if (row.p_yes is not None and abs(row.p_yes - 0.5) < 1e-12) else ""
            res_hashes = _format_hashes([e.text_sha256 for e in rec.research if e.text_sha256])
            reason_hashes = _format_hashes(
                [m.reasoning_sha256 for m in rec.members if m.reasoning_sha256]
            )
            lines.append(
                f"  {rec.question_id} | {rec.question_type} | {row.p:.4f} | "
                f"{row.baseline:.4f} | {peer_str} | {members_str} | {mark} | "
                f"{rec.record_id} | {res_hashes} | {reason_hashes}"
            )

    return "\n".join(lines)
