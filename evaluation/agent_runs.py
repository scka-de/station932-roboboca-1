"""Load per-run dry-run folders, classify outcomes, match pairs, and format the agent study report.

Called by `evaluation.__main__` (`python -m evaluation agents`) and
`ops.dry_runs`. Keeps all outcome classification and summary calculations pure
from saved `forecast_log/` files and `result.json` without storing derived
state.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from evaluation.operations import _REFUSED_PREFIXES
from evaluation.records import parse_utc_datetime
from forecast_log.records import ForecastRecord, LlmCall, LogEvent
from forecast_log.store import ForecastLogStore

_FOLDER_RE = re.compile(
    r"^p([1-9][0-9]*)-([a-z0-9_]+)-([1-9][0-9]*)-t([1-9][0-9]*)-([12])-(without|with)$"
)
_WILSON_Z = 1.959964
_MAX_ERROR_PREVIEW_CHARS = 160
_NUM_OR_MC_TYPES = frozenset({"numeric", "discrete", "multiple_choice"})


@dataclass(frozen=True)
class RunKey:
    """Structured identifier encoded in a dry-run folder name."""

    pass_no: int
    pair: str
    post_id: int
    pair_try: int
    position: int
    arm: str

    def folder(self) -> str:
        """Return the canonical folder name, e.g. `p1-nemotron-43324-t1-1-without`."""
        return (
            f"p{self.pass_no}-{self.pair}-{self.post_id}"
            f"-t{self.pair_try}-{self.position}-{self.arm}"
        )

    @classmethod
    def parse(cls, name: str) -> RunKey | None:
        """Parse a dry-run folder name into a `RunKey`, or return None if invalid."""
        match = _FOLDER_RE.fullmatch(name)
        if match is None:
            return None
        return cls(
            pass_no=int(match.group(1)),
            pair=match.group(2),
            post_id=int(match.group(3)),
            pair_try=int(match.group(4)),
            position=int(match.group(5)),
            arm=match.group(6),
        )


@dataclass(frozen=True)
class StudyRun:
    """Loaded log data, `result.json`, and classified outcome for one dry-run folder."""

    key: RunKey
    record: ForecastRecord | None
    events: tuple[LogEvent, ...]
    result: dict[str, Any] | None
    unreadable_lines: int
    outcome: str
    counts: bool
    quota_hit: bool


def real_calls(record: ForecastRecord | None) -> list[LlmCall]:
    """Return all non-skipped LLM calls from `record` (`attempt >= 1` and not `skipped_*`)."""
    if record is None or not record.llm_calls:
        return []
    return [c for c in record.llm_calls if c.attempt >= 1 and not c.outcome.startswith("skipped_")]


def _classify_run(
    *,
    record: ForecastRecord | None,
    events: Sequence[LogEvent],
    result: dict[str, Any] | None,
) -> tuple[str, bool, bool]:
    """Return `(outcome, counts, quota_hit)` applying the classification table in order."""
    if result is None:
        return "interrupted", False, False

    has_run_started = any(ev.event == "run_started" for ev in events)
    if not has_run_started:
        return "not_started", False, False

    calls = real_calls(record)
    if (
        record is not None
        and record.status == "failed"
        and not calls
        and (record.error or "").strip().startswith(_REFUSED_PREFIXES)
    ):
        return "refused", False, False

    has_daily_quota = any(c.outcome == "daily_quota" for c in calls)
    has_ok_call = any(c.outcome == "ok" for c in calls)
    if has_daily_quota and not has_ok_call:
        return "no_quota", False, False

    if record is None or record.status != "ok":
        return "failed", True, has_daily_quota

    agent_finished = [ev for ev in events if ev.event == "agent_finished"]
    last_finished = agent_finished[-1] if agent_finished else None
    if last_finished is not None and last_finished.data.get("early_answer"):
        return "early", True, has_daily_quota
    if last_finished is not None and last_finished.data.get("kept_answer"):
        return "kept", True, has_daily_quota
    return "answered", True, has_daily_quota


def load_run_folder(folder: Path, key: RunKey) -> StudyRun:
    """Load and classify one dry-run folder whose `RunKey` is already known."""
    result_path = folder / "result.json"
    result: dict[str, Any] | None = None
    if result_path.is_file():
        try:
            raw = json.loads(result_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                result = raw
        except (OSError, ValueError):
            result = None

    store = ForecastLogStore(folder / "forecast_log")
    fc_res = store.read_forecasts()
    ev_res = store.read_events()
    unreadable = (
        len(fc_res.corrupt_lines)
        + len(fc_res.unsupported_lines)
        + len(ev_res.corrupt_lines)
        + len(ev_res.unsupported_lines)
    )
    record = fc_res.records[-1] if fc_res.records else None
    events = tuple(ev_res.records)
    outcome, counts, quota_hit = _classify_run(record=record, events=events, result=result)
    return StudyRun(
        key=key,
        record=record,
        events=events,
        result=result,
        unreadable_lines=unreadable,
        outcome=outcome,
        counts=counts,
        quota_hit=quota_hit,
    )


def load_runs(root: Path) -> list[StudyRun]:
    """Read every valid dry-run subfolder under `root` and return sorted `StudyRun` objects."""
    if not root.exists() or not root.is_dir():
        return []

    runs: list[StudyRun] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        key = RunKey.parse(entry.name)
        if key is None:
            continue
        runs.append(load_run_folder(entry, key))

    runs.sort(
        key=lambda r: (
            r.key.pass_no,
            r.key.pair,
            r.key.post_id,
            r.key.pair_try,
            r.key.position,
            r.key.arm,
        )
    )
    return runs


def _run_source_hash(run: StudyRun) -> str | None:
    if run.record is not None:
        return run.record.source_hash or None
    for ev in run.events:
        if ev.event == "run_started":
            sh = ev.data.get("source_hash")
            if isinstance(sh, str) and sh:
                return sh
    return None


def _run_config_hash(run: StudyRun) -> str | None:
    if run.record is not None:
        return run.record.config_hash or None
    for ev in run.events:
        if ev.event == "run_started":
            ch = ev.data.get("config_hash")
            if isinstance(ch, str) and ch:
                return ch
    return None


def complete_pairs(runs: Sequence[StudyRun]) -> list[tuple[StudyRun, StudyRun]]:
    """Return `(without, with)` of the same try when both count and share a non-null `source_hash`."""
    grouped: dict[tuple[int, str, int, int], dict[str, StudyRun]] = defaultdict(dict)
    for run in runs:
        slot = (run.key.pass_no, run.key.pair, run.key.post_id, run.key.pair_try)
        grouped[slot][run.key.arm] = run

    pairs: list[tuple[StudyRun, StudyRun]] = []
    for slot in sorted(grouped.keys()):
        arms = grouped[slot]
        without_run = arms.get("without")
        with_run = arms.get("with")
        if without_run is None or with_run is None:
            continue
        if not (without_run.counts and with_run.counts):
            continue
        sh_without = _run_source_hash(without_run)
        sh_with = _run_source_hash(with_run)
        if sh_without is None or sh_without != sh_with:
            continue
        pairs.append((without_run, with_run))
    return pairs


def wilson_interval(events: int, runs: int) -> tuple[float, float]:
    """Compute the 95% Wilson score interval `(low, high)` for `events` out of `runs`.

    Raises `ValueError` if `runs < 1` or `events` is outside `[0, runs]`.
    """
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")
    if events < 0 or events > runs:
        raise ValueError(f"events must be between 0 and {runs}, got {events}")
    p = events / runs
    z2 = _WILSON_Z * _WILSON_Z
    denom = 1.0 + z2 / runs
    center = (p + z2 / (2.0 * runs)) / denom
    half = _WILSON_Z * math.sqrt((p * (1.0 - p)) / runs + z2 / (4.0 * runs * runs)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _fmt_rate_wilson(events: int, runs: int) -> str:
    if runs < 1:
        return "-"
    lo, hi = wilson_interval(events, runs)
    return (
        f"{events}/{runs} ({100.0 * events / runs:.1f}%, "
        f"95% Wilson {lo:.4f}..{hi:.4f} at best, if runs were independent)"
    )


def _run_started_dt(run: StudyRun) -> datetime | None:
    for candidate in (
        run.result.get("started_at") if run.result is not None else None,
        run.record.started_at if run.record is not None else None,
    ):
        if isinstance(candidate, str):
            try:
                dt = parse_utc_datetime(candidate)
            except ValueError:
                dt = None
            if dt is not None:
                return dt
    for ev in run.events:
        if ev.event == "run_started":
            try:
                dt = parse_utc_datetime(ev.at)
            except ValueError:
                dt = None
            if dt is not None:
                return dt
    return None


def _run_minutes(run: StudyRun) -> float | None:
    pairs: list[tuple[Any, Any]] = []
    if run.result is not None:
        pairs.append((run.result.get("started_at"), run.result.get("finished_at")))
    if run.record is not None:
        pairs.append((run.record.started_at, run.record.finished_at))
    for raw_start, raw_end in pairs:
        if isinstance(raw_start, str) and isinstance(raw_end, str):
            try:
                t0 = parse_utc_datetime(raw_start)
                t1 = parse_utc_datetime(raw_end)
            except ValueError:
                continue
            if t0 is not None and t1 is not None and t1 >= t0:
                return (t1 - t0).total_seconds() / 60.0
    return None


def _run_completion_tokens(run: StudyRun) -> int | None:
    calls = real_calls(run.record)
    vals = [
        c.completion_tokens
        for c in calls
        if isinstance(c.completion_tokens, int) and not isinstance(c.completion_tokens, bool)
    ]
    return sum(vals) if vals else None


def error_preview(run: StudyRun) -> str:
    """Return a single-line error preview (at most 160 chars) for `run`.

    Prefers the non-empty `error` field of the last `agent_finished` event over
    the generic wrapper in `record.error`, collapsing whitespace.
    """
    err = ""
    finished = [ev for ev in run.events if ev.event == "agent_finished"]
    if finished:
        raw_ev_err = finished[-1].data.get("error")
        if raw_ev_err is not None and str(raw_ev_err).strip():
            err = str(raw_ev_err)
    if not err and run.record is not None and run.record.error:
        err = run.record.error
    return " ".join(err.split())[:_MAX_ERROR_PREVIEW_CHARS]


def _step_models_for_run(run: StudyRun) -> list[tuple[LogEvent, str]]:
    """Pair each `agent_step` event in `run` with its answering model, or `'unknown'`.

    Groups steps by try (each `agent_finished` ends a try) and matches
    non-`ask_timeout` steps against `ok` LLM calls of that try in order.
    """
    tries_steps: list[list[LogEvent]] = []
    cur: list[LogEvent] = []
    for ev in run.events:
        if ev.event == "agent_step":
            cur.append(ev)
        elif ev.event == "agent_finished":
            tries_steps.append(cur)
            cur = []
    if cur:
        tries_steps.append(cur)

    ok_calls_by_try: dict[int, list[LlmCall]] = defaultdict(list)
    for call in real_calls(run.record):
        if call.outcome == "ok":
            m_try = (
                call.member_try
                if isinstance(call.member_try, int) and not isinstance(call.member_try, bool)
                else 1
            )
            ok_calls_by_try[m_try].append(call)

    paired: list[tuple[LogEvent, str]] = []
    for try_idx, step_list in enumerate(tries_steps, start=1):
        non_timeout = [s for s in step_list if s.data.get("status") != "ask_timeout"]
        ok_calls = ok_calls_by_try.get(try_idx, [])
        can_match = len(non_timeout) == len(ok_calls) and len(ok_calls) > 0
        call_iter = iter(ok_calls)
        for step_ev in step_list:
            if step_ev.data.get("status") == "ask_timeout":
                paired.append((step_ev, "unknown"))
            elif can_match:
                paired.append((step_ev, next(call_iter).model))
            else:
                paired.append((step_ev, "unknown"))
    return paired


def _estimate_verdict(
    *,
    eligible: int,
    counting: int,
    distinct_questions: int,
    has_num_or_mc: bool,
) -> str:
    if eligible < 10 or distinct_questions < 4 or not has_num_or_mc:
        return "not enough yet"
    share = counting / eligible
    if share >= 0.8:
        return "filled in often enough for now"
    if share < 0.5:
        return "change the text or drop the option"
    if eligible <= 19:
        return "collect 10 more"
    return "undecided: the owner decides"


def _fmt_stats_triple(values: Sequence[float], *, decimals: int = 1) -> str:
    if not values:
        return "-"
    med = statistics.median(values)
    mean = statistics.mean(values)
    mx = max(values)
    return f"median {med:.{decimals}f}, mean {mean:.{decimals}f}, max {mx:.{decimals}f}"


def _format_breakoffs(label: str, arm_runs: Sequence[StudyRun]) -> list[str]:
    counted = [r for r in arm_runs if r.counts]
    n = len(counted)
    broke = sum(1 for r in counted if r.outcome in ("failed", "early", "kept"))
    no_fc = sum(1 for r in counted if r.outcome == "failed")
    lines = [
        f"  {label} (all counted={n}):",
        f"    broke off: {_fmt_rate_wilson(broke, n)}",
        f"    no forecast at all: {_fmt_rate_wilson(no_fc, n)}",
    ]
    if any(r.quota_hit for r in counted):
        no_qh = [r for r in counted if not r.quota_hit]
        nq = len(no_qh)
        b_nq = sum(1 for r in no_qh if r.outcome in ("failed", "early", "kept"))
        f_nq = sum(1 for r in no_qh if r.outcome == "failed")
        lines.append(f"  {label} (without quota_hit, counted={nq}):")
        lines.append(f"    broke off: {_fmt_rate_wilson(b_nq, nq)}")
        lines.append(f"    no forecast at all: {_fmt_rate_wilson(f_nq, nq)}")
    uncounted = [r for r in arm_runs if not r.counts]
    if uncounted:
        desc = ", ".join(f"{r.key.folder()} ({r.outcome})" for r in uncounted)
        lines.append(f"    not counted: {desc}")
    return lines


def _sum_agent_finished_int(events: Sequence[LogEvent], field: str) -> int:
    total = 0
    for ev in events:
        if ev.event == "agent_finished":
            val = ev.data.get(field)
            if isinstance(val, int) and not isinstance(val, bool):
                total += val
    return total


def _group_report_blocks(
    runs: Sequence[StudyRun],
) -> list[tuple[tuple[str, str | None, str | None, str | None], list[StudyRun]]]:
    """Group runs by `(pair, source_hash, config_hash_without, config_hash_with)`.

    First splits by `(pair, source_hash)` (attaching hashless uncounted runs when a
    pair has a single known `source_hash`), then splits further by each try's
    `(config_hash_without, config_hash_with)` if a pair used more than one config.
    """
    by_pair_sh: dict[tuple[str, str | None], list[StudyRun]] = defaultdict(list)
    pair_hashes: dict[str, list[str]] = defaultdict(list)
    for run in runs:
        sh = _run_source_hash(run)
        if sh is not None and sh not in pair_hashes[run.key.pair]:
            pair_hashes[run.key.pair].append(sh)

    for run in runs:
        sh = _run_source_hash(run)
        if sh is None and len(pair_hashes[run.key.pair]) == 1:
            sh = pair_hashes[run.key.pair][0]
        by_pair_sh[(run.key.pair, sh)].append(run)

    result: list[tuple[tuple[str, str | None, str | None, str | None], list[StudyRun]]] = []
    for (pair_name, sh), grp in sorted(
        by_pair_sh.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")
    ):
        wo_chs = sorted(
            {ch for r in grp if r.key.arm == "without" and (ch := _run_config_hash(r)) is not None}
        )
        wi_chs = sorted(
            {ch for r in grp if r.key.arm == "with" and (ch := _run_config_hash(r)) is not None}
        )
        if len(wo_chs) <= 1 and len(wi_chs) <= 1:
            result.append(
                (
                    (pair_name, sh, wo_chs[0] if wo_chs else None, wi_chs[0] if wi_chs else None),
                    grp,
                )
            )
            continue

        # Multiple configs within the same (pair, source_hash): group per try's config pair.
        tries: dict[tuple[int, int, int], list[StudyRun]] = defaultdict(list)
        for r in grp:
            tries[(r.key.pass_no, r.key.post_id, r.key.pair_try)].append(r)

        full_configs: set[tuple[str, str]] = set()
        try_cfg: dict[tuple[int, int, int], tuple[str | None, str | None]] = {}
        for tkey, truns in tries.items():
            c_wo = next(
                (ch for r in truns if r.key.arm == "without" and (ch := _run_config_hash(r))),
                None,
            )
            c_wi = next(
                (ch for r in truns if r.key.arm == "with" and (ch := _run_config_hash(r))),
                None,
            )
            try_cfg[tkey] = (c_wo, c_wi)
            if c_wo is not None and c_wi is not None:
                full_configs.add((c_wo, c_wi))

        sub_blocks: dict[tuple[str | None, str | None], list[StudyRun]] = defaultdict(list)
        for tkey, truns in tries.items():
            c_wo, c_wi = try_cfg[tkey]
            if c_wo is None and c_wi is not None:
                matches = [fc for fc in full_configs if fc[1] == c_wi]
                if len(matches) == 1:
                    c_wo, c_wi = matches[0]
            elif c_wi is None and c_wo is not None:
                matches = [fc for fc in full_configs if fc[0] == c_wo]
                if len(matches) == 1:
                    c_wo, c_wi = matches[0]
            sub_blocks[(c_wo, c_wi)].extend(truns)

        for (c_wo, c_wi), sruns in sorted(
            sub_blocks.items(), key=lambda kv: (kv[0][0] or "", kv[0][1] or "")
        ):
            result.append(((pair_name, sh, c_wo, c_wi), sruns))

    return result


def agent_report(runs: Sequence[StudyRun]) -> str:
    """Format the operational report across all loaded `StudyRun` objects."""
    if not runs:
        return "No dry runs found."

    sections: list[str] = []
    for (pair_name, sh, ch_wo, ch_wi), block_runs in _group_report_blocks(runs):
        wo_runs = [r for r in block_runs if r.key.arm == "without"]
        wi_runs = [r for r in block_runs if r.key.arm == "with"]
        lines: list[str] = [
            f"=== Pair: {pair_name} | source_hash={sh or 'unknown'} | "
            f"config_hash without={ch_wo or 'none'} with={ch_wi or 'none'} ===",
            "",
            "Break-offs:",
        ]
        lines.extend(_format_breakoffs("without", wo_runs))
        lines.extend(_format_breakoffs("with", wi_runs))

        # Why
        broke_runs = [
            r for r in block_runs if r.counts and r.outcome in ("failed", "early", "kept")
        ]
        lines.append("")
        lines.append("Why:")
        if not broke_runs:
            lines.append("  none")
        else:
            for r in broke_runs:
                qtype = r.record.question_type if r.record is not None else "unknown"
                dt = _run_started_dt(r)
                utc_str = dt.strftime("%Y-%m-%dT%H:%M:%SZ") if dt is not None else "unknown"
                finished_evts = [ev for ev in r.events if ev.event == "agent_finished"]
                forced_by = (
                    finished_evts[-1].data.get("forced_by") if finished_evts else None
                ) or "none"
                total_steps = _sum_agent_finished_int(r.events, "steps")
                total_bad_replies = _sum_agent_finished_int(r.events, "bad_replies")
                call_counts = Counter(c.outcome for c in real_calls(r.record))
                calls_str = (
                    ", ".join(f"{k}={v}" for k, v in sorted(call_counts.items()))
                    if call_counts
                    else "none"
                )
                ask_to = sum(
                    1
                    for ev in r.events
                    if ev.event == "agent_step" and ev.data.get("status") == "ask_timeout"
                )
                err_prev = error_preview(r)
                line = (
                    f"  post={r.key.post_id} type={qtype} arm={r.key.arm} outcome={r.outcome} "
                    f"start={utc_str} forced_by={forced_by} steps={total_steps} "
                    f"bad_replies={total_bad_replies} calls=({calls_str}) "
                    f"ask_timeout={ask_to}"
                )
                if err_prev:
                    line += f" error={err_prev}"
                lines.append(line)

        # By type
        lines.append("")
        lines.append("By type (examples, not rates):")
        by_type: dict[str, list[StudyRun]] = defaultdict(list)
        for r in block_runs:
            if r.counts:
                qtype = r.record.question_type if r.record is not None else "unknown"
                by_type[qtype].append(r)
        if not by_type:
            lines.append("  none")
        else:
            for qtype in sorted(by_type):
                t_runs = by_type[qtype]
                q_cnt = len({r.key.post_id for r in t_runs})
                oc = Counter(r.outcome for r in t_runs)
                oc_str = ", ".join(f"{k}={v}" for k, v in sorted(oc.items()))
                lines.append(f"  {qtype} ({q_cnt} questions): {oc_str}")

        # Estimate (arm with)
        lines.append("")
        lines.append("Estimate (arm with):")
        eligible = 0
        counting = 0
        eligible_posts: set[int] = set()
        has_num_or_mc = False
        per_post: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        per_model: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in wi_runs:
            if not r.counts:
                continue
            qtype = r.record.question_type if r.record is not None else "unknown"
            for step_ev, step_model in _step_models_for_run(r):
                est = step_ev.data.get("estimate")
                if not isinstance(est, dict) or est.get("evidence") is not True:
                    continue
                eligible += 1
                eligible_posts.add(r.key.post_id)
                if qtype in _NUM_OR_MC_TYPES:
                    has_num_or_mc = True
                is_valid = est.get("status") == "valid"
                if is_valid:
                    counting += 1
                per_post[r.key.post_id][1] += 1
                per_model[step_model][1] += 1
                if is_valid:
                    per_post[r.key.post_id][0] += 1
                    per_model[step_model][0] += 1

        verdict = _estimate_verdict(
            eligible=eligible,
            counting=counting,
            distinct_questions=len(eligible_posts),
            has_num_or_mc=has_num_or_mc,
        )
        lines.append(f"  filled: {_fmt_rate_wilson(counting, eligible)}")
        lines.append(f"  verdict: {verdict}")
        if per_post:
            by_q_str = ", ".join(f"{pid}: {c}/{e}" for pid, (c, e) in sorted(per_post.items()))
            lines.append(f"  by question: {by_q_str}")
        if per_model:
            by_m_str = ", ".join(f"{m}: {c}/{e}" for m, (c, e) in sorted(per_model.items()))
            lines.append(f"  by model: {by_m_str}")

        # Cost per arm
        lines.append("")
        lines.append("Cost per arm:")
        for arm_label, arm_list in (("without", wo_runs), ("with", wi_runs)):
            counted_arm = [r for r in arm_list if r.counts]
            calls_vals = [float(len(real_calls(r.record))) for r in counted_arm]
            tok_vals = [
                float(t) for r in counted_arm if (t := _run_completion_tokens(r)) is not None
            ]
            min_vals = [m for r in counted_arm if (m := _run_minutes(r)) is not None]
            lines.append(
                f"  {arm_label}: calls [{_fmt_stats_triple(calls_vals)}]; "
                f"completion_tokens [{_fmt_stats_triple(tok_vals, decimals=0)}]; "
                f"minutes [{_fmt_stats_triple(min_vals)}]"
            )

        # Cost by pair
        lines.append("")
        lines.append("Cost by pair:")
        pairs = complete_pairs(block_runs)
        both_ans = [
            (wo, wi) for wo, wi in pairs if wo.outcome == "answered" and wi.outcome == "answered"
        ]
        only_wi_broke = sum(
            1 for wo, wi in pairs if wo.outcome == "answered" and wi.outcome != "answered"
        )
        only_wo_broke = sum(
            1 for wo, wi in pairs if wo.outcome != "answered" and wi.outcome == "answered"
        )
        both_broke = sum(
            1 for wo, wi in pairs if wo.outcome != "answered" and wi.outcome != "answered"
        )
        lines.append(
            f"  complete pairs={len(pairs)}: both_answered={len(both_ans)}, "
            f"only_with_broke={only_wi_broke}, only_without_broke={only_wo_broke}, "
            f"both_broke={both_broke}"
        )

        min_ratios: list[float] = []
        tok_ratios: list[float] = []
        for wo, wi in both_ans:
            m_wo, m_wi = _run_minutes(wo), _run_minutes(wi)
            if m_wo is not None and m_wi is not None and m_wo > 0.0:
                min_ratios.append(m_wi / m_wo)
            t_wo, t_wi = _run_completion_tokens(wo), _run_completion_tokens(wi)
            if t_wo is not None and t_wi is not None and t_wo > 0:
                tok_ratios.append(t_wi / t_wo)

        if min_ratios:
            med_min = statistics.median(min_ratios)
            above_min = sum(1 for x in min_ratios if x > 1.0)
            lines.append(
                f"  minutes ratio (with/without): median {med_min:.2f}, above 1 in {above_min}/{len(min_ratios)}"
            )
        else:
            med_min = None
            lines.append("  minutes ratio (with/without): -")

        if tok_ratios:
            med_tok = statistics.median(tok_ratios)
            above_tok = sum(1 for x in tok_ratios if x > 1.0)
            lines.append(
                f"  completion_tokens ratio (with/without): median {med_tok:.2f}, above 1 in {above_tok}/{len(tok_ratios)}"
            )
        else:
            lines.append("  completion_tokens ratio (with/without): -")

        if len(both_ans) < 5:
            cost_verdict = "not enough yet"
        elif (med_min is not None and med_min > 1.25) or (only_wi_broke - only_wo_broke >= 2):
            cost_verdict = "visibly higher"
        else:
            cost_verdict = "not visibly higher"
        lines.append(f"  cost verdict: {cost_verdict}")

        sections.append("\n".join(lines))

    # Footer lines
    all_posts = sorted({r.key.post_id for r in runs if r.counts})
    utc_hours = sorted({dt.hour for r in runs if (dt := _run_started_dt(r)) is not None})
    hours_str = ", ".join(f"{h:02d}:00" for h in utc_hours) if utc_hours else "none"
    total_unreadable = sum(r.unreadable_lines for r in runs)

    footer = [
        f"Different questions: {len(all_posts)}",
        f"UTC hours with a run: {hours_str}",
        "Do not compare Nemotron with Gemma: they ran at different hours.",
        "This says nothing about the quality of the forecasts.",
    ]
    if total_unreadable > 0:
        footer.append(f"Unreadable log lines: {total_unreadable}")

    return "\n\n".join([*sections, "\n".join(footer)])
