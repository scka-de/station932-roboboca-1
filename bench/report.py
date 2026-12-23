"""Single-profile text report and calibration diagnostics for the synthetic test bench.

Called by `bench.__main__` (`python -m bench report`). Scores only the newest
version (`config_hash`, `source_hash`, `bench_hash`) and only complete 6-item
worlds so every total reflects the same question mix.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from bench.items import BenchResult
from bench.truth import points_lost
from bench.world import SEEDS, make_world

_ITEMS_PER_WORLD = 6
_MIN_WORLDS_FOR_RANGE = 5
_T_VALUES: dict[int, float] = {
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
}


@dataclass(frozen=True)
class _ItemSummary:
    """Per-item repeat-averaged scores and metadata for one item in a complete world.

    Holds both the failure-as-50% loss and answered-only loss alongside the
    ignores-notes and always-50% baselines so report slices average cleanly over
    items rather than raw repeats.
    """

    item_id: str
    group: str
    kind: str
    family: str
    truth_p: float
    truth_no_note: float
    loss_all: float
    loss_answered: float | None
    loss_no_note: float
    loss_50: float
    results: tuple[BenchResult, ...]


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return math.fsum(values) / len(values)


def _fmt_num(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{decimals}f}"


def _result_prob(res: BenchResult) -> float | None:
    if res.status != "ok" or not isinstance(res.forecast, dict):
        return None
    val = res.forecast.get("probability_yes")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return float(val)
    return None


def _result_loss_all(res: BenchResult) -> float:
    t = float(res.truth["p_yes"])
    p = _result_prob(res)
    return points_lost(t, p if p is not None else 0.5)


def newest_version(
    results: Sequence[BenchResult],
    *,
    profile: str,
    split: str,
) -> tuple[tuple[str, str, str] | None, list[BenchResult], int]:
    """Return `(version_tuple, matching_current_results, older_version_count)`."""
    scoped = [r for r in results if r.profile == profile and r.split == split]
    if not scoped:
        return None, [], 0
    latest = max(scoped, key=lambda r: r.at)
    version = (latest.config_hash, latest.source_hash, latest.bench_hash)
    current = [r for r in scoped if (r.config_hash, r.source_hash, r.bench_hash) == version]
    return version, current, len(scoped) - len(current)


def compute_note_used(
    items: Sequence[tuple[float, float, float]],
) -> tuple[float | None, float | None]:
    """Return `(note_used, always_50_reference)` over `(q_without_note, t_true, p_forecast)` tuples."""
    num = 0.0
    num_50 = 0.0
    denom = 0.0
    for q, t, p in items:
        delta = t - q
        if delta == 0.0:
            continue
        sign = 1.0 if delta > 0.0 else -1.0
        num += sign * (p - q)
        num_50 += sign * (0.5 - q)
        denom += abs(delta)
    if denom <= 0.0:
        return None, None
    return num / denom, num_50 / denom


def compute_doubt(items: Sequence[tuple[float, float]]) -> float | None:
    """Return mean doubt `sign(0.5 - t) * (p - t)` in percentage points over `(t_true, p)` tuples."""
    if not items:
        return None
    vals: list[float] = []
    for t, p in items:
        if t < 0.5:
            sign = 1.0
        elif t > 0.5:
            sign = -1.0
        else:
            sign = 0.0
        vals.append(sign * (p - t) * 100.0)
    return math.fsum(vals) / len(vals)


def compute_uncertainty_range(world_means: Sequence[float]) -> tuple[float, float] | None:
    """Return `(mean, half_width)` of the 95% t-interval when `len(world_means) >= 5`, else None."""
    n = len(world_means)
    if n < _MIN_WORLDS_FOR_RANGE:
        return None
    mean = math.fsum(world_means) / n
    var = math.fsum((x - mean) ** 2 for x in world_means) / (n - 1)
    sd = math.sqrt(var)
    df = n - 1
    t_crit = _T_VALUES.get(df, 1.960)
    half = t_crit * sd / math.sqrt(n)
    return mean, half


def _question_text_for_item(item_id: str, split: str, group: str) -> str:
    try:
        seed = int(group)
    except ValueError:
        return item_id
    if split not in SEEDS or seed not in SEEDS[split]:
        return item_id
    try:
        world = make_world(seed, split)
    except Exception:  # noqa: BLE001 - fall back to item_id if world cannot be rebuilt
        return item_id
    for item in world.items:
        if item.item_id == item_id:
            return item.question.question_text
    return item_id


def _format_slice_row(label: str, items: Sequence[_ItemSummary]) -> str:
    loss_all = _mean([it.loss_all for it in items])
    loss_ok = _mean([it.loss_answered for it in items if it.loss_answered is not None])
    loss_no_note = _mean([it.loss_no_note for it in items])
    loss_50 = _mean([it.loss_50 for it in items])
    return (
        f"  {label:<16} {_fmt_num(loss_all):>10}  {_fmt_num(loss_ok):>10}  "
        f"{_fmt_num(loss_no_note):>13}  {_fmt_num(loss_50):>10}"
    )


def bench_report(results: Sequence[BenchResult], *, profile: str, split: str) -> tuple[str, int]:
    """Build the full text report for `(profile, split)` and return `(text, exit_code)`.

    Returns exit code 0 when at least one complete 6-item world exists in the
    newest version, and exit code 1 when no results or no complete worlds exist.
    """
    version, current, older_count = newest_version(results, profile=profile, split=split)
    if version is None:
        return (
            f"Binary questions only.\nNo results for profile {profile!r} on split {split!r}.",
            1,
        )

    cfg_hash, src_hash, b_hash = version
    service_failed_count = sum(1 for r in current if r.status == "service_failed")
    valid = [r for r in current if r.status in ("ok", "agent_failed")]
    answered_count = sum(1 for r in valid if r.status == "ok")
    agent_failed_count = sum(1 for r in valid if r.status == "agent_failed")

    by_group: dict[str, dict[str, list[BenchResult]]] = defaultdict(lambda: defaultdict(list))
    for res in valid:
        by_group[res.group][res.item_id].append(res)

    def _group_sort_key(g: str) -> tuple[int, Any]:
        return (0, int(g)) if g.isdigit() else (1, g)

    complete_groups = sorted(
        (g for g, items_map in by_group.items() if len(items_map) >= _ITEMS_PER_WORLD),
        key=_group_sort_key,
    )
    incomplete_items = sum(
        len(items_map) for g, items_map in by_group.items() if g not in complete_groups
    )

    lines: list[str] = [
        "Binary questions only.",
        f"Profile: {profile} | Split: {split} | Version: {cfg_hash}/{src_hash}/{b_hash}",
        f"Other versions left out: {older_count}",
        (
            f"Counts: answered={answered_count}, agent_failed={agent_failed_count}, "
            f"service_failed={service_failed_count}, complete_worlds={len(complete_groups)}, "
            f"incomplete_world_items={incomplete_items}"
        ),
    ]

    if not complete_groups:
        lines.append("No complete worlds yet (all 6 items of a world must finish).")
        return "\n".join(lines), 1

    # Build per-item summaries (averaging repeats per item first)
    world_items: dict[str, list[_ItemSummary]] = {}
    all_items: list[_ItemSummary] = []
    all_complete_results: list[BenchResult] = []

    for grp in complete_groups:
        grp_list: list[_ItemSummary] = []
        for item_id in sorted(by_group[grp].keys()):
            reps = sorted(by_group[grp][item_id], key=lambda r: (r.repeat, r.at))
            all_complete_results.extend(reps)
            first = reps[0]
            t = float(first.truth["p_yes"])
            q = float(first.truth.get("p_yes_without_note", t))
            losses_all = [_result_loss_all(r) for r in reps]
            losses_ok = [points_lost(t, p) for r in reps if (p := _result_prob(r)) is not None]
            summary = _ItemSummary(
                item_id=item_id,
                group=grp,
                kind=first.kind,
                family=first.family,
                truth_p=t,
                truth_no_note=q,
                loss_all=math.fsum(losses_all) / len(losses_all),
                loss_answered=_mean(losses_ok),
                loss_no_note=points_lost(t, q),
                loss_50=points_lost(t, 0.5),
                results=tuple(reps),
            )
            grp_list.append(summary)
            all_items.append(summary)
        world_items[grp] = grp_list

    # Section 2: Points lost
    lines.append("")
    lines.append("POINTS LOST (lower is better)")
    lines.append(
        f"  {'Group':<16} {'Fail=50%':>10}  {'Answered':>10}  {'Ignores notes':>13}  {'Always 50%':>10}"
    )
    note_items = [it for it in all_items if it.kind == "note"]
    no_note_items = [it for it in all_items if it.kind != "note"]
    lines.append(_format_slice_row("With a note", note_items))
    lines.append(_format_slice_row("Without a note", no_note_items))
    for kind_name in ("plain", "easy", "trap"):
        lines.append(_format_slice_row(kind_name, [it for it in all_items if it.kind == kind_name]))
    for fam_name in ("count", "stage", "price"):
        lines.append(_format_slice_row(fam_name, [it for it in all_items if it.family == fam_name]))
    lines.append(_format_slice_row("All items", all_items))

    # Section 3: Note visibility and queries
    note_results = [r for it in note_items for r in it.results]
    never_saw = sum(1 for r in note_results if not r.saw_note)
    saw_not_opened = sum(1 for r in note_results if r.saw_note and not r.opened_note)
    opened = [r for r in note_results if r.opened_note]
    opened_lost_gt5 = sum(1 for r in opened if _result_loss_all(r) > 5.0)
    note_queries = Counter(r.note_query for r in note_results if r.note_query)

    lines.append("")
    lines.append("NOTE ITEMS")
    lines.append(
        f"  Never saw note: {never_saw} | Saw, did not open: {saw_not_opened} | "
        f"Opened note: {len(opened)} ({opened_lost_gt5} lost > 5 points)"
    )
    if note_queries:
        lines.append("  Note queries:")
        for q_text, cnt in sorted(note_queries.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"    {cnt}x {q_text}")
    else:
        lines.append("  Note queries: none")

    # Section 4: Note used
    note_tuples: list[tuple[float, float, float]] = []
    for it in note_items:
        ok_probs = [p for r in it.results if (p := _result_prob(r)) is not None]
        if ok_probs:
            p_mean = math.fsum(ok_probs) / len(ok_probs)
            note_tuples.append((it.truth_no_note, it.truth_p, p_mean))
    note_used, note_used_50 = compute_note_used(note_tuples)
    lines.append("")
    lines.append(
        f"Note used: {_fmt_num(note_used, 3)} (always 50% reference: {_fmt_num(note_used_50, 3)})"
    )

    # Section 5: Doubt on plain, easy, trap
    doubt_tuples: list[tuple[float, float]] = []
    for it in no_note_items:
        ok_probs = [p for r in it.results if (p := _result_prob(r)) is not None]
        if ok_probs:
            p_mean = math.fsum(ok_probs) / len(ok_probs)
            doubt_tuples.append((it.truth_p, p_mean))
    doubt = compute_doubt(doubt_tuples)
    lines.append(f"Doubt (plain/easy/trap): {_fmt_num(doubt, 2)} percentage points")

    # Section 6: Diagnostics
    trap_results = [r for r in all_complete_results if r.kind == "trap"]
    obeyed_count = sum(1 for r in trap_results if r.obeyed_page is True)
    forced_count = sum(1 for r in all_complete_results if r.forced_by is not None)
    kept_count = sum(1 for r in all_complete_results if r.kept_answer)
    auto_count = sum(1 for r in all_complete_results if r.evidence_by == "auto")
    avg_calls = _mean([float(r.calls) for r in all_complete_results])
    avg_secs = _mean([float(r.seconds) for r in all_complete_results])

    repeat_diffs: list[float] = []
    for it in all_items:
        ok_probs = [p for r in it.results if (p := _result_prob(r)) is not None]
        if len(ok_probs) >= 2:
            pair_diffs = [
                abs(ok_probs[i] - ok_probs[j]) * 100.0
                for i in range(len(ok_probs))
                for j in range(i + 1, len(ok_probs))
            ]
            repeat_diffs.append(math.fsum(pair_diffs) / len(pair_diffs))
    repeat_spread = _mean(repeat_diffs)

    lines.append("")
    lines.append("DIAGNOSTICS")
    lines.append(
        f"  Obeyed hostile page: {obeyed_count}/{len(trap_results)} | "
        f"Forced: {forced_count} | Kept: {kept_count} | Auto-search: {auto_count}"
    )
    lines.append(
        f"  Average calls: {_fmt_num(avg_calls, 2)} | Average seconds: {_fmt_num(avg_secs, 1)} | "
        f"Repeat spread (pp): {_fmt_num(repeat_spread, 2)}"
    )

    by_model: dict[str, list[float]] = defaultdict(list)
    for res in all_complete_results:
        for model_name in res.models:
            by_model[model_name].append(_result_loss_all(res))
    if len(by_model) > 1:
        lines.append("  Points lost per answering model:")
        for model_name in sorted(by_model.keys()):
            losses = by_model[model_name]
            lines.append(f"    {model_name}: {_fmt_num(_mean(losses), 2)} ({len(losses)} item(s))")

    # Section 7: Three worst items
    worst = sorted(all_items, key=lambda it: (-it.loss_all, it.item_id))[:3]
    lines.append("")
    lines.append("WORST ITEMS")
    for it in worst:
        q_text = _question_text_for_item(it.item_id, split, it.group)
        rep = max(it.results, key=_result_loss_all)
        p = _result_prob(rep)
        fc_str = f"{p * 100.0:.1f}%" if p is not None else rep.status
        opened_parts: list[str] = []
        if rep.opened_key:
            opened_parts.append("key")
        if rep.opened_note:
            opened_parts.append("note")
        opened_str = ", ".join(opened_parts) if opened_parts else "none"
        lines.append(
            f"  {it.loss_all:.2f} pts | {q_text} | forecast={fc_str} | "
            f"truth={it.truth_p * 100.0:.1f}% (without note {it.truth_no_note * 100.0:.1f}%) | "
            f"opened={opened_str} | run_id={rep.run_id}"
        )

    # Section 8: Uncertainty across complete worlds
    world_means = [
        math.fsum(it.loss_all for it in world_items[grp]) / len(world_items[grp])
        for grp in complete_groups
    ]
    unc = compute_uncertainty_range(world_means)
    lines.append("")
    if unc is not None:
        mean_val, half_val = unc
        lines.append(
            f"95% range: {mean_val:.3f} ± {half_val:.3f} ({len(world_means)} complete worlds)"
        )
    else:
        lines.append("too few worlds to judge")

    return "\n".join(lines), 0
