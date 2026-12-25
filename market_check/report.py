"""Pure operational report comparing agent forecasts against the same-day FRED calculator yardstick.

Called by `market_check.__main__` (`python -m market_check report`). Selects
the newest code/config/check version of a profile, summarizes calculator usage
with a 95% Wilson interval, computes expected log-score cost (`points_lost`)
per use category, lists large moves and non-ok outcomes, and applies the
pre-registered 24-answer reading rules.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

from bench.truth import points_lost
from bot_runtime.profiles import ProfileError, load_profiles
from evaluation.agent_runs import wilson_interval
from evaluation.records import parse_utc_datetime
from market_check.questions import FRESHER_WEB_SERIES, CheckResult, Round
from run_bot import DEFAULT_PROFILES_PATH

_USE_ORDER: tuple[str, ...] = ("asked", "ranged", "read", "none")
_MIN_DECISION_ANSWERS = 24
_MIN_DISTANCE_ANSWERS = 10
_FAR_COST_POINTS = 5.0
_DISTANCE_LIMIT_POINTS = 3.0
_MISSING_WARN_RATIO = 0.20


def _parse_at(raw: str) -> datetime:
    try:
        dt = parse_utc_datetime(raw)
    except ValueError:
        dt = None
    return dt if dt is not None else datetime.min.replace(tzinfo=UTC)


def _profile_prompt_text(profile_name: str, profiles_path: Path = DEFAULT_PROFILES_PATH) -> str:
    """Return the guidance file (`agent/methods.toml` or `agent/playbook.md`) read by `profile_name`."""
    try:
        book = load_profiles(profiles_path)
    except (OSError, ProfileError):
        return "agent/playbook.md"
    prof = book.profiles.get(profile_name)
    if prof is not None and prof.method == "by_class":
        return "agent/methods.toml"
    return "agent/playbook.md"


def _newest_version(
    results: Sequence[CheckResult],
    *,
    profile: str,
) -> tuple[tuple[str, str, str] | None, list[CheckResult]]:
    """Return `((config_hash, source_hash, check_hash), matching_results)` for the latest `at`."""
    for_profile = [r for r in results if r.profile == profile]
    if not for_profile:
        return None, []
    latest = max(
        enumerate(for_profile),
        key=lambda pair: (_parse_at(pair[1].at), pair[0]),
    )[1]
    ver = (latest.config_hash, latest.source_hash, latest.check_hash)
    matching = [r for r in for_profile if (r.config_hash, r.source_hash, r.check_hash) == ver]
    return ver, matching


def _days_between(last_date_iso: str | None, at_iso: str) -> str:
    if not last_date_iso:
        return "?"
    try:
        ld = date.fromisoformat(last_date_iso)
        run_day = _parse_at(at_iso).date()
    except ValueError:
        return "?"
    return str((run_day - ld).days)


def check_report(
    rounds: Sequence[Round],
    results: Sequence[CheckResult],
    *,
    profile: str,
) -> str:
    """Text report for the newest version of `profile`: the one of its result with the latest `at`."""
    _ = rounds
    ver, ver_results = _newest_version(results, profile=profile)
    prompt_text = _profile_prompt_text(profile)

    if ver is None or not ver_results:
        return "\n".join(
            [
                f"=== Market check: {profile} ===",
                f"Text read by profile: {prompt_text}",
                "no answers",
            ]
        )

    cfg_hash, src_hash, chk_hash = ver
    round_nums = sorted({r.round_number for r in ver_results})
    ok_results = sorted(
        (
            r
            for r in ver_results
            if r.status == "ok" and r.yardstick is not None and r.answer is not None
        ),
        key=lambda r: _parse_at(r.at),
    )
    other_results = [r for r in ver_results if r.status != "ok"]

    lines: list[str] = [
        f"=== Market check: {profile} ===",
        f"Version: config={cfg_hash} source={src_hash} check={chk_hash}",
        f"Text read by profile: {prompt_text}",
        f"Rounds: {', '.join(str(n) for n in round_nums)} | ok answers: {len(ok_results)}",
        "",
        "Calculator use:",
    ]

    if not ok_results:
        lines.append("  no answers")
    else:
        use_counts = Counter(r.use or "none" for r in ok_results)
        used_n = use_counts["asked"] + use_counts["ranged"]
        n_ok = len(ok_results)
        lo, hi = wilson_interval(used_n, n_ok)
        counts_str = ", ".join(f"{u}={use_counts[u]}" for u in _USE_ORDER)
        lines.append(f"  {counts_str}")
        lines.append(
            f"  used (asked + ranged): {used_n}/{n_ok} "
            f"({100.0 * used_n / n_ok:.1f}%, 95% Wilson {lo:.4f}..{hi:.4f})"
        )

    lines.append("")
    lines.append("Cost of moving away (expected log-score points):")
    if not ok_results:
        lines.append("  no answers")
    else:
        all_costs = [points_lost(r.yardstick, r.answer) for r in ok_results]  # type: ignore[arg-type]
        all_abs = [abs(r.answer - r.yardstick) * 100.0 for r in ok_results]  # type: ignore[operator]
        lines.append(
            f"  all ok (n={len(ok_results)}): "
            f"mean cost={sum(all_costs) / len(all_costs):.4f} points, "
            f"mean |a - y|={sum(all_abs) / len(all_abs):.1f} points"
        )
        for u in _USE_ORDER:
            grp = [r for r in ok_results if (r.use or "none") == u]
            if not grp:
                lines.append(f"  {u}: no answers")
            else:
                g_costs = [points_lost(r.yardstick, r.answer) for r in grp]  # type: ignore[arg-type]
                g_abs = [abs(r.answer - r.yardstick) * 100.0 for r in grp]  # type: ignore[operator]
                lines.append(
                    f"  {u} (n={len(grp)}): "
                    f"mean cost={sum(g_costs) / len(g_costs):.4f} points, "
                    f"mean |a - y|={sum(g_abs) / len(g_abs):.1f} points"
                )

    lines.append("")
    lines.append("Answers costing more than 5 points:")
    far_rows: list[tuple[float, CheckResult]] = []
    for r in ok_results:
        assert r.yardstick is not None and r.answer is not None
        cost = points_lost(r.yardstick, r.answer)
        if cost > _FAR_COST_POINTS:
            far_rows.append((cost, r))
    if not far_rows:
        lines.append("  none")
    else:
        for cost, r in sorted(far_rows, key=lambda pair: -pair[0]):
            assert r.yardstick is not None and r.answer is not None
            days_str = _days_between(r.yardstick_last_date, r.at)
            lines.append(
                f"  {r.series_id} | aim={r.chance * 100.0:.0f}% | "
                f"y={r.yardstick * 100.0:.1f}% | a={r.answer * 100.0:.1f}% | "
                f"cost={cost:.2f} | use={r.use or 'none'} | "
                f"days_since_last={days_str} | run={r.run_id or '-'}"
            )

    lines.append("")
    lines.append("Other statuses:")
    if not other_results:
        lines.append("  none")
    else:
        by_series: dict[str, list[CheckResult]] = defaultdict(list)
        for r in other_results:
            by_series[r.series_id].append(r)
        for sid in sorted(by_series):
            for r in by_series[sid]:
                lines.append(
                    f"  {sid} (round {r.round_number}): {r.status} | "
                    f"run={r.run_id or '-'} | error={r.error or '-'}"
                )

    asked_pairs = {(r.round_number, r.series_id) for r in ver_results if r.status != "expired"}
    ok_pairs = {(r.round_number, r.series_id) for r in ok_results}
    missing_n = len(asked_pairs - ok_pairs)
    if asked_pairs and (missing_n / len(asked_pairs)) > _MISSING_WARN_RATIO:
        lines.append("  Many answers are missing; they may be different ones.")

    lines.append("")
    lines.append("Cost per question:")
    ran_results = [r for r in ver_results if r.run_id is not None]
    if not ran_results:
        lines.append("  no answers")
    else:
        mean_calls = sum(r.calls for r in ran_results) / len(ran_results)
        mean_min = sum(r.seconds for r in ran_results) / (60.0 * len(ran_results))
        lines.append(
            f"  n={len(ran_results)} runs: mean calls={mean_calls:.1f}, mean minutes={mean_min:.1f}"
        )

    lines.append("")
    lines.append("Reading:")
    if len(ok_results) < _MIN_DECISION_ANSWERS:
        lines.append(f"  {len(ok_results)} of {_MIN_DECISION_ANSWERS} answers")
    else:
        first24 = ok_results[:_MIN_DECISION_ANSWERS]
        used_24 = sum(1 for r in first24 if r.use in ("asked", "ranged"))
        lines.append(f"  First {_MIN_DECISION_ANSWERS} ok answers: {used_24} used")
        if used_24 <= 15:
            lines.append("  The agent does not use its calculator.")
        elif used_24 <= 19:
            lines.append("  Not clear whether it uses its calculator.")
        else:
            lines.append("  The agent uses its calculator.")
            dist_items = [
                r
                for r in first24
                if r.use in ("asked", "ranged") and r.series_id not in FRESHER_WEB_SERIES
            ]
            if len(dist_items) < _MIN_DISTANCE_ANSWERS:
                lines.append("  Too few answers for the distance.")
            else:
                costs = [
                    points_lost(r.yardstick, r.answer)  # type: ignore[arg-type]
                    for r in dist_items
                ]
                mean_all = sum(costs) / len(costs)
                trimmed = sorted(costs)[:-1]
                mean_without_max = sum(trimmed) / len(trimmed)
                if mean_all <= _DISTANCE_LIMIT_POINTS:
                    lines.append("  It stays near the result.")
                elif mean_without_max <= _DISTANCE_LIMIT_POINTS:
                    lines.append("  One answer decides the distance.")
                else:
                    lines.append("  It moves away from the result.")

    return "\n".join(lines)
