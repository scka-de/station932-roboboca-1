"""Format saved `ForecastRecord` entries, terminal wrapping, and run totals.

Called by `run_bot._print_summary()` and `forecast_log.checks`, and exported
from `forecast_log`. Pure rendering over logged records: imports nothing from
`bot_runtime` or `agent`, never calls a model or the network, cleans terminal
control characters before redaction, and wraps lines only after redaction via
`fit_lines`.
"""

from __future__ import annotations

import math
import re
import textwrap
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from forecast_log.records import ForecastRecord

_DISPLAY_LEVELS: tuple[tuple[str, float], ...] = (
    ("P5", 0.05),
    ("P20", 0.20),
    ("P50", 0.50),
    ("P80", 0.80),
    ("P95", 0.95),
)
_SUBMIT_LABELS: dict[str, str] = {
    "dry_run": "dry run, not sent",
    "submitted": "SENT",
    "postponed": "NOT SENT, will be tried again",
    "withheld": "NOT SENT, low confidence",
    "failed": "SENDING FAILED, check on Metaculus",
    "not_attempted": "not sent",
}
_PREFIX_RE = re.compile(r"\s*(?:\| )?")
_CHECKS_ROW_COL = 17
_CHECKS_ROW_PREFIX_RE = re.compile(r"^  [^\s|]+(?: [^\s|]+)*  +$")
_SMALL_DISCRETE_MAX_OUTCOMES = 12
_MAX_BAR_LABEL_CHARS = 27
_MAX_ERROR_CHARS = 300


@dataclass(frozen=True)
class RunTotals:
    """Calls and money of one run, never mixing reported costs, estimates and upper bounds.

    `reserved_usd` is the most that paid calls without a cost report can have cost.
    """

    calls: int
    calls_not_ok: int
    assumed_free_calls: int
    reported_usd: float | None
    list_price_usd: float | None
    reserved_usd: float | None = None


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def clean_for_terminal(text: str) -> str:
    """Remove characters that could control the terminal; keep newlines and tabs.

    Drops every character in Unicode category `Cc` (except `\\n` and `\\t`) and
    every character in category `Cf` (invisible format and bidi controls).
    """
    out: list[str] = []
    for ch in text:
        if ch in ("\n", "\t"):
            out.append(ch)
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf"):
            continue
        out.append(ch)
    return "".join(out)


def _clean_inline(text: str) -> str:
    """Clean `text` for a single terminal line, turning newlines and tabs into spaces."""
    return clean_for_terminal(text).replace("\n", " ").replace("\t", " ")


def wrap_line(line: str, width: int) -> list[str]:
    """Break one line at spaces so that it fits `width`, repeating indentation and bar.

    Never cuts a word or URL. Lines that already fit or contain only spaces are
    returned unchanged. Continuations of lines starting at column 0 receive a
    two-space indent so wrapped titles or errors cannot imitate section headers.
    Labelled `CHECKS` rows (two spaces, a label, and at least two spaces filling
    the first 17 columns) align continuations at column 17 under the value.
    """
    if not line.strip() or len(line) <= width:
        return [line]

    if (
        len(line) > _CHECKS_ROW_COL
        and line[_CHECKS_ROW_COL] != " "
        and _CHECKS_ROW_PREFIX_RE.match(line[:_CHECKS_ROW_COL]) is not None
    ):
        prefix = line[:_CHECKS_ROW_COL]
        body = line[_CHECKS_ROW_COL:]
        cont_prefix = " " * _CHECKS_ROW_COL
    else:
        match = _PREFIX_RE.match(line)
        prefix = match.group(0) if match is not None else ""
        body = line[len(prefix) :]
        if not body:
            return [line]
        cont_prefix = prefix if prefix else "  "

    wrapped = textwrap.wrap(
        body,
        width=max(1, width),
        initial_indent=prefix,
        subsequent_indent=cont_prefix,
        break_long_words=False,
        break_on_hyphens=False,
        drop_whitespace=True,
        expand_tabs=False,
        replace_whitespace=False,
    )
    return wrapped if wrapped else [line]


def fit_lines(lines: Sequence[str], *, width: int, redact: Callable[[str], str]) -> list[str]:
    """Redact each line, then wrap it to `width`. The only place where text is wrapped."""
    out: list[str] = []
    for line in lines:
        redacted = redact(line)
        out.extend(wrap_line(redacted, width))
    return out


def _fmt_pct(prob: float) -> str:
    """Format a probability in [0, 1] as a non-negative percentage with one decimal."""
    pct = prob * 100.0
    if pct <= 0.0:
        pct = 0.0
    return f"{pct:.1f}%"


def _fmt_bar(prob: float) -> str:
    """Render a 20-cell probability bar using `int(p * 20 + 0.5)` block characters."""
    count = max(0, min(20, int(prob * 20.0 + 0.5)))
    return "█" * count


def _fmt_number(value: float, unit: str | None = None) -> str:
    """Format a numeric value with commas above 100,000 or 6 significant digits, plus unit."""
    v = 0.0 if value == 0.0 else float(value)
    text = f"{v:,.0f}" if abs(v) >= 100_000 else f"{v:.6g}"
    if unit:
        clean_unit = _clean_inline(unit).strip()
        if clean_unit:
            return f"{text} {clean_unit}"
    return text


def _fmt_date(ts: float) -> str:
    """Format a UTC POSIX timestamp as `YYYY-MM-DD`."""
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d")


def _submit_label(submit_status: str) -> str:
    cleaned = _clean_inline(str(submit_status))
    return _SUBMIT_LABELS.get(cleaned, cleaned)


def _format_bar_rows(rows: Sequence[tuple[str, float]]) -> list[str]:
    """Format `(label, probability)` rows with bars, or percentage-first if any label > 27 chars."""
    if not rows:
        return []
    if any(len(label) > _MAX_BAR_LABEL_CHARS for label, _ in rows):
        return [f"  {_fmt_pct(prob):>6}  {label}" for label, prob in rows]

    name_w = max(len(label) for label, _ in rows)
    out: list[str] = []
    for label, prob in rows:
        bar = _fmt_bar(prob)
        base = f"  {label:<{name_w}}  {_fmt_pct(prob):>6}"
        out.append(f"{base}  {bar}" if bar else base)
    return out


def _x_to_value(x: float, lo: float, hi: float, zero_point: float | None) -> float:
    """Map a normalized CDF coordinate `x` in [0, 1] to the nominal value scale."""
    if zero_point is None:
        return lo + (hi - lo) * x
    ratio = (hi - zero_point) / (lo - zero_point)
    return lo + (hi - lo) * (ratio**x - 1.0) / (ratio - 1.0)


def _validate_cdf_inputs(
    payload: dict[str, Any], question: dict[str, Any]
) -> tuple[list[float], float, float, float | None] | None:
    """Validate `continuous_cdf` and question bounds; return `(cdf, lo, hi, zero_point)` or None."""
    raw_cdf = payload.get("continuous_cdf")
    if not isinstance(raw_cdf, list) or len(raw_cdf) < 2:
        return None
    cdf: list[float] = []
    for item in raw_cdf:
        if not _is_finite_number(item):
            return None
        val = float(item)
        if cdf and val < cdf[-1]:
            return None
        cdf.append(val)

    raw_lo = question.get("lower_bound")
    raw_hi = question.get("upper_bound")
    if not _is_finite_number(raw_lo) or not _is_finite_number(raw_hi):
        return None
    lo, hi = float(raw_lo), float(raw_hi)
    if lo >= hi:
        return None

    raw_zp = question.get("zero_point")
    zero_point: float | None = None
    if raw_zp is not None:
        if not _is_finite_number(raw_zp):
            return None
        zero_point = float(raw_zp)
        if zero_point >= lo:
            return None

    return cdf, lo, hi, zero_point


def _format_value(value: float, *, is_date: bool, unit: str | None) -> str:
    if is_date:
        return _fmt_date(value)
    return _fmt_number(value, unit)


def _cdf_quantile_text(
    cdf: list[float],
    level: float,
    *,
    lo: float,
    hi: float,
    zero_point: float | None,
    disp_lo: float,
    disp_hi: float,
    question_type: str,
    unit: str | None,
) -> str:
    """Compute one formatted percentile string from a validated CDF."""
    is_date = question_type == "date"
    below_word = "before" if is_date else "below"
    above_word = "after" if is_date else "above"
    n = len(cdf) - 1

    if cdf[0] >= level:
        return f"{below_word} {_format_value(disp_lo, is_date=is_date, unit=unit)}"
    if cdf[-1] < level:
        return f"{above_word} {_format_value(disp_hi, is_date=is_date, unit=unit)}"

    for i in range(1, n + 1):
        if cdf[i] >= level:
            if question_type == "discrete":
                x = (i - 0.5) / n
            else:
                x = (i - 1 + (level - cdf[i - 1]) / (cdf[i] - cdf[i - 1])) / n
            val = _x_to_value(x, lo, hi, zero_point)
            return _format_value(val, is_date=is_date, unit=unit)

    return f"{above_word} {_format_value(disp_hi, is_date=is_date, unit=unit)}"


def _extract_model_percentiles(
    record: ForecastRecord, *, is_date: bool, unit: str | None
) -> dict[str, str] | None:
    """Extract `{label: formatted_value}` from a 1-member record's saved percentiles, or None."""
    if record.members_configured != 1:
        return None
    raw_pcts: Any = None
    for member in record.members:
        if isinstance(member.value, dict) and isinstance(member.value.get("percentiles"), list):
            raw_pcts = member.value["percentiles"]
            break
    if not raw_pcts:
        return None

    out: dict[str, str] = {}
    try:
        for entry in raw_pcts:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                return None
            raw_level, raw_val = entry
            if not _is_finite_number(raw_level) or not _is_finite_number(raw_val):
                return None
            lv = float(raw_level)
            p_num = lv * 100.0 if 0.0 <= lv <= 1.0 else lv
            label = f"P{p_num:g}"
            out[label] = _format_value(float(raw_val), is_date=is_date, unit=unit)
    except (ValueError, OverflowError, OSError):
        return None

    return out if out else None


def _format_cdf_lines(
    record: ForecastRecord,
    payload: dict[str, Any],
    question: dict[str, Any],
    question_type: str,
    submit_label: str,
) -> list[str]:
    """Build the `FORECAST` table or small-discrete bars and `Outside the range` lines."""
    validated = _validate_cdf_inputs(payload, question)
    if validated is None:
        return ["FORECAST: could not be shown"]
    cdf, lo, hi, zero_point = validated

    is_date = question_type == "date"
    raw_unit = question.get("unit")
    unit = raw_unit if isinstance(raw_unit, str) and raw_unit.strip() else None

    disp_lo, disp_hi = lo, hi
    if question_type == "discrete":
        nom_lo = question.get("nominal_lower_bound")
        nom_hi = question.get("nominal_upper_bound")
        if _is_finite_number(nom_lo) and _is_finite_number(nom_hi):
            disp_lo, disp_hi = float(nom_lo), float(nom_hi)

    below_word = "before" if is_date else "below"
    above_word = "after" if is_date else "above"
    model_pcts = _extract_model_percentiles(record, is_date=is_date, unit=unit)

    try:
        n = len(cdf) - 1
        lines: list[str] = [f"FORECAST ({submit_label})"]
        lo_text = _format_value(disp_lo, is_date=is_date, unit=unit)
        hi_text = _format_value(disp_hi, is_date=is_date, unit=unit)
        outside = (
            f"  Outside the range: {_fmt_pct(cdf[0])} {below_word} {lo_text}, "
            f"{_fmt_pct(1.0 - cdf[-1])} {above_word} {hi_text}"
        )

        if question_type == "discrete" and n <= _SMALL_DISCRETE_MAX_OUTCOMES:
            bar_rows = [
                (
                    _fmt_number(_x_to_value((i + 0.5) / n, lo, hi, zero_point), unit),
                    cdf[i + 1] - cdf[i],
                )
                for i in range(n)
            ]
            lines.extend(_format_bar_rows(bar_rows))
            lines.append(outside)
            if model_pcts:
                parts = [f"{k} {v}" for k, v in model_pcts.items()]
                lines.append("  Model said: " + " | ".join(parts))
            return lines

        quantile_rows: list[tuple[str, str]] = [
            (
                label,
                _cdf_quantile_text(
                    cdf,
                    level,
                    lo=lo,
                    hi=hi,
                    zero_point=zero_point,
                    disp_lo=disp_lo,
                    disp_hi=disp_hi,
                    question_type=question_type,
                    unit=unit,
                ),
            )
            for label, level in _DISPLAY_LEVELS
        ]
        if model_pcts:
            fc_w = max(len("Forecast"), *(len(v) for _, v in quantile_rows))
            lines.append(f"         {'Forecast':<{fc_w}}  Model said")
            for label, fc_val in quantile_rows:
                ms_val = model_pcts.get(label, "-")
                lines.append(f"  {label:<5}  {fc_val:<{fc_w}}  {ms_val}")
        else:
            for label, fc_val in quantile_rows:
                lines.append(f"  {label:<5}  {fc_val}")

        lines.append(outside)
        lines.append("  P20 means: 20% chance that the answer is lower (for a date, earlier).")
        return lines
    except (ValueError, OverflowError, OSError):
        return ["FORECAST: could not be shown"]


def _format_binary_members_line(record: ForecastRecord) -> str | None:
    """Format the indented `Members:` line for multi-member binary records, sorted by member index."""
    if record.question_type != "binary" or record.members_configured <= 1 or not record.members:
        return None
    ordered = sorted(
        record.members,
        key=lambda m: (m.member is None, m.member if m.member is not None else 0),
    )
    parts: list[str] = []
    for member in ordered:
        label = "?" if member.member is None else str(member.member)
        val = member.value.get("probability_yes") if isinstance(member.value, dict) else None
        val_text = _fmt_pct(float(val)) if _is_finite_number(val) else "none"
        parts.append(f"{label} {val_text}")
    return "  Members: " + " | ".join(parts)


def run_totals(records: Sequence[ForecastRecord]) -> RunTotals:
    """Add up calls and costs of the records of one run, never mixing reported costs with estimates.

    Counts only actual model attempts (`attempt >= 1`). Sums `cost_usd` of
    calls with `cost_source` in `("free", "reported", "not_charged")` into
    `reported_usd`, and of `"reserved"` calls, whose real cost is unknown, into
    `reserved_usd`.
    Records with no such call (and no other tracked cost source) contribute
    their `record.cost_usd` to `list_price_usd`.
    """
    calls = 0
    calls_not_ok = 0
    assumed_free_calls = 0
    reported_sum = 0.0
    has_reported = False
    reserved_sum = 0.0
    has_reserved = False
    list_price_sum = 0.0
    has_list_price = False

    for rec in records:
        rec_has_reported = False
        rec_has_other_cost = False
        if rec.llm_calls:
            for call in rec.llm_calls:
                if call.attempt < 1:
                    continue
                calls += 1
                if call.outcome != "ok":
                    calls_not_ok += 1
                if call.cost_source == "assumed_free":
                    assumed_free_calls += 1
                elif call.cost_source in ("free", "reported", "not_charged"):
                    if _is_finite_number(call.cost_usd):
                        reported_sum += float(call.cost_usd)
                        has_reported = True
                        rec_has_reported = True
                elif call.cost_source is not None:
                    rec_has_other_cost = True
                    if call.cost_source == "reserved" and _is_finite_number(call.cost_usd):
                        reserved_sum += float(call.cost_usd)
                        has_reserved = True

        if not rec_has_reported and not rec_has_other_cost and _is_finite_number(rec.cost_usd):
            list_price_sum += float(rec.cost_usd)
            has_list_price = True

    return RunTotals(
        calls=calls,
        calls_not_ok=calls_not_ok,
        assumed_free_calls=assumed_free_calls,
        reported_usd=reported_sum if has_reported else None,
        list_price_usd=list_price_sum if has_list_price else None,
        reserved_usd=reserved_sum if has_reserved else None,
    )


def describe_forecast(record: ForecastRecord) -> list[str]:
    """Return clean terminal lines with the question and the forecast that was, or would be, sent.

    Decides the forecast block from `record.payload` rather than `record.status`
    so a live forecast whose comment failed is still shown. Handles malformed
    payloads or bounds without raising.
    """
    question = record.question if isinstance(record.question, dict) else {}
    lines: list[str] = []

    raw_title = question.get("title")
    if isinstance(raw_title, str) and raw_title.strip():
        lines.append(_clean_inline(raw_title))
    else:
        lines.append(f"Question {record.question_id}")

    raw_url = question.get("page_url")
    if isinstance(raw_url, str) and raw_url.strip():
        lines.append(_clean_inline(raw_url))

    lines.append("")

    submit = _submit_label(record.submit_status)
    payload = record.payload

    if payload is None:
        if record.status == "ok":
            lines.append("FORECAST: not shown for this question type")
        else:
            lines.append("FORECAST: none")
    elif not isinstance(payload, dict):
        lines.append("FORECAST: could not be shown")
    elif record.question_type == "binary" or "probability_yes" in payload:
        prob = payload.get("probability_yes")
        if _is_finite_number(prob):
            lines.append(f"FORECAST ({submit})")
            lines.extend(_format_bar_rows([("Yes", float(prob))]))
        else:
            lines.append("FORECAST: could not be shown")
    elif record.question_type == "multiple_choice" or "probability_yes_per_category" in payload:
        raw_probs = payload.get("probability_yes_per_category")
        if (
            isinstance(raw_probs, dict)
            and raw_probs
            and all(isinstance(k, str) and _is_finite_number(v) for k, v in raw_probs.items())
        ):
            ordered = sorted(raw_probs.items(), key=lambda kv: -float(kv[1]))
            rows = [(_clean_inline(k), float(v)) for k, v in ordered]
            lines.append(f"FORECAST ({submit})")
            lines.extend(_format_bar_rows(rows))
        else:
            lines.append("FORECAST: could not be shown")
    elif record.question_type in ("numeric", "date", "discrete") or "continuous_cdf" in payload:
        lines.extend(_format_cdf_lines(record, payload, question, record.question_type, submit))
    else:
        lines.append("FORECAST: could not be shown")

    members_line = _format_binary_members_line(record)
    if members_line is not None:
        lines.append(members_line)

    if record.payload_problems:
        cleaned_problems = [_clean_inline(str(p)) for p in record.payload_problems]
        lines.append(
            "WARNING: Metaculus would refuse this forecast: " + "; ".join(cleaned_problems)
        )

    if record.error:
        lines.append(f"Error: {_clean_inline(str(record.error))[:_MAX_ERROR_CHARS]}")

    if record.submit_error:
        lines.append(f"Submit error: {_clean_inline(str(record.submit_error))[:_MAX_ERROR_CHARS]}")

    return lines


def describe_reasoning(record: ForecastRecord, load_text: Callable[[str], str]) -> list[str]:
    """Return clean lines with a single member's reasoning or saved text locations for multi-member runs.

    Prefixes every reasoning line with `  | ` so model text cannot imitate
    section headers. Labels text from a failed member in a failed run as
    `LAST REPLY OF THE MODEL (the run failed)`. Returns `['REASONING: not available']`
    when no reasoning text is present or `load_text` fails.
    """
    if record.members_configured == 1:
        chosen = None
        for member in record.members:
            if (
                member.status == "ok"
                and isinstance(member.reasoning_sha256, str)
                and member.reasoning_sha256
            ):
                chosen = member
                break
        if chosen is None:
            for member in record.members:
                if isinstance(member.reasoning_sha256, str) and member.reasoning_sha256:
                    chosen = member
                    break
        if chosen is None or not chosen.reasoning_sha256:
            return ["REASONING: not available"]
        try:
            raw = load_text(chosen.reasoning_sha256)
        except Exception:  # noqa: BLE001 - unreadable or missing reasoning falls back cleanly
            return ["REASONING: not available"]
        if not isinstance(raw, str):
            return ["REASONING: not available"]
        cleaned = clean_for_terminal(raw)
        if not cleaned.strip():
            return ["REASONING: not available"]
        header = (
            "LAST REPLY OF THE MODEL (the run failed)"
            if record.status != "ok" and chosen.status != "ok"
            else "REASONING"
        )
        return [header, *(f"  | {line}" for line in cleaned.splitlines())]

    ordered = sorted(
        record.members,
        key=lambda m: (m.member is None, m.member if m.member is not None else 0),
    )
    entries: list[str] = []
    for member in ordered:
        if isinstance(member.reasoning_sha256, str) and member.reasoning_sha256.strip():
            label = "?" if member.member is None else str(member.member)
            entries.append(f"member {label} {_clean_inline(member.reasoning_sha256.strip())}.txt")

    if not entries:
        return ["REASONING: not available"]

    return [
        f"REASONING: not shown for {record.members_configured} members. Saved in texts/:",
        "  " + ", ".join(entries),
    ]
