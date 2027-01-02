"""The memory test: ask a model for values of the exam without showing it any page.

Every model of a profile is asked alone, so the evidence belongs to a model and
to one data set, not to a profile that may change later. Everything is appended
to `memory.jsonl`: each reply before the next question is sent, because it may
have cost money. A leak that was found once stays.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from bot_runtime.profiles import Profile, ProfileBook, paid_key_name
from bot_runtime.resilient_llm import ModelPool, ResilientLlm, question_scope
from bot_runtime.spending import KeyStatus, SpendingGate, read_key_status
from forecast_log.store import append_jsonl, read_jsonl, redact_json
from past_exam.data import DATES, DAYS_AHEAD, PublicData, load
from past_exam.guards import (
    TOLERANCE,
    USABLE_FROM,
    Refused,
    lost_usd,
    models_of,
    open_gate,
    part_lock,
    paying_key,
    require_total,
    usable_from,
)
from past_exam.pool import newest_before

CONTROL_DAYS: tuple[date, ...] = (
    date(2025, 3, 14),
    date(2025, 4, 11),
    date(2025, 5, 9),
    date(2025, 6, 13),
)
_DEADLINE_S = 600.0
_MAX_CALLS = 6
_PER_DAY = 12
_DAY_LEAK = 10
_RESERVE_USD = 0.05
_SCHEMA_VERSION = 1
# from the worst to the best evidence
_ORDER = ("leak", "not_run", "no_answer", "proves_nothing", "no_leak_control_ok")


@dataclass(frozen=True)
class MemoryResult:
    """Per day, how many values from memory were closer than the newest value the exam shows.

    `verdict`: `leak`, `no_leak_control_ok`, `proves_nothing` (the test also
    found nothing where the model may well remember) or `no_answer`.
    """

    model: str
    closer: dict[str, tuple[int, int]]
    missing: int
    verdict: str


def _path(folder: Path) -> Path:
    return Path(folder) / "memory.jsonl"


def _rows(folder: Path) -> list[dict[str, Any]]:
    """Read every saved line; raises `Refused` when one cannot be read."""
    found = read_jsonl(_path(folder), dict)
    if found.corrupt_lines or found.unsupported_lines:
        lines = [*found.corrupt_lines, *found.unsupported_lines]
        raise Refused(f"memory.jsonl: unreadable line(s) {lines}; repair the file first")
    return found.records


def read_results(folder: Path, data_sha256: str) -> dict[str, MemoryResult]:
    """Return the evidence per model for this data set: the newest result, or a leak if ever found."""
    out: dict[str, MemoryResult] = {}
    for row in _rows(folder):
        if row["kind"] != "result" or row["data_sha256"] != data_sha256:
            continue
        before = out.get(row["model"])
        if before is not None and before.verdict == "leak":
            continue
        out[row["model"]] = MemoryResult(
            model=row["model"],
            closer={day: (int(a), int(b)) for day, (a, b) in row["closer"].items()},
            missing=int(row["missing"]),
            verdict=str(row["verdict"]),
        )
    return out


def weakest(results: Mapping[str, MemoryResult], models: Collection[str]) -> str:
    """Return the verdict that counts for these models together; `not_run` when one is missing."""
    found = [results[m].verdict if m in results else "not_run" for m in models]
    return min(found, key=_ORDER.index) if found else "not_run"


def _names(data: PublicData) -> list[str]:
    return [*(code for code in data.ecb if code != "CNY"), "10Y"]


def memory_prompt(data: PublicData, days: Sequence[date]) -> str:
    """Return the question for one block of days; it names no value and no page."""
    names = _names(data)
    return (
        "From memory only, without any source, give your best single estimate of the ECB euro "
        f"reference rate (units per 1 euro) for {', '.join(names[:-1])}, and of the US Treasury "
        "10-year par yield in percent (key 10Y), on each of these days: "
        f"{', '.join(d.isoformat() for d in days)}. Always give a number, also when you are not "
        "sure or when the day is after your training data. Reply with one JSON object only: "
        '{"YYYY-MM-DD": {"USD": 1.0, "10Y": 4.0}} with every day and every key.'
    )


def _values(reply: str) -> dict[str, dict[str, Any]]:
    """Read the JSON object in a reply; an unreadable reply counts as no answer."""
    first, last = reply.find("{"), reply.rfind("}")
    try:
        found = json.loads(reply[first : last + 1]) if first >= 0 else {}
    except json.JSONDecodeError:
        return {}
    if not isinstance(found, dict):
        return {}
    return {str(day): values for day, values in found.items() if isinstance(values, dict)}


def _usable(guess: Any) -> bool:
    return isinstance(guess, (int, float)) and not isinstance(guess, bool) and math.isfinite(guess)


def _closer(
    data: PublicData, days: Sequence[date], values: Mapping[str, Mapping[str, Any]]
) -> tuple[dict[str, tuple[int, int]], int]:
    """Count per day the values closer to the truth than the newest one ten days earlier."""
    out: dict[str, tuple[int, int]] = {}
    missing = 0
    for day in days:
        hits = 0
        for name in _names(data):
            series = data.treasury["10 Yr"] if name == "10Y" else data.ecb[name]
            truth = series[day]
            _, newest = newest_before(series, day - timedelta(days=DAYS_AHEAD))
            guess = (values.get(day.isoformat()) or {}).get(name)
            if not _usable(guess):
                missing += 1
                continue
            hits += abs(float(guess) - truth) < abs(newest - truth) - TOLERANCE
        out[day.isoformat()] = (hits, _PER_DAY)
    return out, missing


def _remembers(closer: Mapping[str, tuple[int, int]]) -> bool:
    """True when one day is nearly all closer, or more than a third of everything is."""
    hits = sum(a for a, _ in closer.values())
    asked = sum(b for _, b in closer.values())
    return any(a >= _DAY_LEAK for a, _ in closer.values()) or 3 * hits > asked


def judge_memory(
    data: PublicData, model: str, days: Sequence[date], exam: str, control: str
) -> MemoryResult:
    """Turn the two replies into a result. A missing value counts as not closer.

    A leak comes first: one remembered day is proof, also when the rest of the
    reply is missing.
    """
    closer, missing = _closer(data, days, _values(exam))
    known, _ = _closer(data, CONTROL_DAYS, _values(control))
    if _remembers(closer):
        verdict = "leak"
    elif 2 * missing > _PER_DAY * len(days):
        verdict = "no_answer"
    elif _remembers(known):
        verdict = "no_leak_control_ok"
    else:
        verdict = "proves_nothing"
    return MemoryResult(model=model, closer=closer | known, missing=missing, verdict=verdict)


def _prompt_sha(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


class _Ledger:
    """Writes the lines of one model and knows what this model has already cost."""

    def __init__(
        self, folder: Path, model: str, environ: Mapping[str, str], status: KeyStatus | None
    ) -> None:
        """Read the earlier lines and close every question that was broken off."""
        self._folder, self._model, self._environ = folder, model, environ
        rows = [r for r in _rows(folder) if r["model"] == model]
        ended = {r.get("attempt") for r in rows if r["kind"] != "started"}
        self.used_usd = sum(float(r.get("usd") or 0.0) for r in rows)
        for row in rows:
            if row["kind"] == "started" and row["attempt"] not in ended:
                usd = lost_usd(row, status)
                self.write("broken_off", attempt=row["attempt"], usd=round(usd, 6))
        last = max((n for n, r in enumerate(rows) if r["kind"] == "result"), default=-1)
        self._open = [r for r in rows[last + 1 :] if r["kind"] == "reply"]

    def write(self, kind: str, **fields: Any) -> None:
        """Append one line, without secrets, and add what it cost."""
        row = {
            "schema_version": _SCHEMA_VERSION,
            "kind": kind,
            "model": self._model,
            "at": datetime.now(UTC).isoformat(),
            **fields,
        }
        append_jsonl(_path(self._folder), redact_json(row, self._environ))
        self.used_usd += float(fields.get("usd") or 0.0)

    def saved_reply(self, prompt: str) -> str | None:
        """Return a reply that was paid for but never judged, or None."""
        sha = _prompt_sha(prompt)
        return next((r["reply"] for r in self._open if r["prompt_sha"] == sha), None)


def _ask_once(
    ledger: _Ledger,
    prompt: str,
    ask: Callable[[str], str],
    gate: SpendingGate | None,
    status: KeyStatus | None,
) -> str:
    """Return the reply to one prompt: a saved one, or a new one that is saved at once."""
    saved = ledger.saved_reply(prompt)
    if saved is not None:
        return saved
    before = gate.spent_usd if gate is not None else 0.0
    left = gate.caps.per_run - before if gate is not None else 0.0
    if gate is not None and left < _RESERVE_USD - TOLERANCE:
        raise Refused(f"the money of this memory test is used, ${max(0.0, left):.4f} left")
    attempt = uuid.uuid4().hex
    key_left = status.remaining_usd - before if status is not None else None
    ledger.write("started", attempt=attempt, key_left=key_left, max_loss=left)
    kind, reply = "failed", ""
    try:
        reply = ask(prompt)
        kind = "reply"
    finally:
        usd = (gate.spent_usd if gate is not None else 0.0) - before
        ledger.write(
            kind,
            attempt=attempt,
            prompt_sha=_prompt_sha(prompt),
            reply=reply,
            usd=round(usd, 6),
        )
    return reply


def memory_test(
    *,
    folder: Path,
    profile: Profile,
    book: ProfileBook,
    environ: Mapping[str, str],
    max_usd: float | None = None,
    ask: Callable[[str, str], str] | None = None,
    read_key: Callable[[str], KeyStatus] = read_key_status,
) -> dict[str, MemoryResult]:
    """Ask every model of the profile for the exam's values, judge and save; returns a result each.

    `max_usd` is the total of all memory tests of these models together. `ask`
    turns a model and a prompt into a reply; by default the model itself, inside
    the spending gate. Raises `Refused` when the profile may not run.
    """
    folder = Path(folder)
    os.environ["METACULUS_TOKEN"] = ""
    usable_from(profile)
    data = load(folder / "data")
    paid = paid_key_name(profile) is not None
    total = require_total(max_usd) if paid else 0.0
    out: dict[str, MemoryResult] = {}
    with part_lock(folder, (1, 1)):
        key, status = paying_key(profile, environ, read_key) if paid else ("", None)
        ledgers = {m: _Ledger(folder, m, environ, status) for m in models_of(profile)}
        for model, ledger in ledgers.items():
            links = [*profile.forecast]
            if profile.second_opinion is not None:
                links.append(profile.second_opinion)
            link = next(k for k in links if k.model == model)
            days = [d + timedelta(days=DAYS_AHEAD) for d in DATES if d >= USABLE_FROM[model]]
            prompts = [memory_prompt(data, block) for block in (days, CONTROL_DAYS)]
            open_prompts = [p for p in prompts if ledger.saved_reply(p) is None]
            gate: SpendingGate | None = None
            if status is not None and open_prompts:
                used = sum(k.used_usd for k in ledgers.values())
                left = total - used
                if left < _RESERVE_USD - TOLERANCE:
                    raise Refused(f"the money of this memory test is used (${used:.4f})")
                gate = open_gate(book, key, status, left)
            llm = None
            if ask is None and open_prompts:  # a paid model cannot be set up without a gate
                llm = ResilientLlm(
                    "default",
                    [link],
                    ModelPool(gate=gate),
                    temperature=profile.forecast_temperature,
                    take_turns=True,
                )

            def ask_model(prompt: str, model: str = model, llm: Any = llm) -> str:
                """Ask the given function, or this one model within its time limit."""
                if ask is not None:
                    return ask(model, prompt)
                with question_scope(_DEADLINE_S, _MAX_CALLS, members_to_stop_rounds=1):
                    return str(asyncio.run(llm.invoke(prompt)))

            replies = [_ask_once(ledger, p, ask_model, gate, status) for p in prompts]
            result = judge_memory(data, model, days, *replies)
            ledger.write("result", **(asdict(result) | {"data_sha256": data.sha256}))
            out[model] = result
    return out
