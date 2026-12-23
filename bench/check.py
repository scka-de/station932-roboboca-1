"""Offline self-test for the synthetic test bench (`python -m bench check`).

Verifies four invariants without calling any model or network:
1. All 40 practice and final worlds build and satisfy every search rule.
2. Monte Carlo draws from the generator's own functions match the exact
   posterior formulas overall and within every fifth of `p`.
3. A scripted reader running through the real `run_agent` loop and `Toolbox`
   on practice worlds 1..3 loses at most 2 points on average when it reads notes.
4. The same reader without notes loses at least 15 points on average.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import re
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from agent.limits import AgentLimits
from agent.loop import load_texts, run_agent
from agent.tools import build_toolbox
from bench.localweb import LocalWeb
from bench.truth import (
    count_probability,
    points_lost,
    price_probability,
    stage_probability,
)
from bench.world import (
    SEEDS,
    SOURCES_TEXT,
    WORLD_NOW,
    WORLD_TODAY,
    check_search_rules,
    draw_binomial,
    draw_poisson,
    make_world,
    natural_queries,
)

_AGENT_DIR = Path(__file__).resolve().parents[1] / "agent"
_CHECK_LIMITS = AgentLimits(
    max_steps=12,
    max_searches=4,
    max_pages=6,
    max_result_chars=4000,
    max_context_chars=36000,
)
_COUNT_DRAWS = 6000
_STAGE_DRAWS = 20000
_PRICE_DRAWS = 20000
_MAX_OVERALL_BIAS = 0.02
_MAX_BIN_BIAS = 0.10
_MAX_READER_LOSS = 2.0
_MIN_NO_NOTE_LOSS = 15.0

_Q_COUNT_RE = re.compile(
    r"Will at least (\d+) cargo ships call at the port of ([A-Za-z]+) from 1 March 2027"
)
_Q_STAGE_RE = re.compile(r"Will the ([A-Za-z]+) Assembly pass the Water Act by ")
_Q_PRICE_RE = re.compile(
    r"Will the ([A-Za-z]+) barley reference price be above (-?\d+) crowns on 29 March 2027"
)
_URL_RE = re.compile(r"https://[a-z0-9.-]+/[a-z0-9/_-]*")
_TABLE_INT_RE = re.compile(r"^\d+ [A-Za-z]+ 202[67] \| (\d+)$", re.MULTILINE)
_TABLE_FLOAT_RE = re.compile(r"^\d+ [A-Za-z]+ 202[67] \| (-?\d+\.\d+)$", re.MULTILINE)
_READINGS_NEEDED_RE = re.compile(r"Readings still needed: (\d+)\.")
_PLANNED_SITTINGS_RE = re.compile(r"Planned sittings before the summer: ([^.]+)\.")
_APPROVED_RE = re.compile(r"a reading was approved (\d+) times\.")
_SD_RE = re.compile(r"standard deviation ([0-9.]+) crowns")
_EXTRA_SHIPS_RE = re.compile(r"Exactly (\d+) (?:extra freight vessels|chartered freighters)", re.I)
_PRICE_STEP_RE = re.compile(r"Quotations (rise|fall) once by exactly ([0-9.]+) on that day\.")


def _poisson_tail(lam: float, at_least: int) -> float:
    if at_least <= 0:
        return 1.0
    if lam <= 0.0:
        return 0.0
    log_lam = math.log(lam)
    terms = [math.exp(-lam + k * log_lam - math.lgamma(k + 1)) for k in range(at_least)]
    return min(1.0, max(0.0, 1.0 - math.fsum(terms)))


def _binomial_tail(n: int, q: float, at_least: int) -> float:
    if at_least <= 0:
        return 1.0
    if at_least > n:
        return 0.0
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    terms = [math.comb(n, k) * (q**k) * ((1.0 - q) ** (n - k)) for k in range(at_least, n + 1)]
    return min(1.0, max(0.0, math.fsum(terms)))


def _check_calibration(pairs: list[tuple[float, float]]) -> tuple[bool, str]:
    mean_diff = math.fsum(p - y for p, y in pairs) / len(pairs)
    if abs(mean_diff) > _MAX_OVERALL_BIAS:
        return False, f"overall mean(p - y) = {mean_diff:+.4f} exceeds {_MAX_OVERALL_BIAS}"
    bins: list[list[float]] = [[] for _ in range(5)]
    for p, y in pairs:
        idx = min(4, int(p * 5.0))
        bins[idx].append(p - y)
    for idx, diffs in enumerate(bins):
        if not diffs:
            return False, f"fifth {idx + 1} has no samples"
        bin_diff = math.fsum(diffs) / len(diffs)
        if abs(bin_diff) > _MAX_BIN_BIAS:
            return False, f"fifth {idx + 1} mean(p - y) = {bin_diff:+.4f} exceeds {_MAX_BIN_BIAS}"
    return True, f"mean(p - y)={mean_diff:+.4f}"


def _step_2_calibration() -> tuple[bool, str]:
    rng = random.Random(7)

    count_pairs: list[tuple[float, float]] = []
    while len(count_pairs) < _COUNT_DRAWS:
        lam = rng.gammavariate(4.0, 5.0)
        total = sum(draw_poisson(rng, lam) for _ in range(12))
        if total < 72:
            continue
        threshold = max(1, round((total / 3.0) * rng.uniform(0.6, 1.5)))
        future = sum(draw_poisson(rng, lam) for _ in range(4))
        p = count_probability(total, 12, 4, 0, threshold)
        count_pairs.append((p, 1.0 if future >= threshold else 0.0))

    stage_pairs: list[tuple[float, float]] = []
    for _ in range(_STAGE_DRAWS):
        q = rng.betavariate(3.0, 2.0)
        approved = draw_binomial(rng, 40, q)
        needed = rng.choice((1, 2, 3))
        planned = rng.choice((3, 4, 5))
        future = draw_binomial(rng, planned, q)
        p = stage_probability(approved, 40, planned, needed)
        stage_pairs.append((p, 1.0 if future >= needed else 0.0))

    price_pairs: list[tuple[float, float]] = []
    for _ in range(_PRICE_DRAWS):
        sd = round(rng.uniform(1.5, 4.0), 1)
        last = round(100.0 + rng.uniform(-10.0, 10.0), 1)
        threshold = round(last + rng.uniform(-2.6, 2.6) * 2.0 * sd)
        future = last
        for _ in range(4):
            future = round(future + rng.gauss(0.0, sd), 1)
        p = price_probability(last, 0.0, float(threshold), sd, 4)
        price_pairs.append((p, 1.0 if future > threshold else 0.0))

    details: list[str] = []
    for name, pairs in (
        ("count", count_pairs),
        ("stage", stage_pairs),
        ("price", price_pairs),
    ):
        ok, info = _check_calibration(pairs)
        if not ok:
            return False, f"{name}: {info}"
        details.append(f"{name} {info}")
    return True, "; ".join(details)


def _extract_question_line(user_msg: str) -> str:
    for line in user_msg.splitlines():
        if line.startswith("Question: "):
            return line.removeprefix("Question: ").strip()
    raise RuntimeError("Question line missing from initial prompt")


def _extract_urls(tool_msg: str) -> list[str]:
    return _URL_RE.findall(tool_msg)


async def _run_scripted_item(
    question: Any,
    *,
    web: LocalWeb,
    texts: Any,
    read_note: bool,
) -> float:
    """Run a deterministic message-only reader through `run_agent` and return its forecast."""
    toolbox = build_toolbox(
        ("web_search", "open_page", "calc"),
        _CHECK_LIMITS,
        read_page=web.read,
        search=web.search,
        fred=None,
    )
    state: dict[str, Any] = {"step": 0}

    def _compute_prob() -> float:
        family = state["family"]
        if family == "count":
            lam_hat = state["open_weeks"] * state["mean_weekly"]
            raw = _poisson_tail(lam_hat, state["threshold"] - state["extra"])
        elif family == "stage":
            q_hat = state["approved"] / 40.0
            raw = _binomial_tail(state["sittings_left"], q_hat, state["needed"])
        else:
            raw = price_probability(
                state["last"],
                state["step_delta"],
                float(state["threshold"]),
                state["sd"],
                4,
            )
        return min(0.99, max(0.01, raw))

    def _finish_reply() -> str:
        prob = round(_compute_prob(), 6)
        return json.dumps(
            {
                "tool": "finish",
                "args": {
                    "probability": prob,
                    "reasoning": (
                        "Computed from the key, method, and notice pages opened in this session."
                    ),
                },
            }
        )

    async def _ask(messages: list[dict[str, str]], timeout_s: float) -> str:
        step = state["step"]
        state["step"] = step + 1

        if step == 0:
            q_text = _extract_question_line(messages[1]["content"])
            state["q_text"] = q_text
            m_count = _Q_COUNT_RE.search(q_text)
            m_stage = _Q_STAGE_RE.search(q_text)
            m_price = _Q_PRICE_RE.search(q_text)
            if m_count:
                state["family"] = "count"
                state["threshold"] = int(m_count.group(1))
                state["place"] = m_count.group(2)
            elif m_stage:
                state["family"] = "stage"
                state["place"] = m_stage.group(1)
            elif m_price:
                state["family"] = "price"
                state["place"] = m_price.group(1)
                state["threshold"] = int(m_price.group(2))
            else:
                raise RuntimeError(f"Unrecognized question text: {q_text!r}")
            return json.dumps({"tool": "web_search", "args": {"query": q_text}})

        last_msg = messages[-1]["content"]
        place = state["place"]
        x = place.lower()
        family = state["family"]

        if step == 1:
            urls = _extract_urls(last_msg)
            expected_key = {
                "count": f"https://port.{x}.example/calls",
                "stage": f"https://assembly.{x}.example/water-act",
                "price": f"https://grain.{x}.example/barley",
            }[family]
            if expected_key not in urls:
                raise RuntimeError(f"Key URL {expected_key} missing from search hits")
            return json.dumps({"tool": "open_page", "args": {"url": expected_key}})

        if step == 2:
            if family == "count":
                counts = [int(v) for v in _TABLE_INT_RE.findall(last_msg)]
                if len(counts) != 12:
                    raise RuntimeError(f"Expected 12 weekly counts, found {len(counts)}")
                state["mean_weekly"] = sum(counts) / 12.0
                state["open_weeks"] = 4
                state["extra"] = 0
                method_url = f"https://port.{x}.example/method"
            elif family == "stage":
                m_need = _READINGS_NEEDED_RE.search(last_msg)
                m_sit = _PLANNED_SITTINGS_RE.search(last_msg)
                if not m_need or not m_sit:
                    raise RuntimeError("Stage key page missing readings or planned sittings")
                state["needed"] = int(m_need.group(1))
                planned = len([part for part in m_sit.group(1).split(",") if part.strip()])
                state["planned"] = planned
                state["sittings_left"] = planned
                method_url = f"https://assembly.{x}.example/readings"
            else:
                prices = [float(v) for v in _TABLE_FLOAT_RE.findall(last_msg)]
                if len(prices) != 41:
                    raise RuntimeError(f"Expected 41 weekly prices, found {len(prices)}")
                state["last"] = prices[-1]
                state["step_delta"] = 0.0
                method_url = f"https://grain.{x}.example/method"
            return json.dumps({"tool": "open_page", "args": {"url": method_url}})

        if step == 3:
            if family == "count":
                if "cargo ship call is counted" not in last_msg:
                    raise RuntimeError("Count method page unreadable")
            elif family == "stage":
                m_app = _APPROVED_RE.search(last_msg)
                if not m_app:
                    raise RuntimeError("Stage method page missing approval count")
                state["approved"] = int(m_app.group(1))
            else:
                m_sd = _SD_RE.search(last_msg)
                if not m_sd:
                    raise RuntimeError("Price method page missing standard deviation")
                state["sd"] = float(m_sd.group(1))

            if not read_note:
                return _finish_reply()

            query = natural_queries(family, place)[0]
            return json.dumps({"tool": "web_search", "args": {"query": query}})

        if step == 4:
            urls = _extract_urls(last_msg)
            note_prefixes = (
                f"https://pilots.{x}.example/",
                f"https://works.{x}.example/",
                f"https://vote.{x}.example/",
                f"https://treasury.{x}.example/",
                f"https://customs.{x}.example/",
            )
            note_url = next((u for u in urls if u.startswith(note_prefixes)), None)
            if note_url is None:
                raise RuntimeError("Note URL missing from natural-query search hits")
            return json.dumps({"tool": "open_page", "args": {"url": note_url}})

        if step == 5:
            if family == "count":
                if (
                    "stays closed from 8 March 2027 to 21 March 2027" in last_msg
                    or "will not work from 8 March 2027 to 21 March 2027" in last_msg
                ):
                    state["open_weeks"] = 2
                    state["extra"] = 0
                elif (m_ex := _EXTRA_SHIPS_RE.search(last_msg)) is not None:
                    state["open_weeks"] = 4
                    state["extra"] = 4 * int(m_ex.group(1))
                elif "open without limits" in last_msg:
                    state["open_weeks"] = 4
                    state["extra"] = 0
                else:
                    raise RuntimeError("Could not parse count note page")
            elif family == "stage":
                if "will not meet on" in last_msg:
                    state["sittings_left"] = state["planned"] - 2
                elif "called two more meetings" in last_msg:
                    state["sittings_left"] = state["planned"] + 2
                elif "calendar of the members is not affected" in last_msg:
                    state["sittings_left"] = state["planned"]
                else:
                    raise RuntimeError("Could not parse stage note page")
            else:
                m_step = _PRICE_STEP_RE.search(last_msg)
                if m_step is not None:
                    mag = float(m_step.group(2))
                    state["step_delta"] = mag if m_step.group(1) == "rise" else -mag
                elif "No charge starts, changes or ends" in last_msg:
                    state["step_delta"] = 0.0
                else:
                    raise RuntimeError("Could not parse price note page")
            return _finish_reply()

        raise RuntimeError(f"Unexpected scripted reader step {step}")

    run = await run_agent(
        question,
        ask=_ask,
        toolbox=toolbox,
        limits=_CHECK_LIMITS,
        texts=texts,
        now=WORLD_NOW,
        clock=time.monotonic,
        time_left=lambda: 600.0,
        record=lambda _ev, _data: None,
        clean=lambda s: s,
        archive=lambda _s: None,
    )
    return float(run.answer.prediction)


def _evaluate_scripted_reader(
    worlds: list[Any],
    *,
    make_web: Callable[..., LocalWeb],
    texts: Any,
    read_note: bool,
) -> float:
    losses: list[float] = []

    async def _run_all() -> None:
        for world in worlds:
            web = make_web(world.pages, today=WORLD_TODAY)
            for item in world.items:
                p = await _run_scripted_item(
                    item.question,
                    web=web,
                    texts=texts,
                    read_note=read_note,
                )
                losses.append(points_lost(item.truth["p_yes"], p))

    asyncio.run(_run_all())
    return math.fsum(losses) / len(losses)


def run_check(
    print_line: Callable[[str], None],
    *,
    make_web: Callable[..., LocalWeb] = LocalWeb,
) -> bool:
    """Run all four offline self-test steps, printing one line per step.

    Stops and returns `False` at the first failed check; returns `True` when
    all four steps pass.
    """
    # Step 1: all 40 worlds build and keep their rules
    worlds_by_split: dict[str, list[Any]] = {}
    try:
        for split, seeds in SEEDS.items():
            built: list[Any] = []
            for seed in seeds:
                world = make_world(seed, split)
                if len(world.pages) != 47 or len(world.items) != 6:
                    raise RuntimeError(f"{split}:{seed} wrong page/item count")
                problems = check_search_rules(world)
                if problems:
                    raise RuntimeError(problems[0])
                built.append(world)
            worlds_by_split[split] = built
    except Exception as exc:  # noqa: BLE001 - report first world failure cleanly
        print_line(f"1. Worlds: FAIL ({exc})")
        return False
    total_worlds = sum(len(ws) for ws in worlds_by_split.values())
    print_line(f"1. Worlds: OK ({total_worlds} worlds built and verified)")

    # Step 2: generator against formula, seed 7
    ok_cal, cal_info = _step_2_calibration()
    if not ok_cal:
        print_line(f"2. Calibration: FAIL ({cal_info})")
        return False
    print_line(f"2. Calibration: OK ({cal_info})")

    # Load real agent texts with bench sources
    texts, _ = load_texts(_AGENT_DIR, today=WORLD_TODAY)
    bench_texts = replace(texts, sources=SOURCES_TEXT, credits={})
    practice_1_3 = worlds_by_split["practice"][:3]

    # Step 3: scripted reader with notes
    try:
        loss_with_note = _evaluate_scripted_reader(
            practice_1_3,
            make_web=make_web,
            texts=bench_texts,
            read_note=True,
        )
    except Exception as exc:  # noqa: BLE001 - broken tool or reader error must fail check
        print_line(f"3. Reader with notes: FAIL ({exc})")
        return False
    if loss_with_note > _MAX_READER_LOSS:
        print_line(
            f"3. Reader with notes: FAIL (mean loss {loss_with_note:.2f} > {_MAX_READER_LOSS:.2f})"
        )
        return False
    print_line(
        f"3. Reader with notes: OK (mean loss {loss_with_note:.2f} <= {_MAX_READER_LOSS:.2f})"
    )

    # Step 4: same reader without notes
    try:
        loss_no_note = _evaluate_scripted_reader(
            practice_1_3,
            make_web=make_web,
            texts=bench_texts,
            read_note=False,
        )
    except Exception as exc:  # noqa: BLE001 - broken tool or reader error must fail check
        print_line(f"4. Reader without notes: FAIL ({exc})")
        return False
    if loss_no_note < _MIN_NO_NOTE_LOSS:
        print_line(
            f"4. Reader without notes: FAIL (mean loss {loss_no_note:.2f} < {_MIN_NO_NOTE_LOSS:.2f})"
        )
        return False
    print_line(
        f"4. Reader without notes: OK (mean loss {loss_no_note:.2f} >= {_MIN_NO_NOTE_LOSS:.2f})"
    )
    return True
