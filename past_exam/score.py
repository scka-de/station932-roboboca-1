"""Points of an answer against the calculations that are right for its question.

Expected points average the log score over what the nearest accepted
calculation says could happen. They are 0 for that calculation itself and never
above 0 (a Kullback-Leibler divergence with a minus sign). They show faults;
they cannot show that an answer is better than the calculation. Real points
look at what happened and are far noisier.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time
from pathlib import Path
from typing import Any

from forecasting_tools.data_models.questions import BinaryQuestion, MetaculusQuestion

from agent.answer import read_answer
from agent.calc import LEVELS
from evaluation.scores import resolution_to_bucket
from forecast_log.records import prediction_to_payload
from past_exam.pool import PastQuestion

_FACTOR = {"number": 50.0, "chance": 100.0}
_LOWEST, _HIGHEST = 0.01, 0.99
_APART = 1e-6
_TINY = 1e-9
_REASONING = "Percentiles of an accepted calculation, read like an answer of the bot."


def probabilities(question: MetaculusQuestion, payload: Mapping[str, Any]) -> list[float]:
    """Return [no, yes], or one probability per bucket: below the range, inside it, above it."""
    if isinstance(question, BinaryQuestion):
        yes = float(payload["probability_yes"])
        if not 0.0 <= yes <= 1.0:
            raise ValueError(f"probability {yes} is not between 0 and 1")
        yes = min(_HIGHEST, max(_LOWEST, yes))
        return [1.0 - yes, yes]
    cdf = [float(v) for v in payload["continuous_cdf"]]
    if len(cdf) != question.cdf_size:
        raise ValueError(f"{len(cdf)} points, expected {question.cdf_size}")
    if not all(-_TINY <= v <= 1.0 + _TINY for v in cdf):  # also refuses NaN
        raise ValueError("the distribution has a value that is not between 0 and 1")
    out = [cdf[0], *(b - a for a, b in itertools.pairwise(cdf)), 1.0 - cdf[-1]]
    if min(out) < -_TINY:
        raise ValueError("the distribution falls")
    return [max(0.0, p) for p in out]


def calculation_payload(item: PastQuestion, values: Sequence[float]) -> dict[str, Any]:
    """Return what the bot would send if it answered exactly with this calculation.

    Percentiles pass through the bot's own reader of answers, so both sides have
    the same shape between and beyond them.
    """
    if item.what == "chance":
        return {"probability_yes": values[0]}
    rising: list[float] = []
    for v in values:
        rising.append(float(v) if not rising or v > rising[-1] else rising[-1] + _APART)
    args = {
        "reasoning": _REASONING,
        "percentiles": {
            str(round(level * 100)): v for level, v in zip(LEVELS, rising, strict=True)
        },
    }
    question = item.question()
    now = datetime.combine(item.asked_on, time(12), tzinfo=UTC)
    payload = prediction_to_payload(read_answer(args, question, now=now).prediction, question)
    if payload is None:
        raise ValueError(f"{item.item_id}: the calculation cannot be turned into an answer")
    return payload


def from_calculation(item: PastQuestion, values: tuple[float, ...]) -> tuple[float, ...]:
    """Turn one calculation (nine percentiles, or one chance) into probabilities."""
    return tuple(probabilities(item.question(), calculation_payload(item, values)))


def happened(item: PastQuestion, question: MetaculusQuestion) -> int:
    """Return the position of the result in the list of probabilities."""
    if item.what == "chance":
        return int(bool(item.truth))
    return resolution_to_bucket(
        str(float(item.truth)),
        lower=question.lower_bound,
        upper=question.upper_bound,
        zero_point=None,
        n_inbound=question.cdf_size - 1,
        is_date=False,
    )


def expected_points(what: str, mine: Sequence[float], accepted: Sequence[Sequence[float]]) -> float:
    """Points against the nearest accepted calculation, averaged over what it says could happen."""
    best = -math.inf
    for theirs in accepted:
        total = 0.0
        for a, b in zip(theirs, mine, strict=True):
            if a <= 0.0:
                continue
            if b <= 0.0:
                raise ValueError("the answer gives no chance to something that could happen")
            total += a * math.log(b / a)
        best = max(best, _FACTOR[what] * total)
    return best


def real_points(
    what: str, mine: Sequence[float], accepted: Sequence[Sequence[float]], result: int
) -> float:
    """Points at what happened, against the mean of the accepted calculations."""
    mean = sum(theirs[result] for theirs in accepted) / len(accepted)
    if mean <= 0.0:
        raise ValueError("no accepted calculation gives a chance to what happened")
    if mine[result] <= 0.0:
        raise ValueError("the answer gives no chance to what happened")
    return _FACTOR[what] * math.log(mine[result] / mean)


def quantile(question: MetaculusQuestion, payload: Mapping[str, Any], level: float) -> float:
    """Return the value below which `level` of the answer lies; the bound when it lies beyond it.

    For counts the answer is the smallest whole number that reaches `level`.
    """
    cdf = [float(v) for v in payload["continuous_cdf"]]
    low, high = float(question.lower_bound), float(question.upper_bound)
    step = (high - low) / (len(cdf) - 1)
    whole = getattr(question, "nominal_lower_bound", None) is not None and step == 1.0
    if cdf[0] >= level:
        return low + 0.5 if whole else low
    for k in range(1, len(cdf)):
        if cdf[k] >= level:
            if whole:
                return low + k - 0.5
            share = (level - cdf[k - 1]) / (cdf[k] - cdf[k - 1])
            return low + (k - 1 + share) * step
    return high - 0.5 if whole else high


@dataclass(frozen=True)
class Reference:
    """The probabilities of one question's accepted calculations and of the plain user."""

    accepted: tuple[tuple[float, ...], ...]
    plain: tuple[float, ...]


@dataclass(frozen=True)
class References:
    """The references of all questions of the forms, and a checksum that names them."""

    by_id: dict[str, Reference]
    sha: str


@dataclass(frozen=True)
class Points:
    """Expected and real points of one answer, and the expected points of the plain user."""

    expected: float
    plain: float
    real: float


def score(item: PastQuestion, payload: Mapping[str, Any], reference: Reference) -> Points:
    """Score one answer; raises `ValueError` when it cannot be scored against every calculation.

    The run and the report both use this, so an answer is never saved as good
    and refused later.
    """
    question = item.question()
    mine = probabilities(question, payload)
    return Points(
        expected=expected_points(item.what, mine, reference.accepted),
        plain=expected_points(item.what, reference.plain, reference.accepted),
        real=real_points(item.what, mine, reference.accepted, happened(item, question)),
    )


def build_references(questions: Iterable[PastQuestion]) -> dict[str, Reference]:
    """Turn the calculations of these questions into probabilities, once.

    This uses the bot's reader of answers. Saved afterwards, so that a later
    change of that reader changes the bot and not the exam.
    """
    out = {}
    for q in questions:
        reference = Reference(
            accepted=tuple(from_calculation(q, values) for values in q.accepted),
            plain=from_calculation(q, q.plain),
        )
        score(q, calculation_payload(q, q.accepted[0]), reference)  # fails here, not in a run
        out[q.item_id] = reference
    return out


def save_references(
    path: Path, questions: Iterable[PastQuestion], built: Mapping[str, Reference]
) -> None:
    """Write the references once; raises `FileExistsError` when they exist."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; the references are never replaced")
    body = {
        q.item_id: {
            "sha": q.sha,
            "accepted": built[q.item_id].accepted,
            "plain": built[q.item_id].plain,
        }
        for q in questions
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body), encoding="utf-8")
    os.replace(tmp, path)


def load_references(path: Path, questions: Iterable[PastQuestion]) -> References:
    """Read the references; raises `ValueError` when they belong to other questions."""
    body = Path(path).read_bytes()
    raw = json.loads(body)
    out = {}
    for q in questions:
        entry = raw.get(q.item_id)
        if entry is None or entry["sha"] != q.sha:
            raise ValueError(f"{Path(path).name} does not belong to {q.item_id}")
        out[q.item_id] = Reference(
            accepted=tuple(tuple(p) for p in entry["accepted"]), plain=tuple(entry["plain"])
        )
    return References(by_id=out, sha=hashlib.sha256(body).hexdigest()[:12])
