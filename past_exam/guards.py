"""What must hold before the exam may ask a model: known dates, locks, and money.

Also the bookkeeping of money that survives a hard stop: a try is written down
before its first call, and a try without an end is counted as spent.
"""

from __future__ import annotations

import contextlib
import fcntl
from collections.abc import Callable, Iterator, Mapping
from datetime import date
from pathlib import Path
from typing import Any

from bot_runtime.profiles import Profile, ProfileBook, paid_key_name
from bot_runtime.spending import (
    KeyStatus,
    SpendingCaps,
    SpendingError,
    SpendingGate,
    check_key,
)

# First day a model may be asked about: open weights do not change after their publication.
USABLE_FROM: dict[str, date] = {
    "openrouter/z-ai/glm-5.3": date(2026, 8, 28),
    "gemini/gemma-4-31b-it": date(2026, 10, 20),
    "gemini/gemma-4-26b-a4b-it": date(2026, 10, 20),
}
TOLERANCE = 1e-9
_UNREPORTED_USD = 0.05  # the key may not show its last call yet; one call costs less than this


class Refused(RuntimeError):
    """A reason not to start; the text is safe to print."""


class Locked(RuntimeError):
    """Another run is working on this exam."""


def models_of(profile: Profile) -> list[str]:
    """Return every model that can take part in an answer of this profile."""
    links = [*profile.forecast]
    if profile.second_opinion is not None:
        links.append(profile.second_opinion)
    return sorted({link.model for link in links})


def usable_from(profile: Profile) -> date:
    """Return the first date this profile may be asked about; raises `Refused` when there is none."""
    if profile.engine != "agent" or profile.limits is None:
        raise Refused(f"{profile.name} is not an agent profile")
    if profile.early_answer:
        raise Refused("profiles with an early answer are not part of this exam")
    unknown = [model for model in models_of(profile) if model not in USABLE_FROM]
    if unknown:
        raise Refused(
            f"no publication date is known for {', '.join(unknown)}: it may know the results"
        )
    return max(USABLE_FROM[model] for model in models_of(profile))


@contextlib.contextmanager
def part_lock(folder: Path, part: tuple[int, int]) -> Iterator[None]:
    """Hold the lock of one part; raises `Locked` when it runs or when another split is running."""
    locks = Path(folder) / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    i, n = part
    with open(locks / f"part-{i}of{n}.lock", "a+", encoding="utf-8") as mine:
        try:
            fcntl.flock(mine.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Locked(f"part {i}/{n} is already running") from None
        for path in locks.glob("part-*.lock"):
            if path.name.endswith(f"of{n}.lock"):
                continue
            with open(path, "a+", encoding="utf-8") as other:
                try:
                    fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise Locked(f"{path.stem} is running with another split") from None
        yield


def require_total(max_usd: float | None) -> float:
    """Return the total for a paid profile; raises `Refused` when it is missing or not a number."""
    if max_usd is None or not 0.0 < max_usd < float("inf"):
        raise Refused("a paid profile needs --max-usd above 0")
    return max_usd


def paying_key(
    profile: Profile, environ: Mapping[str, str], read_key: Callable[[str], KeyStatus]
) -> tuple[str, KeyStatus]:
    """Return the key that pays and what its provider says about it."""
    name = paid_key_name(profile)
    key = str(environ.get(name or "", "")).strip()
    if not key:
        raise Refused(f"{name} is not set")
    try:
        return key, read_key(key)
    except (SpendingError, ValueError) as exc:
        raise Refused(str(exc)) from None


def open_gate(book: ProfileBook, key: str, status: KeyStatus, max_usd: float) -> SpendingGate:
    """Return a gate under the usual caps that allows `max_usd` at most in this start."""
    caps = SpendingCaps(
        per_question=book.max_usd_per_question,
        per_run=min(book.max_usd_per_run, max_usd),
        per_day=book.max_usd_per_day,
        key_limit=book.max_key_limit_usd,
    )
    reasons = check_key(status, caps)
    if reasons:
        raise Refused("; ".join(reasons))
    try:
        return SpendingGate(key, status, caps)
    except ValueError as exc:
        raise Refused(str(exc)) from None


def lost_usd(started: Mapping[str, Any], status: KeyStatus | None) -> float:
    """Return what a try without an end counts as spent: never too little, at most its own cap.

    The key itself shows what was spent since. Other users of the same key make
    this too high, which only ends the exam earlier. A key with more money than
    before was filled up, so it shows nothing.
    """
    cap = float(started.get("max_loss") or 0.0)
    before = started.get("key_left")
    if status is None or before is None:
        return cap
    gone = float(before) - status.remaining_usd
    return cap if gone < -TOLERANCE else min(cap, max(0.0, gone) + _UNREPORTED_USD)
