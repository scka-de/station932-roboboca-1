"""Command line of the past exam (`python -m past_exam`).

`fetch` saves the public data and `pool` the questions, each once. `run` asks
one form, `memory` tests what a model knows without pages, `report` scores.
Exit codes of `run` and `memory`: 0 done, 1 stopped or leak, 2 refused, 3 locked.
"""

from __future__ import annotations

import argparse
import logging
import os
import statistics
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import dotenv
import requests

from bot_runtime.profiles import ProfileBook, ProfileError, check_runnable, load_profiles
from forecast_log.store import redact
from past_exam.data import fetch, load
from past_exam.pool import Pool, build_pool, form_checksum, forms, load_pool, save_pool
from past_exam.score import build_references, load_references, save_references
from run_bot import DEFAULT_PROFILES_PATH, _configure_logging

DEFAULT_FOLDER = Path("benchmarks/past_exam/set-1")
_CONFIRM_ONLY = "This form confirms a repair. Do not use it to look for faults."


def _part(text: str) -> tuple[int, int]:
    """Read `--part i/n`."""
    first, _, second = text.partition("/")
    try:
        return int(first), int(second)
    except ValueError:
        raise argparse.ArgumentTypeError("use i/n, for example 1/3") from None


def _build_parser() -> argparse.ArgumentParser:
    """Describe the five commands and their arguments."""
    parser = argparse.ArgumentParser(
        prog="python -m past_exam", description="Questions about past prices in a frozen world."
    )
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER, help="Folder of the exam.")
    sub = parser.add_subparsers(dest="command", required=True)
    fetch_p = sub.add_parser("fetch", help="Save the four public data sets, once.")
    fetch_p.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 31))
    sub.add_parser("pool", help="Build the questions once, and show their checks.")
    for name, text in (
        ("run", "Ask one form."),
        ("memory", "Ask a model for the values without pages."),
        ("report", "Score the saved answers of one form."),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--profile", required=True, help="Profile name from bot_profiles.toml")
        if name != "memory":
            p.add_argument("--form", type=int, required=True, help="Form 1 to 6")
        if name != "report":
            p.add_argument("--max-usd", type=float, default=None, help="Total for paid models")
        if name == "run":
            p.add_argument("--part", type=_part, default=(1, 1), help="i/n, free models only")
            p.add_argument("--limit", type=int, default=None, help="Questions in this start")
            p.add_argument(
                "--again", action="store_true", help="Ask again what another version answered"
            )
    return parser


def _pool_text(pool: Pool) -> str:
    """Describe the saved questions: how many, how good the usual calculation was, and checksums."""
    lines = [f"{len(pool.questions)} questions, data {pool.data_sha256[:12]}"]
    for group in dict.fromkeys(q.group for q in pool.questions):
        numbers = [q for q in pool.questions if q.group == group and q.what == "number"]
        inside = sum(q.accepted[0][1] <= q.truth <= q.accepted[0][7] for q in numbers)
        chances = [q for q in pool.questions if q.group == group and q.what == "chance"]
        said = statistics.fmean(q.accepted[0][0] for q in chances)
        came = statistics.fmean(float(q.truth) for q in chances)
        lines.append(
            f"{group}: {inside}/{len(numbers)} results inside P10 to P90 of the first calculation; "
            f"chances {said:.3f}, happened {came:.3f}"
        )
    lines += [f"form {n}: {len(q)} questions, {form_checksum(q)}" for n, q in pool.forms.items()]
    return "\n".join(lines)


def _fetch(folder: Path, end: date) -> int:
    """Save the public data and show what was saved."""
    try:
        data = fetch(folder / "data", end=end)
    except (OSError, ValueError, KeyError, requests.RequestException) as exc:
        print(f"Not saved: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, FileExistsError) else 1
    for path in sorted((folder / "data").iterdir()):
        print(f"{path.name}: {path.stat().st_size} bytes")
    print(f"{len(data.quakes)} earthquakes, {len(data.kev)} catalog entries")
    return 0


def _pool(folder: Path) -> int:
    """Build and save the questions when they do not exist yet, and describe them."""
    path = folder / "pool.json"
    if not path.exists():
        data = load(folder / "data")
        questions = build_pool(data)
        save_pool(path, Pool(questions, forms(questions), data.sha256))
    pool = load_pool(path)
    asked = [q for items in pool.forms.values() for q in items]
    references = folder / "references.json"
    if not references.exists():
        save_references(references, asked, build_references(asked))
    print(_pool_text(pool))
    print(f"references {load_references(references, asked).sha}")
    return 0


def _ready(profiles_path: Path, name: str) -> ProfileBook | None:
    """Load the profiles and check that `name` can run; prints the reasons when it cannot."""
    try:
        book = load_profiles(profiles_path)
    except ProfileError as exc:
        for problem in exc.problems:
            print(f"Profile error: {problem}", file=sys.stderr)
        return None
    reasons = [
        r for r in check_runnable(book, name, os.environ) if not r.startswith("missing tool key")
    ]
    for reason in reasons:
        print(f"Configuration error: {reason}", file=sys.stderr)
    return None if reasons else book


def main(
    argv: Sequence[str] | None = None,
    *,
    profiles_path: Path = DEFAULT_PROFILES_PATH,
    load_dotenv_file: bool = True,
) -> int:
    """Run one command and return its exit code."""
    args = _build_parser().parse_args(argv)
    folder = Path(args.folder)
    if args.command == "fetch":
        return _fetch(folder, args.end)
    try:
        if args.command == "pool":
            return _pool(folder)
        if args.command == "report":
            return _report(folder, args.form, args.profile, profiles_path)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if load_dotenv_file:
        dotenv.load_dotenv()
    book = _ready(profiles_path, args.profile)
    if book is None:
        return 2
    from past_exam.guards import Locked, Refused
    from past_exam.memory import memory_test, weakest
    from past_exam.runner import run_form

    os.environ["METACULUS_TOKEN"] = ""  # after all imports, so that no later load brings it back
    logging.getLogger("forecasting_tools.ai_models.model_tracker").setLevel(logging.ERROR)
    _configure_logging(redact, verbose=False)
    profile = book.profiles[args.profile]
    if args.command == "run":
        if args.form > 1:
            print(_CONFIRM_ONLY)
        try:
            return run_form(
                folder=folder,
                form=args.form,
                profile=profile,
                book=book,
                environ=os.environ,
                part=args.part,
                limit=args.limit,
                max_usd=args.max_usd,
                again=args.again,
            ).exit_code
        except (OSError, ValueError, KeyError) as exc:
            print(f"Error: {redact(str(exc))}", file=sys.stderr)
            return 2
    try:
        results = memory_test(
            folder=folder, profile=profile, book=book, environ=os.environ, max_usd=args.max_usd
        )
    except Refused as exc:
        print(f"Not started: {redact(str(exc))}", file=sys.stderr)
        return 2
    except Locked as exc:
        print(f"Not started: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:  # noqa: BLE001 - a failed call ends the test in one safe line
        print(f"Stopped: {type(exc).__name__}: {redact(str(exc))[:300]}", file=sys.stderr)
        return 1
    for model, result in results.items():
        print(model)
        for day, (hits, asked) in result.closer.items():
            print(f"  {day}: {hits} of {asked} closer than the newest known value")
        print(f"  Missing values: {result.missing}. Result: {result.verdict}")
    return {"leak": 1, "no_answer": 2}.get(weakest(results, list(results)), 0)


def _report(folder: Path, form: int, name: str, profiles_path: Path) -> int:
    """Print the report of one form and profile."""
    from past_exam.guards import Refused
    from past_exam.memory import read_results
    from past_exam.report import build_report
    from past_exam.runner import read_answers

    book = load_profiles(profiles_path)
    if name not in book.profiles:
        raise ValueError(f"unknown profile {name!r}")
    pool = load_pool(folder / "pool.json")
    if form not in pool.forms:
        raise ValueError(f"there is no form {form}")
    references = load_references(
        folder / "references.json", [q for items in pool.forms.values() for q in items]
    )
    try:
        rows = [r for r in read_answers(folder) if r["form"] == form and r["profile"] == name]
        memory = read_results(folder, pool.data_sha256)
    except Refused as exc:
        raise ValueError(str(exc)) from None
    text, code = build_report(pool.forms[form], rows, references=references, memory=memory)
    print(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
