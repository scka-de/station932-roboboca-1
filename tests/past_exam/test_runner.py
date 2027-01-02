from __future__ import annotations

import fcntl
import json
import os
import socket
import tempfile
import unittest
from collections.abc import Callable
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import litellm

import past_exam.runner as runner
from agent.calc import LEVELS
from agent.fred import FredClient
from agent.search import TavilySearch
from agent.web import PageReader
from bot_runtime.agent_bot import build_agent_bot
from bot_runtime.profiles import Profile, load_profiles, run_metadata
from bot_runtime.spending import KeyStatus
from forecast_log import ForecastLogStore
from past_exam.data import DATES
from past_exam.guards import USABLE_FROM, Refused, lost_usd, models_of, usable_from
from past_exam.memory import CONTROL_DAYS, judge_memory, memory_test, read_results, weakest
from past_exam.pool import KEV_FILE, USGS_COUNT, PastQuestion, newest_before
from past_exam.report import build_report
from past_exam.runner import read_answers, run_form
from past_exam.score import load_references
from past_exam.world import FrozenWorld
from tests.bot_runtime.test_resilient_llm import _make_response
from tests.past_exam.sample import make_exam

BOOK = load_profiles(Path(__file__).resolve().parents[2] / "bot_profiles.toml")
FREE, PAID = "agent-free-careful", "agent-glm-53-careful"
MODEL = "forecasting_tools.ai_models.general_llm.acompletion"
SECRET = "sk-only-in-the-given-environ-123456"
REASONING = "Read the newest value and calculated the range for the day of the question from it."


def fast(name: str) -> Profile:
    """Return a profile without waiting times and without repeated tries."""
    profile = BOOK.profiles[name]
    links = tuple(
        replace(k, min_interval_s=0.0, tokens_per_minute=None, attempts=1, retry_in_rounds=False)
        for k in profile.forecast
    )
    return replace(profile, forecast=links)


def no_network(*_: Any, **__: Any) -> Any:
    raise AssertionError("no network in tests")


class RunnerCase(unittest.TestCase):
    """One invented exam in a temporary folder, with the network closed."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._shared = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._shared.cleanup)
        cls.shared = Path(cls._shared.name)
        cls.data, cls.pool = make_exam(cls.shared)

    def setUp(self) -> None:
        for patcher in (
            patch.dict(os.environ, {"LITELLM_LOCAL_MODEL_COST_MAP": "True"}, clear=True),
            patch.object(socket.socket, "connect", no_network),
            patch.object(socket, "getaddrinfo", no_network),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for name in ("data", "pool.json", "references.json"):
            (self.folder / name).symlink_to(self.shared / name)
        self.lines: list[str] = []

    def run_form(self, name: str = FREE, **kwargs: Any) -> runner.RunSummary:
        options = {
            "folder": self.folder,
            "form": 1,
            "profile": fast(name),
            "book": BOOK,
            "environ": {"GEMINI_API_KEY": SECRET, "OPENROUTER_PERSONAL_API_KEY": SECRET},
            "print_line": self.lines.append,
        }
        return run_form(**(options | kwargs))

    def rows(self) -> list[dict[str, Any]]:
        return read_answers(self.folder)

    def memory(self, verdict: str, model: str | None = None) -> None:
        """Save the evidence of one model, by default of every model of the paid profile."""
        with (self.folder / "memory.jsonl").open("a") as file:
            for name in [model] if model else models_of(fast(PAID)):
                body = {"kind": "result", "model": name, "closer": {}, "missing": 0}
                body |= {"verdict": verdict, "data_sha256": self.data.sha256, "at": "x"}
                file.write(json.dumps(body | {"schema_version": 1}) + "\n")

    def files(self) -> list[Path]:
        """Return every file that a run has written."""
        return [p for p in self.folder.rglob("*") if p.is_file() and not p.is_symlink()]


class RealBotTests(RunnerCase):
    """The live bot, with a scripted model in place of the real one."""

    def script(self, **reply: Any) -> Callable[..., Any]:
        """Return a model that reads the source, calculates, and answers from the pool."""
        turns: dict[int, int] = {}
        items = {q.title: q for q in self.pool.forms[1]}

        async def model(*_: Any, **kwargs: Any) -> Any:
            prompt = "\n".join(str(m["content"]) for m in kwargs["messages"])
            item = next(q for title, q in items.items() if title in prompt)
            turn = turns[item.number] = turns.get(item.number, 0) + 1
            steps = [*self.lookups(item), self.answer(item)]
            return _make_response(json.dumps(steps[min(turn, len(steps)) - 1]), **reply)

        return model

    @staticmethod
    def lookups(item: PastQuestion) -> list[dict[str, Any]]:
        """Return the steps before the answer: read a source, then calculate."""
        end = item.ends_on.isoformat()
        if item.group == "treasury":
            ids = {"3 Mo": "DGS3MO", "2 Yr": "DGS2", "10 Yr": "DGS10", "30 Yr": "DGS30"}
            args = {"series_id": ids[item.name], "target_date": end}
            return [{"tool": "fred_series", "args": args}]
        if item.group == "ecb":
            rates = f"https://api.frankfurter.dev/v1/2026-08-01..?symbols={item.name}"
            assert item.last_day is not None
            args = {
                "value": item.last,
                "value_date": item.last_day.isoformat(),
                "target_date": end,
                "kind": "currency",
            }
            return [
                {"tool": "open_page", "args": {"url": rates}},
                {"tool": "range_from_last", "args": args},
            ]
        address = KEV_FILE if item.group == "kev" else f"{USGS_COUNT}?minmagnitude={item.name[1:]}"
        args = {"history": [4, 3, 5, 4], "so_far": 0, "remaining_periods": 1}
        return [
            {"tool": "open_page", "args": {"url": address}},
            {"tool": "count_range", "args": args},
        ]

    @staticmethod
    def answer(item: PastQuestion) -> dict[str, Any]:
        """Return the last step: exactly the first accepted calculation."""
        values = item.accepted[0]
        answer: dict[str, Any] = {"reasoning": REASONING}
        if item.what == "chance":
            answer["probability"] = values[0]
        else:
            rising = [v + 1e-6 * place for place, v in enumerate(values)]
            keys = [f"{100 * level:g}" for level in LEVELS]
            answer["percentiles"] = dict(zip(keys, rising, strict=True))
        return {"tool": "finish", "args": answer}

    def test_a_whole_paid_form_through_bot_gate_and_report(self) -> None:
        self.memory("proves_nothing")
        key = KeyStatus(limit_usd=10.0, remaining_usd=6.0, used_today_usd=0.0)
        model = self.script(model="z-ai/glm-5.3", cost=0.004)
        with patch(MODEL, side_effect=model) as calls:
            summary = self.run_form(PAID, max_usd=0.9, read_key=lambda _: key)
        self.assertEqual(
            (summary.answered, summary.left, summary.exit_code), (32, 0, 0), self.lines
        )
        rows = self.rows()
        self.assertAlmostEqual(summary.usd, 0.004 * calls.call_count, places=6)
        self.assertAlmostEqual(sum(r["usd"] for r in rows), summary.usd, places=6)
        self.assertEqual([r for r in rows if r["broken"] or r["missed"]], [])
        by_id = {q.item_id: q for q in self.pool.questions}
        tools = {by_id[r["item_id"]].group: r["last_calc"]["tool"] for r in rows}
        self.assertEqual(
            tools,
            {
                "ecb": "range_from_last",
                "treasury": "fred_series",
                "quakes": "count_range",
                "kev": "count_range",
            },
        )
        text, code = build_report(
            self.pool.forms[1],
            rows,
            references=load_references(
                self.folder / "references.json",
                [q for items in self.pool.forms.values() for q in items],
            ),
            memory=read_results(self.folder, self.data.sha256),
        )
        self.assertEqual(code, 0, text)
        self.assertRegex(text, r"numbers: -?0\.0 -> good")
        self.assertRegex(text, r"yes/no: -?0\.0 -> good")
        self.assertIn("rates service down", text)

    def test_the_live_bot_runs_in_the_frozen_world_only(self) -> None:
        built: list[dict[str, Any]] = []

        def build(**kwargs: Any) -> Any:
            built.append(kwargs)
            return build_agent_bot(**kwargs)

        closed = [
            patch.object(c, "__init__", no_network) for c in (PageReader, TavilySearch, FredClient)
        ]
        for patcher in closed:
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ["METACULUS_TOKEN"] = "x" * 20
        with patch(MODEL, side_effect=self.script()):
            summary = self.run_form(limit=5, build_bot=build)
        self.assertEqual((summary.answered, summary.exit_code), (5, 0), self.lines)
        self.assertEqual(os.environ["METACULUS_TOKEN"], "")
        days = [d for d in DATES if d >= date(2026, 10, 20)]
        self.assertEqual([b["utc_now"]().date() for b in built], days)
        self.assertEqual({b["utc_now"]().hour for b in built}, {12})
        self.assertEqual({b["publish"] for b in built}, {False})
        rows = self.rows()
        self.assertEqual([r["item_id"][:10] for r in rows[:5]], [str(d) for d in (*days, days[0])])
        first = rows[0]
        item = next(q for q in self.pool.questions if q.item_id == first["item_id"])
        self.assertEqual(first["last_calc"]["tool"], "range_from_last")
        self.assertEqual(first["last_calc"]["value"], item.last)
        self.assertEqual(first["last_calc"]["value_date"], item.last_day.isoformat())
        self.assertEqual((first["missed"], first["broken"], first["usd"]), ([], [], 0.0))
        calls = [json.loads(x) for x in (self.folder / "world-1of1.jsonl").open()]
        self.assertEqual({c["run_id"] for c in calls}, {r["run_id"] for r in rows})
        live = build_agent_bot(
            profile=fast(FREE),
            run_metadata=run_metadata(BOOK, fast(FREE)),
            publish=False,
            reforecast=True,
            max_questions=None,
            store=ForecastLogStore(self.folder / "other"),
            run_label="x",
            environ={"GEMINI_API_KEY": SECRET},
            make_toolbox=built[0]["make_toolbox"],
            utc_now=built[0]["utc_now"],
            sources_text=None,
            gate=None,
        )
        self.assertEqual((first["config_hash"], first["source_hash"]), live.log_identity())

    def test_an_outage_and_a_refused_key_are_not_the_bots_fault(self) -> None:
        def raising(kind: type[Exception], secret: str) -> Callable[..., Any]:
            async def model(*_: Any, **__: Any) -> Any:
                raise kind(f"down {secret}", "gemini", "gemma")

            return model

        os.environ["GEMINI_API_KEY"] = other = "another-secret-of-the-process-9876"
        for kind, secret in (
            (litellm.exceptions.ServiceUnavailableError, SECRET),
            (litellm.exceptions.AuthenticationError, other),
        ):
            with patch(MODEL, side_effect=raising(kind, secret)):
                summary = self.run_form()
            self.assertEqual((summary.setup_failed, summary.failed), (2, 0), self.lines)
            self.assertEqual(summary.exit_code, 1)
        self.assertEqual({r["status"] for r in self.rows()}, {"setup_failed"})
        texts = [p.read_text(encoding="utf-8") for p in self.files()]
        self.assertTrue(any("REDACTED" in text for text in texts))
        for secret in (SECRET, other):
            self.assertFalse(any(secret in text for text in texts))
            self.assertNotIn(secret, "\n".join(self.lines))

    def test_a_secret_in_what_the_bot_writes_is_removed_everywhere(self) -> None:
        usual = self.answer

        def leaky(item: PastQuestion) -> dict[str, Any]:
            step = usual(item)
            return step | {"args": step["args"] | {"reasoning": f"{REASONING} {SECRET}"}}

        with patch.object(self, "answer", leaky), patch(MODEL, side_effect=self.script()):
            self.assertEqual(self.run_form(limit=1).answered, 1)
        texts = [p.read_text(encoding="utf-8") for p in self.files()]
        self.assertTrue(any("REDACTED" in text for text in texts))
        self.assertFalse(any(SECRET in text for text in texts))

    def test_an_error_of_our_world_stops_at_once(self) -> None:
        with (
            patch.object(FrozenWorld, "_frankfurter", side_effect=KeyError("x")),
            patch(MODEL, side_effect=self.script()),
        ):
            summary = self.run_form()
        self.assertEqual((summary.setup_failed, summary.exit_code), (1, 1), self.lines)
        self.assertIn("our copy of the world", summary.reason)
        self.assertIn("KeyError", self.rows()[0]["broken"][0])


def stub_bot(**_: Any) -> Any:
    """Return what the loop reads from a bot, for tests that never ask it."""
    return SimpleNamespace(
        log_identity=lambda: ("c", "s"), log_failures=0, money_alarms=[], last_run_id="r"
    )


def facts(status: str = "ok", **more: Any) -> dict[str, Any]:
    """Return the facts of one try as the runner gets them."""
    return {
        "run_id": "r",
        "status": status,
        "error": None if status == "ok" else "x",
        "payload": {},
        "outcomes": ["ok"],
        "broken": [],
    } | more


class LoopTests(RunnerCase):
    """Resume, limits, locks and money, with the question itself replaced."""

    def ask(self, *results: Any) -> tuple[list[str], Callable[..., Any]]:
        """Return the list of asked questions and a stand-in that gives these results in order."""
        asked: list[str] = []
        queue = list(results)

        def one(item: Any, desk: Any, store: Any, reference: Any) -> dict[str, Any]:
            asked.append(item.item_id)
            result = queue.pop(0) if queue else facts()
            return result(desk) if callable(result) else result

        return asked, one

    def go(self, *results: Any, name: str = FREE, **kwargs: Any) -> tuple[Any, list[str]]:
        asked, one = self.ask(*results)
        with patch.object(runner, "_ask_one", one):
            return self.run_form(name, **({"build_bot": stub_bot} | kwargs)), asked

    def test_answered_questions_are_not_asked_again_until_the_code_changes(self) -> None:
        first, asked = self.go(limit=3)
        second, later = self.go()
        self.assertEqual((first.answered, first.left, second.answered), (3, 13, 13))
        self.assertFalse(set(asked) & set(later))
        with patch.object(runner, "world_hash", lambda: "another"):
            refused, none = self.go()
            self.assertEqual((refused.exit_code, none), (2, []))
            self.assertIn("--again", refused.reason)
            third, _ = self.go(again=True)
        self.assertEqual(third.answered, 16)

    def test_a_question_gets_two_own_failures_at_most(self) -> None:
        summary, asked = self.go(facts("failed"), *[facts()] * 15, facts("failed"))
        self.assertEqual((asked[0], len(asked)), (asked[-1], 17))
        self.assertEqual((summary.answered, summary.failed, summary.exit_code), (15, 2, 0))
        self.assertEqual(self.go()[1], [])

    def test_reasons_to_stop(self) -> None:
        def alarm(desk: Any) -> dict[str, Any]:
            desk.bot.money_alarms.append("x")
            return facts()

        def unlogged(desk: Any) -> dict[str, Any]:
            desk.bot.log_failures += 1
            return facts()

        def no_record(desk: Any) -> dict[str, Any]:
            raise LookupError("no record")

        def interrupted(desk: Any) -> dict[str, Any]:
            raise KeyboardInterrupt

        cases = [
            ([facts("failed")] * 3, 3, "three times"),
            ([facts("setup_failed")] * 2, 2, "twice"),
            ([facts("setup_failed", outcomes=["daily_quota"])], 1, "quota"),
            ([alarm], 1, "money alarm"),
            ([unlogged], 1, "log could not"),
            ([no_record], 1, "no record"),
            ([interrupted], 1, "interrupted"),
        ]
        for results, count, words in cases:
            with self.subTest(words):
                for path in self.folder.glob("*.jsonl"):
                    path.unlink()
                summary, asked = self.go(*results)
                self.assertEqual((summary.exit_code, len(asked)), (1, count))
                self.assertIn(words, summary.reason)
                self.assertTrue(self.lines[-1].startswith("END:"))
                self.assertEqual(len(self.rows()), count)
                self.assertEqual(summary.left, 16 - summary.answered)

    def test_parts_share_their_answers_and_their_locks(self) -> None:
        one, asked = self.go(part=(1, 3))
        self.assertEqual(one.answered, 6)
        rest, later = self.go()
        self.assertEqual((rest.answered, set(asked) & set(later)), (10, set()))
        for held, code in (("part-1of1.lock", 3), ("part-2of3.lock", 3)):
            with (self.folder / "locks" / held).open("a+") as file:
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertEqual(self.go()[0].exit_code, code)

    def test_an_unreadable_line_stops_the_start(self) -> None:
        self.go(limit=1)
        with (self.folder / "answers-1of1.jsonl").open("a") as file:
            file.write("{broken\n")
        self.assertEqual(self.go()[0].exit_code, 2)

    def test_paid_profiles_need_a_total_one_part_and_a_memory_result(self) -> None:
        def refused(words: str, **kwargs: Any) -> None:
            summary, asked = self.go(name=PAID, **kwargs)
            self.assertEqual((summary.exit_code, asked), (2, []))
            self.assertIn(words, summary.reason)

        refused("--max-usd")
        refused("memory", max_usd=0.9)
        self.memory("proves_nothing", model="another")
        refused("not_run", max_usd=0.9)
        self.memory("no_answer")
        refused("no_answer", max_usd=0.9)
        self.memory("proves_nothing")
        refused("one part", max_usd=0.9, part=(1, 2))
        refused("no publication date", profile=fast("agent-nemotron-second"), max_usd=0.9)
        self.memory("leak")
        self.memory("proves_nothing")  # a weaker test later takes nothing back
        refused("leak", max_usd=0.9)

    def test_money_is_one_total_over_all_starts(self) -> None:
        self.memory("proves_nothing")
        gate = SimpleNamespace(spent_usd=0.0, caps=SimpleNamespace(per_run=1.5, per_question=0.5))
        key = KeyStatus(limit_usd=10.0, remaining_usd=6.0, used_today_usd=0.0)
        wanted: list[float] = []

        def open_gate(*args: Any) -> Any:
            wanted.append(args[3])
            gate.spent_usd = 0.0
            return gate

        def costs(usd: float, then: Callable[[], Any] = facts) -> Callable[[Any], Any]:
            def one(desk: Any) -> dict[str, Any]:
                gate.spent_usd += usd
                return then()

            return one

        def broken() -> Any:
            raise LookupError("no record")

        with patch.object(runner, "open_gate", open_gate):
            options = {"name": PAID, "max_usd": 0.9, "read_key": lambda _: key}
            first, _ = self.go(costs(0.3), costs(0.2, broken), **options)
            self.assertEqual((first.usd, first.exit_code), (0.5, 1))
            second, asked = self.go(costs(0.25), costs(0.1), **options)
            self.assertEqual((second.usd, second.exit_code, len(asked)), (0.35, 1, 2))
            self.assertIn("money", second.reason)
            third, asked = self.go(**options)
        self.assertEqual((third.exit_code, asked), (2, []))
        self.assertEqual([round(x, 6) for x in wanted], [0.9, 0.4])

    def test_money_of_a_try_that_was_killed_is_not_forgotten(self) -> None:
        self.memory("proves_nothing")
        answers = self.folder / "answers-1of1.jsonl"
        for left, wanted in ((6.0, 0.05), (5.8, 0.25), (3.0, 0.5), (7.0, 0.5)):
            with self.subTest(left):
                answers.unlink(missing_ok=True)
                keys = [KeyStatus(10.0, 6.0, 0.0), KeyStatus(10.0, left, 0.0)]
                options = {"name": PAID, "max_usd": 0.9, "read_key": lambda _, k=keys: k.pop(0)}
                self.go(limit=1, **options)
                lines = answers.read_text().splitlines()
                self.assertEqual([json.loads(x)["status"] for x in lines], ["started", "ok"])
                answers.write_text(lines[0] + "\n")  # the computer stopped before the end
                self.assertEqual(self.rows()[0]["status"], "setup_failed")
                self.assertEqual(self.rows()[0]["usd"], 0.5)
                again, asked = self.go(limit=1, **options)
                self.assertEqual((again.answered, len(asked)), (1, 1))
                self.assertEqual([r["status"] for r in self.rows()], ["setup_failed", "ok"])
                self.assertAlmostEqual(self.rows()[0]["usd"], wanted)
                self.assertIn(f"${wanted + again.usd:.4f} for this form", self.lines[-1])

    def test_a_try_is_written_down_before_its_first_call(self) -> None:
        seen: list[str] = []

        def look(desk: Any) -> dict[str, Any]:
            text = (self.folder / "answers-1of1.jsonl").read_text()
            seen.append(json.loads(text.splitlines()[-1])["status"])
            return facts()

        self.go(look, look, limit=2)
        self.assertEqual(seen, ["started", "started"])
        self.assertEqual(
            {tuple(r["asked_models"]) for r in self.rows()}, {tuple(models_of(fast(FREE)))}
        )

    def test_answers_against_other_references_are_asked_again(self) -> None:
        self.go(limit=1)
        path = self.folder / "references.json"
        body = json.loads(path.read_text())
        path.unlink()  # a link to the shared file
        path.write_text(json.dumps(body, indent=1))
        refused, asked = self.go()
        self.assertEqual((refused.exit_code, asked), (2, []))
        self.assertIn("--again", refused.reason)

    def test_every_model_of_a_paid_profile_needs_evidence(self) -> None:
        paid, free = fast(PAID), fast(FREE)
        two = replace(paid, second_opinion=free.forecast[0])
        self.assertEqual(len(models_of(two)), 2)
        for missing, other in (models_of(two), models_of(two)[::-1]):
            (self.folder / "memory.jsonl").unlink(missing_ok=True)
            self.memory("proves_nothing", model=other)
            summary, asked = self.go(profile=two, max_usd=0.9)
            self.assertEqual((summary.exit_code, asked), (2, []))
            self.assertIn("not_run", summary.reason, missing)

    def test_a_kept_answer_after_a_refused_call_is_not_an_answer(self) -> None:
        item = next(q for q in self.pool.forms[1] if q.what == "chance")
        reference = load_references(self.folder / "references.json", [item]).by_id[item.item_id]

        def status(
            outcomes: list[str], *, kept: bool, payload: dict[str, Any] | None = None
        ) -> str:
            calls = [
                SimpleNamespace(attempt=1, outcome=o, model="m", response_model="m", provider="p")
                for o in outcomes
            ]
            record = SimpleNamespace(
                run_id="r",
                question_id=920_000_000 + item.number,
                status="ok",
                error=None,
                payload=payload or {"probability_yes": 0.5},
                llm_calls=calls,
            )
            done = SimpleNamespace(run_id="r", event="agent_finished", data={"kept_answer": kept})
            store = SimpleNamespace(
                read_forecasts=lambda: SimpleNamespace(records=[record]),
                read_events=lambda: SimpleNamespace(records=[done]),
            )

            async def forecast_questions(*_: Any, **__: Any) -> None:
                return None

            desk = SimpleNamespace(
                new_world=lambda: None,
                world=SimpleNamespace(broken=[], missed=[]),
                bot=SimpleNamespace(last_run_id="r", forecast_questions=forecast_questions),
            )
            return runner._ask_one(item, desk, store, reference)["status"]

        self.assertEqual(status(["ok"], kept=False), "ok")
        self.assertEqual(status(["ok"], kept=True), "ok")
        for bad in ({"probability_yes": 1.5}, {"probability_yes": float("nan")}, {"x": 1}):
            self.assertEqual(status(["ok"], kept=False, payload=bad), "failed")
        self.assertEqual(status(["ok", "skipped_budget"], kept=True), "setup_failed")
        self.assertEqual(status(["ok", "server"], kept=True), "setup_failed")

    def test_only_models_with_a_known_date_are_asked_about_later_days(self) -> None:
        self.assertEqual(usable_from(fast(PAID)), date(2026, 8, 28))
        self.assertEqual(usable_from(fast(FREE)), date(2026, 10, 20))
        for name, profile in BOOK.profiles.items():
            models = {k.model for k in profile.forecast}
            if profile.engine != "agent" or profile.early_answer or models - set(USABLE_FROM):
                with self.subTest(name), self.assertRaises(Refused):
                    usable_from(profile)
        _, asked = self.go()
        self.assertEqual(min(asked)[:10], "2026-10-27")


class MemoryTests(RunnerCase):
    """What counts as remembering."""

    def reply(self, days: list[date], right: int, *, only: date | None = None) -> str:
        """Return exact values for `right` names on one day, and the newest known values elsewhere."""
        out: dict[str, dict[str, float]] = {}
        for day in days:
            names = [*(c for c in self.data.ecb if c != "CNY"), "10Y"]
            values = {}
            for place, name in enumerate(names):
                series = self.data.treasury["10 Yr"] if name == "10Y" else self.data.ecb[name]
                exact = place < right and day == (only or day)
                old = newest_before(series, day - timedelta(days=10))[1]
                values[name] = series[day] if exact else old
            out[day.isoformat()] = values
        return "Here it is:\n```json\n" + json.dumps(out) + "\n```"

    def test_verdicts(self) -> None:
        days = [d + timedelta(days=10) for d in DATES]
        control = list(CONTROL_DAYS)
        nothing, known = self.reply(control, 0), self.reply(control, 12)
        cases = [
            (self.reply(days, 10, only=days[3]), nothing, "leak"),
            (self.reply(days, 9, only=days[3]), nothing, "proves_nothing"),
            (self.reply(days, 9, only=days[3]), known, "no_leak_control_ok"),
            (self.reply(days, 5), nothing, "leak"),
            ("", known, "no_answer"),
            ("[1, 2]", known, "no_answer"),
        ]
        for exam, other, wanted in cases:
            with self.subTest(wanted):
                self.assertEqual(judge_memory(self.data, "m", days, exam, other).verdict, wanted)

    def test_one_remembered_day_is_a_leak_also_without_the_rest(self) -> None:
        days = [d + timedelta(days=10) for d in DATES]
        one = self.reply([days[3]], 12)
        found = judge_memory(self.data, "m", days, one, "")
        self.assertEqual((found.verdict, found.missing), ("leak", 84))

    def test_numbers_that_are_not_finite_are_missing(self) -> None:
        days = [d + timedelta(days=10) for d in DATES]
        names = [*(c for c in self.data.ecb if c != "CNY"), "10Y"]
        for odd in (float("nan"), float("inf")):
            text = json.dumps({d.isoformat(): dict.fromkeys(names, odd) for d in days})
            found = judge_memory(self.data, "m", days, text, "")
            self.assertEqual((found.verdict, found.missing), ("no_answer", 96))

    def test_every_model_is_asked_alone_and_a_leak_stays(self) -> None:
        asked: list[tuple[str, str]] = []

        def ask(model: str, prompt: str) -> str:
            asked.append((model, prompt))
            return self.reply(list(CONTROL_DAYS), 12)

        profile = fast(FREE)
        models = models_of(profile)
        self.assertEqual(len(models), 2)
        options = {"folder": self.folder, "profile": profile, "book": BOOK, "environ": {}}
        found = memory_test(**options, ask=ask)
        self.assertEqual([m for m, _ in asked], [m for m in models for _ in range(2)])
        self.assertEqual({r.verdict for r in found.values()}, {"no_answer"})
        self.assertEqual(read_results(self.folder, self.data.sha256), found)
        self.assertEqual(read_results(self.folder, "other data"), {})
        self.assertNotIn("2026-09-11", asked[0][1])  # before these models were published
        self.assertIn("2026-11-06", asked[0][1])
        self.assertIn("2025-03-14", asked[1][1])

        self.memory("leak", model=models[0])
        memory_test(**options, ask=ask)
        kept = read_results(self.folder, self.data.sha256)
        self.assertEqual(kept[models[0]].verdict, "leak")
        self.assertEqual(weakest(kept, models), "leak")
        self.assertEqual(weakest(kept, [models[1]]), "no_answer")
        self.assertEqual(weakest(kept, [models[1], "another"]), "not_run")

    def test_a_paid_reply_is_kept_when_the_next_call_fails(self) -> None:
        asked: list[str] = []
        key = KeyStatus(limit_usd=10.0, remaining_usd=6.0, used_today_usd=0.0)
        options = {
            "folder": self.folder,
            "profile": fast(PAID),
            "book": BOOK,
            "environ": {"OPENROUTER_PERSONAL_API_KEY": SECRET},
            "max_usd": 0.15,
            "read_key": lambda _: key,
        }

        def breaks(_: str, prompt: str) -> str:
            asked.append(prompt)
            if len(asked) == 2:
                raise ConnectionError("down")
            return f"first {SECRET}"

        with self.assertRaises(ConnectionError):
            memory_test(**options, ask=breaks)
        text = (self.folder / "memory.jsonl").read_text()
        kinds = [json.loads(x)["kind"] for x in text.splitlines()]
        self.assertEqual(kinds, ["started", "reply", "started", "failed"])
        self.assertNotIn(SECRET, text)
        memory_test(**options, ask=breaks)
        self.assertEqual(len(asked), 3)
        self.assertEqual(asked[1], asked[2])

    def test_two_saved_replies_are_judged_without_a_new_call(self) -> None:
        key = KeyStatus(limit_usd=10.0, remaining_usd=6.0, used_today_usd=0.0)
        options = {
            "folder": self.folder,
            "profile": fast(PAID),
            "book": BOOK,
            "environ": {"OPENROUTER_PERSONAL_API_KEY": SECRET},
            "max_usd": 0.15,
            "read_key": lambda _: key,
        }
        memory_test(**options, ask=lambda *_: self.reply(list(CONTROL_DAYS), 12))
        path = self.folder / "memory.jsonl"
        lines = path.read_text().splitlines()
        self.assertEqual(json.loads(lines[-1])["kind"], "result")
        path.write_text("\n".join(lines[:-1]) + "\n")  # the computer stopped before the result
        with patch(MODEL, side_effect=no_network):
            found = memory_test(**options)
        self.assertEqual([r.verdict for r in found.values()], ["no_answer"])
        self.assertEqual(len(path.read_text().splitlines()), len(lines))

    def test_a_killed_memory_call_counts_as_money(self) -> None:
        model = models_of(fast(PAID))[0]
        row = {"schema_version": 1, "kind": "started", "model": model, "attempt": "a"}
        row |= {"key_left": 6.0, "max_loss": 0.15, "at": "x"}
        (self.folder / "memory.jsonl").write_text(json.dumps(row) + "\n")
        key = KeyStatus(limit_usd=10.0, remaining_usd=5.88, used_today_usd=0.0)
        with self.assertRaisesRegex(Refused, "money of this memory test is used"):
            memory_test(
                folder=self.folder,
                profile=fast(PAID),
                book=BOOK,
                environ={"OPENROUTER_PERSONAL_API_KEY": SECRET},
                max_usd=0.15,
                ask=lambda *_: "",
                read_key=lambda _: key,
            )
        self.assertEqual(lost_usd(row, None), 0.15)

    def test_the_paid_test_needs_a_total_and_an_accepted_key(self) -> None:
        options = {"folder": self.folder, "profile": fast(PAID), "book": BOOK}
        with self.assertRaisesRegex(Refused, "--max-usd"):
            memory_test(**options, environ={"OPENROUTER_PERSONAL_API_KEY": SECRET})
        with self.assertRaisesRegex(Refused, "not set"):
            memory_test(**options, environ={}, max_usd=0.1)
        rich = KeyStatus(limit_usd=500.0, remaining_usd=500.0, used_today_usd=0.0)
        with self.assertRaises(Refused):
            memory_test(
                **options,
                environ={"OPENROUTER_PERSONAL_API_KEY": SECRET},
                max_usd=0.1,
                read_key=lambda _: rich,
            )


if __name__ == "__main__":
    unittest.main()
