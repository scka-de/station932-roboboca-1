from __future__ import annotations

import json
import os
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

from evaluation.agent_runs import RunKey, load_runs
from forecast_log.records import SCHEMA_VERSION, ForecastRecord, LlmCall, LogEvent
from forecast_log.store import ForecastLogStore
from ops.dry_runs import load_study, main, next_pairs


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def _call(
    outcome: str = "ok",
    *,
    model: str = "openrouter/nvidia/nemotron-3-super-120b-a12b:free",
    attempt: int = 1,
    started_at: datetime | None = None,
) -> LlmCall:
    t0 = started_at or datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC)
    return LlmCall(
        role="forecast",
        member=0,
        member_try=1,
        model=model,
        response_model=model,
        provider="openrouter",
        link=0,
        attempt=attempt,
        started_at=_iso(t0),
        seconds=5.0,
        outcome=outcome,
        finish_reason="stop" if outcome == "ok" else None,
        http_status=200 if outcome == "ok" else 429,
        prompt_tokens=400,
        completion_tokens=150,
        reply_sha256="abc" if outcome == "ok" else None,
        error=None if outcome == "ok" else outcome,
    )


def _record(
    post_id: int,
    *,
    variant: str = "agent-nemotron-super",
    source_hash: str = "src-a",
    status: str = "ok",
    error: str | None = None,
    started_at: datetime | None = None,
    llm_calls: list[LlmCall] | None = None,
) -> ForecastRecord:
    t0 = started_at or datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=2)
    return ForecastRecord(
        schema_version=SCHEMA_VERSION,
        record_id=f"rec-{post_id}-{variant}",
        run_id=f"run-{post_id}-{variant}",
        variant=variant,
        account="main",
        config_hash="cfg-a",
        source_hash=source_hash,
        question_id=post_id,
        post_id=post_id,
        question_type="binary",
        question={"title": f"Post {post_id}"},
        already_forecasted=False,
        started_at=_iso(t0),
        predicted_at=_iso(t1) if status == "ok" else None,
        finished_at=_iso(t1),
        status=status,
        error=error,
        research=[],
        members=[],
        members_configured=1,
        members_used=1 if status == "ok" else 0,
        aggregation="agent" if status == "ok" else None,
        payload={"probability_yes": 0.5} if status == "ok" else None,
        payload_problems=[] if status == "ok" else None,
        publish=False,
        submit_status="dry_run",
        submitted_at=None,
        submit_error=None,
        comment_status="not_attempted",
        cost_usd=0.0,
        llm_calls=llm_calls if llm_calls is not None else [_call("ok", started_at=t0)],
    )


def _event(
    name: str,
    data: dict[str, Any] | None = None,
    *,
    at: datetime | None = None,
) -> LogEvent:
    t0 = at or datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC)
    return LogEvent(
        schema_version=SCHEMA_VERSION,
        at=_iso(t0),
        run_id="run-1",
        question_id=None,
        event=name,
        data=data or {},
    )


def _arg_value(cmd: Sequence[str], flag: str) -> str:
    idx = list(cmd).index(flag)
    return cmd[idx + 1]


def _post_from_url(url: str) -> int:
    return int(url.rstrip("/").rsplit("/", maxsplit=1)[-1])


class _FakeClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def __call__(self) -> datetime:
        return self.current

    def advance(self, minutes: float) -> None:
        self.current = self.current + timedelta(minutes=minutes)


def _write_existing_folder(
    root: Path,
    key: RunKey,
    *,
    record: ForecastRecord | None = None,
    events: list[LogEvent] | None = None,
    write_result: bool = True,
) -> Path:
    folder = root / key.folder()
    folder.mkdir(parents=True, exist_ok=True)
    if write_result:
        (folder / "result.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "profile": "agent-nemotron-super",
                    "started_at": "2026-12-25T10:00:00+00:00",
                    "finished_at": "2026-12-25T10:02:00+00:00",
                    "exit_code": 0,
                }
            ),
            encoding="utf-8",
        )
    store = ForecastLogStore(folder / "forecast_log")
    if record is not None:
        store.append_forecast(record)
    for ev in events or []:
        store.append_event(ev)
    return folder


class TestNextPairsAndStudy(unittest.TestCase):
    def test_single_pass_one_pair_alternates_arms(self) -> None:
        study = load_study()
        self.assertEqual(len(study.posts), 7)
        planned = next_pairs(study, [], passes=1, pair="nemotron")
        self.assertEqual(len(planned), 7)
        self.assertEqual([p.post_id for p in planned], list(study.posts))
        self.assertEqual(
            planned[0].arms,
            (("without", "agent-nemotron-super"), ("with", "agent-nemotron-early")),
        )
        self.assertEqual(
            planned[1].arms,
            (("with", "agent-nemotron-early"), ("without", "agent-nemotron-super")),
        )

    def test_pass_2_reverses_pairs_and_questions_and_flips_index_zero(self) -> None:
        study = load_study()
        planned = next_pairs(study, [], passes=2, pair=None)
        pass1 = [p for p in planned if p.pass_no == 1]
        pass2 = [p for p in planned if p.pass_no == 2]
        self.assertEqual([p.pair for p in pass1[:7]], ["nemotron"] * 7)
        self.assertEqual([p.pair for p in pass1[7:]], ["gemma"] * 7)
        self.assertEqual([p.pair for p in pass2[:7]], ["gemma"] * 7)
        self.assertEqual([p.pair for p in pass2[7:]], ["nemotron"] * 7)
        self.assertEqual([p.post_id for p in pass2[:7]], list(reversed(study.posts)))
        # Post at index 0 is last in pass 2, and (0 + 2) is even -> with first
        idx0_post = study.posts[0]
        p2_gemma_idx0 = next(p for p in pass2 if p.pair == "gemma" and p.post_id == idx0_post)
        self.assertEqual(p2_gemma_idx0.arms[0][0], "with")

    def test_half_pair_repeats_with_t2_and_refused_is_dropped(self) -> None:
        study = load_study()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Only arm 1 done for first post (runner died before arm 2)
            _write_existing_folder(
                root,
                RunKey(1, "nemotron", study.posts[0], 1, 1, "without"),
                record=_record(study.posts[0]),
                events=[_event("run_started"), _event("agent_finished", {"ok": True})],
            )
            # Second post refused
            _write_existing_folder(
                root,
                RunKey(1, "nemotron", study.posts[1], 1, 1, "with"),
                record=_record(
                    study.posts[1],
                    status="failed",
                    error="PublishNotAllowed: group",
                    llm_calls=[],
                ),
                events=[_event("run_started")],
            )
            runs = load_runs(root)
            planned = next_pairs(study, runs, passes=1, pair="nemotron")
            self.assertEqual(len(planned), 6)
            self.assertEqual(planned[0].post_id, study.posts[0])
            self.assertEqual(planned[0].pair_try, 2)
            self.assertEqual(len(planned[0].arms), 2)
            self.assertNotIn(study.posts[1], [p.post_id for p in planned])


class TestDryRunsRunner(unittest.TestCase):
    def _valid_profiles(self) -> set[str]:
        study = load_study()
        out: set[str] = set()
        for spec in study.pairs:
            out.add(spec.without_profile)
            out.add(spec.with_profile)
        return out

    def _assert_command_valid(self, cmd: Sequence[str]) -> None:
        self.assertNotIn("--publish", cmd)
        self.assertIn(_arg_value(cmd, "--profile"), self._valid_profiles())
        bot_path = Path(cmd[1])
        self.assertTrue(bot_path.is_absolute())
        self.assertEqual(bot_path.name, "run_bot.py")

    def test_first_arm_no_quota_skips_second_and_continues_with_gemma(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock(datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC))
            cmds: list[list[str]] = []

            def fake_bot(
                cmd: Sequence[str], out: Path, env: Mapping[str, str], *, limit_s: float = 0
            ) -> int:
                self._assert_command_valid(cmd)
                cmds.append(list(cmd))
                profile = _arg_value(cmd, "--profile")
                post_id = _post_from_url(_arg_value(cmd, "--url"))
                log_dir = Path(_arg_value(cmd, "--log-dir"))
                store = ForecastLogStore(log_dir)
                store.append_event(_event("run_started", at=clock()))
                if "nemotron" in profile:
                    store.append_forecast(
                        _record(
                            post_id,
                            variant=profile,
                            status="failed",
                            error="daily quota",
                            started_at=clock(),
                            llm_calls=[_call("daily_quota", started_at=clock())],
                        )
                    )
                else:
                    store.append_forecast(
                        _record(
                            post_id,
                            variant=profile,
                            status="ok",
                            started_at=clock(),
                            llm_calls=[
                                _call("ok", model="gemini/gemma-4-31b-it", started_at=clock())
                            ],
                        )
                    )
                    store.append_event(_event("agent_finished", {"ok": True}, at=clock()))
                out.write_text("bot output\n", encoding="utf-8")
                clock.advance(1.0)
                return 0

            lines: list[str] = []
            rc = main(
                ["--dir", str(root), "--max-minutes", "200"],
                run_bot=fake_bot,
                now=clock,
                echo=lines.append,
                load_dotenv_file=False,
            )
            self.assertEqual(rc, 0)
            nemotron_cmds = [c for c in cmds if "nemotron" in _arg_value(c, "--profile")]
            gemma_cmds = [c for c in cmds if "free" in _arg_value(c, "--profile")]
            self.assertEqual(len(nemotron_cmds), 1)
            self.assertEqual(len(gemma_cmds), 14)

    def test_openrouter_daily_cap_today_vs_yesterday(self) -> None:
        study = load_study()
        today = datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC)
        yesterday = datetime(2026, 12, 24, 23, 30, 0, tzinfo=UTC)

        for count_calls, call_dt, expect_started in (
            (33, today, False),
            (32, today, True),
            (33, yesterday, True),
        ):
            with self.subTest(count_calls=count_calls, call_dt=call_dt):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    # Pre-populate one folder (not a complete pair) with count_calls OpenRouter calls
                    _write_existing_folder(
                        root,
                        RunKey(1, "nemotron", study.posts[0], 1, 1, "without"),
                        record=_record(
                            study.posts[0],
                            started_at=call_dt,
                            llm_calls=[_call("ok", started_at=call_dt) for _ in range(count_calls)],
                        ),
                        events=[_event("run_started", at=call_dt)],
                    )
                    clock = _FakeClock(today)
                    ran: list[list[str]] = []

                    def fake_bot(
                        cmd: Sequence[str],
                        out: Path,
                        env: Mapping[str, str],
                        *,
                        limit_s: float = 0,
                        _ran: list[list[str]] = ran,
                        _clock: _FakeClock = clock,
                    ) -> int:
                        self._assert_command_valid(cmd)
                        _ran.append(list(cmd))
                        profile = _arg_value(cmd, "--profile")
                        post_id = _post_from_url(_arg_value(cmd, "--url"))
                        store = ForecastLogStore(Path(_arg_value(cmd, "--log-dir")))
                        store.append_event(_event("run_started", at=_clock()))
                        store.append_forecast(
                            _record(
                                post_id,
                                variant=profile,
                                started_at=_clock(),
                                llm_calls=[_call("ok", started_at=_clock())],
                            )
                        )
                        store.append_event(_event("agent_finished", {"ok": True}, at=_clock()))
                        out.write_text("ok\n", encoding="utf-8")
                        return 0

                    rc = main(
                        [
                            "--pair",
                            "nemotron",
                            "--dir",
                            str(root),
                            "--max-openrouter-calls",
                            "40",
                        ],
                        run_bot=fake_bot,
                        now=clock,
                        echo=lambda _: None,
                        load_dotenv_file=False,
                    )
                    self.assertEqual(rc, 0)
                    if expect_started:
                        self.assertGreater(len(ran), 0)
                    else:
                        self.assertEqual(len(ran), 0)

    def test_max_minutes_stops_after_two_pairs_with_exit_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock(datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC))
            starts_min: list[float] = []
            t0 = clock()

            def fake_bot(
                cmd: Sequence[str], out: Path, env: Mapping[str, str], *, limit_s: float = 0
            ) -> int:
                self._assert_command_valid(cmd)
                starts_min.append((clock() - t0).total_seconds() / 60.0)
                profile = _arg_value(cmd, "--profile")
                post_id = _post_from_url(_arg_value(cmd, "--url"))
                store = ForecastLogStore(Path(_arg_value(cmd, "--log-dir")))
                store.append_event(_event("run_started", at=clock()))
                store.append_forecast(
                    _record(
                        post_id,
                        variant=profile,
                        started_at=clock(),
                        llm_calls=[_call("ok", model="gemini/gemma-4-31b-it", started_at=clock())],
                    )
                )
                store.append_event(_event("agent_finished", {"ok": True}, at=clock()))
                out.write_text("ok\n", encoding="utf-8")
                clock.advance(6.0)
                return 0

            rc = main(
                ["--pair", "gemma", "--max-minutes", "70", "--dir", str(root)],
                run_bot=fake_bot,
                now=clock,
                echo=lambda _: None,
                load_dotenv_file=False,
            )
            self.assertEqual(rc, 0)
            # Pair 1 starts at 0 and 6 min; pair 2 starts at 12 and 18 min; stops at 24 > 20
            self.assertEqual(starts_min, [0.0, 6.0, 12.0, 18.0])

    def test_money_alarm_stops_immediately_and_blocks_second_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock(datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC))
            calls_seen: list[list[str]] = []

            def fake_bot(
                cmd: Sequence[str], out: Path, env: Mapping[str, str], *, limit_s: float = 0
            ) -> int:
                self._assert_command_valid(cmd)
                calls_seen.append(list(cmd))
                profile = _arg_value(cmd, "--profile")
                post_id = _post_from_url(_arg_value(cmd, "--url"))
                store = ForecastLogStore(Path(_arg_value(cmd, "--log-dir")))
                store.append_event(_event("run_started", at=clock()))
                store.append_event(_event("money_alarm", {"model": "openrouter/paid"}, at=clock()))
                store.append_forecast(_record(post_id, variant=profile, started_at=clock()))
                out.write_text("alarm\n", encoding="utf-8")
                return 0

            lines1: list[str] = []
            rc1 = main(
                ["--pair", "nemotron", "--dir", str(root)],
                run_bot=fake_bot,
                now=clock,
                echo=lines1.append,
                load_dotenv_file=False,
            )
            self.assertEqual(rc1, 1)
            self.assertEqual(len(calls_seen), 1)
            self.assertIn("Check billing, then continue with a new --dir.", lines1)
            self.assertFalse(any(line.startswith("Continue with:") for line in lines1))

            # Second start refuses before running anything and does not suggest same --dir
            lines2: list[str] = []
            rc2 = main(
                ["--pair", "nemotron", "--dir", str(root)],
                run_bot=fake_bot,
                now=clock,
                echo=lines2.append,
                load_dotenv_file=False,
            )
            self.assertEqual(rc2, 1)
            self.assertEqual(len(calls_seen), 1)
            self.assertIn("Check billing, then continue with a new --dir.", lines2)
            self.assertFalse(any(line.startswith("Continue with:") for line in lines2))

    def test_exit_codes_2_and_3_and_two_not_started_stop_with_exit_1(self) -> None:
        # Exit codes 2 and 3 both stop immediately after one run
        for code in (2, 3):
            with self.subTest(code=code):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    clock = _FakeClock(datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC))
                    seen: list[int] = []

                    def fake_bad_exit(
                        cmd: Sequence[str],
                        out: Path,
                        env: Mapping[str, str],
                        *,
                        limit_s: float = 0,
                        _code: int = code,
                        _seen: list[int] = seen,
                    ) -> int:
                        self._assert_command_valid(cmd)
                        _seen.append(_code)
                        out.write_text("bad config\n", encoding="utf-8")
                        return _code

                    rc = main(
                        ["--pair", "gemma", "--dir", str(root)],
                        run_bot=fake_bad_exit,
                        now=clock,
                        echo=lambda _: None,
                        load_dotenv_file=False,
                    )
                    self.assertEqual(rc, 1)
                    self.assertEqual(len(seen), 1)

        # not_started on two different questions
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock(datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC))
            seen_posts: list[int] = []

            def fake_not_started(
                cmd: Sequence[str], out: Path, env: Mapping[str, str], *, limit_s: float = 0
            ) -> int:
                self._assert_command_valid(cmd)
                seen_posts.append(_post_from_url(_arg_value(cmd, "--url")))
                out.write_text("crash before run_started\n", encoding="utf-8")
                return 1

            rc = main(
                ["--pair", "gemma", "--dir", str(root)],
                run_bot=fake_not_started,
                now=clock,
                echo=lambda _: None,
                load_dotenv_file=False,
            )
            self.assertEqual(rc, 1)
            self.assertEqual(len(seen_posts), 2)
            self.assertEqual(len(set(seen_posts)), 2)

    def test_keyboard_interrupt_leaves_no_result_deletes_raw_and_prints_reminder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock(datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC))
            captured_raw: list[Path] = []

            def fake_interrupt(
                cmd: Sequence[str], out: Path, env: Mapping[str, str], *, limit_s: float = 0
            ) -> int:
                self._assert_command_valid(cmd)
                captured_raw.append(out)
                out.write_text("partial output\n", encoding="utf-8")
                raise KeyboardInterrupt

            lines: list[str] = []
            rc = main(
                ["--pair", "gemma", "--dir", str(root)],
                run_bot=fake_interrupt,
                now=clock,
                echo=lines.append,
                load_dotenv_file=False,
            )
            self.assertEqual(rc, 1)
            self.assertEqual(len(captured_raw), 1)
            self.assertFalse(captured_raw[0].exists())
            self.assertFalse(captured_raw[0].parent.exists())

            folders = [p for p in root.iterdir() if p.is_dir()]
            self.assertEqual(len(folders), 1)
            self.assertFalse((folders[0] / "result.json").exists())
            runs = load_runs(root)
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0].outcome, "interrupted")
            self.assertIn(
                "If you paused the unattended bot, turn it on again: BOT_ENABLED=true",
                lines,
            )

    def test_secret_redacted_from_output_txt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock(datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC))
            secret = "sk-or-v1-invented-super-secret-value-987654321"

            def fake_leaky_bot(
                cmd: Sequence[str], out: Path, env: Mapping[str, str], *, limit_s: float = 0
            ) -> int:
                self._assert_command_valid(cmd)
                profile = _arg_value(cmd, "--profile")
                post_id = _post_from_url(_arg_value(cmd, "--url"))
                store = ForecastLogStore(Path(_arg_value(cmd, "--log-dir")))
                store.append_event(_event("run_started", at=clock()))
                store.append_forecast(
                    _record(
                        post_id,
                        variant=profile,
                        started_at=clock(),
                        llm_calls=[_call("ok", model="gemini/gemma-4-31b-it", started_at=clock())],
                    )
                )
                store.append_event(_event("agent_finished", {"ok": True}, at=clock()))
                out.write_text(f"headers leaked: {secret}\n", encoding="utf-8")
                clock.advance(60.0)  # stop after first pair
                return 0

            with patch.dict(os.environ, {"OPENROUTER_API_KEY": secret}, clear=False):
                rc = main(
                    ["--pair", "gemma", "--max-minutes", "70", "--dir", str(root)],
                    run_bot=fake_leaky_bot,
                    now=clock,
                    echo=lambda _: None,
                    load_dotenv_file=False,
                )
            self.assertEqual(rc, 0)
            output_files = list(root.glob("*/output.txt"))
            self.assertEqual(len(output_files), 2)
            for out_file in output_files:
                text = out_file.read_text(encoding="utf-8")
                self.assertNotIn(secret, text)
                self.assertIn("REDACTED", text)

    def test_refused_question_skips_second_arm_and_does_not_return(self) -> None:
        study = load_study()
        refused_post = study.posts[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock(datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC))
            seen: list[tuple[str, int, float | None]] = []

            def fake_bot(
                cmd: Sequence[str],
                out: Path,
                env: Mapping[str, str],
                *,
                limit_s: float = 0,
            ) -> int:
                self._assert_command_valid(cmd)
                profile = _arg_value(cmd, "--profile")
                post_id = _post_from_url(_arg_value(cmd, "--url"))
                seen.append((profile, post_id, limit_s))
                store = ForecastLogStore(Path(_arg_value(cmd, "--log-dir")))
                store.append_event(_event("run_started", at=clock()))
                if post_id == refused_post:
                    store.append_forecast(
                        _record(
                            post_id,
                            variant=profile,
                            status="failed",
                            error="PublishNotAllowed: group question",
                            started_at=clock(),
                            llm_calls=[],
                        )
                    )
                else:
                    store.append_forecast(
                        _record(
                            post_id,
                            variant=profile,
                            status="ok",
                            started_at=clock(),
                            llm_calls=[
                                _call("ok", model="gemini/gemma-4-31b-it", started_at=clock())
                            ],
                        )
                    )
                    store.append_event(_event("agent_finished", {"ok": True}, at=clock()))
                out.write_text("ok\n", encoding="utf-8")
                return 0

            rc = main(
                ["--dir", str(root), "--max-minutes", "200"],
                run_bot=fake_bot,
                now=clock,
                echo=lambda _: None,
                load_dotenv_file=False,
            )
            self.assertEqual(rc, 0)
            # Every call received limit_s=1500
            self.assertTrue(all(lim == 1500 for _, _, lim in seen))
            # Refused post ran once (first arm of nemotron), never ran second arm or gemma
            refused_calls = [item for item in seen if item[1] == refused_post]
            self.assertEqual(len(refused_calls), 1)
            # And next_pairs does not schedule it again
            self.assertNotIn(
                refused_post,
                [p.post_id for p in next_pairs(study, load_runs(root), passes=2, pair=None)],
            )

    def test_failed_progress_line_uses_agent_finished_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock(datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC))

            def fake_bot(
                cmd: Sequence[str], out: Path, env: Mapping[str, str], *, limit_s: float = 0
            ) -> int:
                self._assert_command_valid(cmd)
                profile = _arg_value(cmd, "--profile")
                post_id = _post_from_url(_arg_value(cmd, "--url"))
                store = ForecastLogStore(Path(_arg_value(cmd, "--log-dir")))
                store.append_event(_event("run_started", at=clock()))
                store.append_forecast(
                    _record(
                        post_id,
                        variant=profile,
                        status="failed",
                        error="ExceptionGroup: 1 sub-exceptions -> All 1 research reports/predictions failed",
                        started_at=clock(),
                    )
                )
                store.append_event(
                    _event(
                        "agent_finished",
                        {"ok": False, "error": "DeadlineExceeded: Pacing wait"},
                        at=clock(),
                    )
                )
                out.write_text("failed\n", encoding="utf-8")
                clock.advance(60.0)
                return 0

            lines: list[str] = []
            rc = main(
                ["--pair", "gemma", "--max-minutes", "70", "--dir", str(root)],
                run_bot=fake_bot,
                now=clock,
                echo=lines.append,
                load_dotenv_file=False,
            )
            self.assertEqual(rc, 0)
            progress = [line for line in lines if line.startswith("[1/")]
            self.assertEqual(len(progress), 1)
            self.assertIn("error=DeadlineExceeded: Pacing wait", progress[0])
            self.assertNotIn("ExceptionGroup:", progress[0])

    def test_load_dotenv_called_before_bot_starts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock(datetime(2026, 12, 25, 10, 0, 0, tzinfo=UTC))
            order: list[str] = []

            def fake_load_dotenv() -> bool:
                order.append("load_dotenv")
                return True

            def fake_bot(
                cmd: Sequence[str], out: Path, env: Mapping[str, str], *, limit_s: float = 0
            ) -> int:
                order.append("run_bot")
                out.write_text("stop\n", encoding="utf-8")
                return 2

            with patch("ops.dry_runs.dotenv.load_dotenv", side_effect=fake_load_dotenv):
                rc = main(
                    ["--pair", "gemma", "--dir", str(root)],
                    run_bot=fake_bot,
                    now=clock,
                    echo=lambda _: None,
                    load_dotenv_file=True,
                )
            self.assertEqual(rc, 1)
            self.assertEqual(order, ["load_dotenv", "run_bot"])


if __name__ == "__main__":
    unittest.main()
