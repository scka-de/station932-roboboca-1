from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from bot_runtime.profiles import (
    ProfileError,
    check_runnable,
    differences,
    load_profiles,
    operation_settings,
    paid_key_name,
    required_members,
    run_metadata,
    short_hash,
    strategy_identity,
)
from bot_runtime.settings import ModelLink

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_PROFILES_PATH = REPO_ROOT / "bot_profiles.toml"


def write_profiles_with_default(dest: Path, default_name: str, *, fast: bool = False) -> Path:
    """Copy `bot_profiles.toml` to `dest` with `default_profile = default_name`, failing if unreplaced."""
    import re

    raw = REAL_PROFILES_PATH.read_text(encoding="utf-8")
    edited, count = re.subn(
        r'^default_profile\s*=\s*"[^"]+"',
        f'default_profile = "{default_name}"',
        raw,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise AssertionError(
            f"Expected 1 default_profile line in {REAL_PROFILES_PATH}, got {count}"
        )
    if fast:
        edited = edited.replace("min_interval_s = 2.2", "min_interval_s = 0.0").replace(
            "tokens_per_minute = 14400", "# tokens_per_minute removed for fast test"
        )
    dest.write_text(edited, encoding="utf-8")
    return dest


_CAP_NAMES = ("max_usd_per_question", "max_usd_per_run", "max_usd_per_day", "max_key_limit_usd")


def _with_paid_state(text: str, *, approved: bool, caps: tuple[str, str, str, str]) -> str:
    """Return the profiles text with the four caps and the approval of `glm-53` set to known values.

    Works whatever the shipped file holds, so tests stay valid after the owner
    unlocks the paid model or changes a cap.
    """
    import re

    edits = [
        (rf"^{name}\s*=\s*[0-9.]+", f"{name} = {usd}")
        for name, usd in zip(_CAP_NAMES, caps, strict=True)
    ]
    edits.append(
        (
            r"(^\[models\.glm-53\]\n(?:(?!\[).*\n)*?approved\s*=\s*)(?:true|false)",
            rf"\g<1>{str(approved).lower()}",
        )
    )
    for pattern, new in edits:
        text, count = re.subn(pattern, new, text, flags=re.MULTILINE)
        if count != 1:
            raise AssertionError(f"Expected 1 match of {pattern!r} in the profiles, got {count}")
    return text


def write_locked_profiles(dest: Path) -> Path:
    """Copy `bot_profiles.toml` with `glm-53` not approved and all four caps at 0."""
    text = REAL_PROFILES_PATH.read_text(encoding="utf-8")
    locked = _with_paid_state(text, approved=False, caps=("0.0", "0.0", "0.0", "0.0"))
    dest.write_text(locked, encoding="utf-8")
    return dest


def write_paid_profiles(
    dest: Path, *, replacements: tuple[tuple[str, str], ...] = (), fast: bool = False
) -> Path:
    """Copy `bot_profiles.toml` with the paid profile switched on, as the owner would do it.

    Approves `glm-53`, sets caps of 0.50 / 1.50 / 4.00 / 10.00 and makes
    `agent-glm-53-careful` the default, then applies `replacements`.
    """
    text = write_profiles_with_default(dest, "agent-glm-53-careful", fast=fast).read_text(
        encoding="utf-8"
    )
    text = _with_paid_state(text, approved=True, caps=("0.50", "1.50", "4.00", "10.00"))
    for old, new in replacements:
        if text.count(old) < 1:
            raise AssertionError(f"Text not found in the profiles: {old!r}")
        text = text.replace(old, new)
    dest.write_text(text, encoding="utf-8")
    return dest


BASE_TOML = """
schema_version = 1
default_profile = "base"

[spending]
max_usd_per_run = 0.0
max_usd_per_day = 0.0

[models.m1]
model = "gemini/gemma-4-31b-it"
access = "free"
approved = true
limit_group = "gemini/gemma-4-31b-it"
timeout_s = 120
attempts = 3
min_interval_s = 2.2
tokens_per_minute = 14400
retry_in_rounds = true

[models.m2]
model = "gemini/gemma-4-26b-a4b-it"
access = "free"
approved = true
limit_group = "gemini/gemma-4-26b-a4b-it"
timeout_s = 120
attempts = 3
min_interval_s = 2.2
tokens_per_minute = 14400
retry_in_rounds = true

[models.or1]
model = "openrouter/google/gemma-4-31b-it:free"
access = "free"
approved = true
limit_group = "openrouter:free"
timeout_s = 120
attempts = 2
min_interval_s = 3.5
retry_in_rounds = false

[profiles.base]
description = "Base profile"
forecast = ["m1", "m2", "or1"]
parser = ["m2", "m1", "or1"]
researcher = "no_research"
members = 5
forecast_temperature = 0.3
parser_temperature = 0.0
"""


class TestProfiles(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.fake_keys = {
            "GEMINI_API_KEY": "fake-gemini-key-12345678",
            "OPENROUTER_API_KEY": "fake-openrouter-key-12345678",
            "FRED_API_KEY": "fake-fred-key-12345678",
            "TAVILY_API_KEY": "fake-tavily-key-12345678",
        }

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_toml(self, text: str, name: str = "profiles.toml") -> Path:
        p = self.tmp_path / name
        p.write_text(text, encoding="utf-8")
        return p

    def test_default_profile_matches_baseline_settings(self) -> None:
        book = load_profiles(REAL_PROFILES_PATH)
        self.assertIn(book.default_profile, ("agent-free-careful", "agent-glm-53-careful"))
        prof = book.profiles["baseline-noresearch"]

        expected_forecast = (
            ModelLink(
                model="gemini/gemma-4-31b-it",
                limit_group="gemini/gemma-4-31b-it",
                timeout_s=120.0,
                attempts=3,
                min_interval_s=2.2,
                tokens_per_minute=14_400,
                key="gemma-31b",
                access="free",
                funding=None,
                retry_in_rounds=True,
                send_temperature=True,
                max_output_tokens=None,
                max_input_usd_per_m=0.0,
                max_output_usd_per_m=0.0,
            ),
            ModelLink(
                model="gemini/gemma-4-26b-a4b-it",
                limit_group="gemini/gemma-4-26b-a4b-it",
                timeout_s=120.0,
                attempts=3,
                min_interval_s=2.2,
                tokens_per_minute=14_400,
                key="gemma-26b",
                access="free",
                funding=None,
                retry_in_rounds=True,
                send_temperature=True,
                max_output_tokens=None,
                max_input_usd_per_m=0.0,
                max_output_usd_per_m=0.0,
            ),
            ModelLink(
                model="openrouter/google/gemma-4-31b-it:free",
                limit_group="openrouter:free",
                timeout_s=120.0,
                attempts=2,
                min_interval_s=3.5,
                tokens_per_minute=None,
                key="gemma-31b-or",
                access="free",
                funding=None,
                retry_in_rounds=False,
                send_temperature=True,
                max_output_tokens=None,
                max_input_usd_per_m=0.0,
                max_output_usd_per_m=0.0,
            ),
        )
        expected_parser = (
            ModelLink(
                model="gemini/gemma-4-26b-a4b-it",
                limit_group="gemini/gemma-4-26b-a4b-it",
                timeout_s=120.0,
                attempts=3,
                min_interval_s=2.2,
                tokens_per_minute=14_400,
                key="gemma-26b",
                access="free",
                funding=None,
                retry_in_rounds=True,
                send_temperature=True,
                max_output_tokens=None,
                max_input_usd_per_m=0.0,
                max_output_usd_per_m=0.0,
            ),
            ModelLink(
                model="gemini/gemma-4-31b-it",
                limit_group="gemini/gemma-4-31b-it",
                timeout_s=120.0,
                attempts=3,
                min_interval_s=2.2,
                tokens_per_minute=14_400,
                key="gemma-31b",
                access="free",
                funding=None,
                retry_in_rounds=True,
                send_temperature=True,
                max_output_tokens=None,
                max_input_usd_per_m=0.0,
                max_output_usd_per_m=0.0,
            ),
            ModelLink(
                model="openrouter/google/gemma-4-26b-a4b-it:free",
                limit_group="openrouter:free",
                timeout_s=120.0,
                attempts=2,
                min_interval_s=3.5,
                tokens_per_minute=None,
                key="gemma-26b-or",
                access="free",
                funding=None,
                retry_in_rounds=False,
                send_temperature=True,
                max_output_tokens=None,
                max_input_usd_per_m=0.0,
                max_output_usd_per_m=0.0,
            ),
        )
        self.assertEqual(prof.forecast, expected_forecast)
        self.assertEqual(prof.parser, expected_parser)
        self.assertEqual(prof.researcher, "no_research")
        self.assertEqual(prof.members, 5)
        self.assertEqual(prof.forecast_temperature, 0.3)
        self.assertEqual(prof.parser_temperature, 0.0)

    def test_shipped_profiles_load_and_check_runnable(self) -> None:
        load_profiles(REAL_PROFILES_PATH)
        book = load_profiles(write_locked_profiles(self.tmp_path / "locked.toml"))
        self.assertEqual(len(book.profiles), 20)
        runnable = [
            name for name in book.profiles if not check_runnable(book, name, self.fake_keys)
        ]
        self.assertEqual(
            set(runnable),
            {
                "baseline-noresearch",
                "gemma-31b-only",
                "gemma-26b-only",
                "nemotron-only",
                "free-wide",
                "agent-free",
                "agent-nemotron",
                "gemini-36-flash-only",
                "agent-gemini-flash",
                "agent-nemotron-super",
                "agent-free-methods",
                "agent-free-second",
                "agent-nemotron-methods",
                "agent-nemotron-second",
                "agent-free-early",
                "agent-nemotron-early",
                "agent-free-careful",
            },
        )

        for paid_name in ("glm-53-flash-only", "free-then-paid", "agent-glm-53-careful"):
            reasons = check_runnable(book, paid_name, self.fake_keys)
            self.assertTrue(any("not approved" in r for r in reasons))
            self.assertTrue(any("paid models are locked" in r for r in reasons))

        # Missing keys reported without exposing values
        missing_reasons = check_runnable(book, "baseline-noresearch", {})
        self.assertIn("missing provider key GEMINI_API_KEY", missing_reasons)
        self.assertIn("missing provider key OPENROUTER_API_KEY", missing_reasons)

    def test_missing_file_raises_profile_error(self) -> None:
        with self.assertRaises(ProfileError) as ctx:
            load_profiles(self.tmp_path / "does-not-exist.toml")
        self.assertTrue(ctx.exception.problems)

    def test_typo_and_multiple_problems_all_collected(self) -> None:
        bad = BASE_TOML.replace("attempts = 3", "atempts = 3", 1)
        p = self._write_toml(bad, "typo.toml")
        with self.assertRaises(ProfileError) as ctx:
            load_profiles(p)
        joined = "\n".join(ctx.exception.problems)
        self.assertIn("atempts", joined)

        bad2 = (
            BASE_TOML
            + """
[profiles.Bad_Name]
description = "bad"
forecast = ["nonexistent"]
parser = ["m1"]
researcher = "no_research"
members = 5
forecast_temperature = 0.3
parser_temperature = 0.0
"""
        )
        p2 = self._write_toml(bad2, "two_problems.toml")
        with self.assertRaises(ProfileError) as ctx2:
            load_profiles(p2)
        joined2 = "\n".join(ctx2.exception.problems)
        self.assertIn("Bad_Name", joined2)
        self.assertIn("nonexistent", joined2)
        self.assertGreaterEqual(len(ctx2.exception.problems), 2)

    def test_paid_model_called_free_rejected(self) -> None:
        bad = BASE_TOML.replace(
            'model = "openrouter/google/gemma-4-31b-it:free"',
            'model = "openrouter/z-ai/glm-5.3-flash"',
        )
        with self.assertRaises(ProfileError):
            load_profiles(self._write_toml(bad, "paid_as_free.toml"))

    def test_shared_limit_group_free_and_paid_rejected(self) -> None:
        bad = (
            BASE_TOML
            + """
[models.paid1]
model = "openrouter/z-ai/glm-5.3-flash"
access = "paid"
funding = "personal"
approved = false
limit_group = "openrouter:free"
timeout_s = 120
attempts = 2
min_interval_s = 3.5
retry_in_rounds = false
max_output_tokens = 8000
max_input_usd_per_m = 0.15
max_output_usd_per_m = 0.75
"""
        )
        with self.assertRaises(ProfileError) as ctx:
            load_profiles(self._write_toml(bad, "shared_group.toml"))
        self.assertTrue(any("limit_group" in msg for msg in ctx.exception.problems))

    def test_same_model_under_two_keys_and_duplicate_in_chain(self) -> None:
        ok_toml = (
            BASE_TOML
            + """
[models.m1_short]
model = "gemini/gemma-4-31b-it"
access = "free"
approved = true
limit_group = "gemini/gemma-4-31b-it"
timeout_s = 120
attempts = 3
min_interval_s = 2.2
tokens_per_minute = 14400
retry_in_rounds = true
max_output_tokens = 4000

[profiles.short]
description = "Uses shorter output limit"
forecast = ["m1_short"]
parser = ["m2"]
researcher = "no_research"
members = 5
forecast_temperature = 0.3
parser_temperature = 0.0
"""
        )
        book = load_profiles(self._write_toml(ok_toml, "two_keys_ok.toml"))
        self.assertEqual(book.profiles["short"].forecast[0].max_output_tokens, 4000)

        dup_toml = ok_toml.replace('forecast = ["m1_short"]', 'forecast = ["m1", "m1_short"]')
        with self.assertRaises(ProfileError) as ctx:
            load_profiles(self._write_toml(dup_toml, "dup_chain.toml"))
        self.assertTrue(any("more than once" in msg for msg in ctx.exception.problems))

    def test_reachability_bounds(self) -> None:
        def make_chain_toml(n_links: int, attempts_list: list[int]) -> str:
            parts = [
                'schema_version = 1\ndefault_profile = "p"\n'
                "[spending]\nmax_usd_per_run = 0.0\nmax_usd_per_day = 0.0\n"
            ]
            keys = []
            for idx in range(n_links):
                k = f"m{idx}"
                keys.append(k)
                parts.append(
                    f'[models.{k}]\nmodel = "gemini/gemma-4-{idx}b-it"\naccess = "free"\n'
                    f'approved = true\nlimit_group = "g{idx}"\ntimeout_s = 120\n'
                    f"attempts = {attempts_list[idx]}\nmin_interval_s = 1.0\nretry_in_rounds = true\n"
                )
            keys_str = ", ".join(f'"{k}"' for k in keys)
            parts.append(
                f'[profiles.p]\ndescription = "d"\nforecast = [{keys_str}]\n'
                f'parser = ["m0"]\nresearcher = "no_research"\nmembers = 5\n'
                "forecast_temperature = 0.3\nparser_temperature = 0.0\n"
            )
            return "\n".join(parts)

        # 3x120 (200) + 3x120 (200) + last -> 400 valid
        load_profiles(self._write_toml(make_chain_toml(3, [3, 3, 2]), "reach_400.toml"))
        # 3x120 (200) + 3x120 (200) + 2x120 (200) + last -> 600 valid
        load_profiles(self._write_toml(make_chain_toml(4, [3, 3, 2, 2]), "reach_600.toml"))
        # Five links of 3x120 -> prior sum 800 > 600 error
        with self.assertRaises(ProfileError) as ctx:
            load_profiles(self._write_toml(make_chain_toml(5, [3, 3, 3, 3, 3]), "reach_800.toml"))
        self.assertTrue(any("unreachable" in msg for msg in ctx.exception.problems))

    def test_operation_and_strategy_hashes_and_send_temperature_false(self) -> None:
        base_paid = """
schema_version = 1
default_profile = "p"

[spending]
max_usd_per_run = 0.10
max_usd_per_day = 0.50

[models.m1]
model = "openrouter/z-ai/glm-5.3-flash"
access = "paid"
funding = "personal"
approved = true
limit_group = "openrouter:personal"
timeout_s = 120
attempts = 3
min_interval_s = 0.5
retry_in_rounds = true
send_temperature = true
max_output_tokens = 8000
max_input_usd_per_m = 0.15
max_output_usd_per_m = 0.60

[models.m2]
model = "gemini/gemma-4-26b-a4b-it"
access = "free"
approved = true
limit_group = "gemini/gemma-4-26b-a4b-it"
timeout_s = 120
attempts = 3
min_interval_s = 2.2
retry_in_rounds = true

[profiles.p]
description = "d"
forecast = ["m1", "m2"]
parser = ["m2"]
researcher = "no_research"
members = 5
forecast_temperature = 0.3
parser_temperature = 0.0
"""
        b0 = load_profiles(self._write_toml(base_paid, "b0.toml"))
        id0 = strategy_identity(b0.profiles["p"])
        op0 = short_hash(operation_settings(b0, b0.profiles["p"]))
        meta0 = run_metadata(b0, b0.profiles["p"])
        self.assertEqual(meta0["operation_hash"], op0)

        # Operation changes keep identity equal and change operation_hash
        op_mutations = [
            ("timeout_s = 120", "timeout_s = 60"),
            ("attempts = 3", "attempts = 2"),
            ("min_interval_s = 0.5", "min_interval_s = 1.5"),
            ('limit_group = "openrouter:personal"', 'limit_group = "openrouter:other"'),
            ("retry_in_rounds = true", "retry_in_rounds = false"),
            ("max_input_usd_per_m = 0.15", "max_input_usd_per_m = 0.20"),
            ('funding = "personal"', 'funding = "metaculus_credits"'),
            ("max_usd_per_run = 0.10", "max_usd_per_run = 0.25"),
        ]
        for idx, (old, new) in enumerate(op_mutations):
            mutated = load_profiles(
                self._write_toml(base_paid.replace(old, new, 1), f"op_{idx}.toml")
            )
            self.assertEqual(strategy_identity(mutated.profiles["p"]), id0)
            self.assertNotEqual(short_hash(operation_settings(mutated, mutated.profiles["p"])), op0)

        # Strategy changes alter identity
        strat_mutations = [
            ('forecast = ["m1", "m2"]', 'forecast = ["m2", "m1"]'),
            ('model = "gemini/gemma-4-26b-a4b-it"', 'model = "gemini/gemma-4-31b-it"'),
            ("forecast_temperature = 0.3", "forecast_temperature = 0.7"),
            ("members = 5", "members = 3"),
            ("max_output_tokens = 8000", "max_output_tokens = 4000"),
            ("send_temperature = true", "send_temperature = false"),
        ]
        for idx, (old, new) in enumerate(strat_mutations):
            mutated = load_profiles(
                self._write_toml(base_paid.replace(old, new, 1), f"strat_{idx}.toml")
            )
            self.assertNotEqual(strategy_identity(mutated.profiles["p"]), id0)

        # When send_temperature is false everywhere, changing temperatures does not change identity
        no_temp_a = base_paid.replace("send_temperature = true", "send_temperature = false")
        no_temp_a = no_temp_a.replace(
            "retry_in_rounds = true\n\n[profiles.p]",
            "retry_in_rounds = true\nsend_temperature = false\n\n[profiles.p]",
        )
        no_temp_b = no_temp_a.replace(
            "forecast_temperature = 0.3", "forecast_temperature = 0.9"
        ).replace("parser_temperature = 0.0", "parser_temperature = 0.4")
        ba = load_profiles(self._write_toml(no_temp_a, "nt_a.toml"))
        bb = load_profiles(self._write_toml(no_temp_b, "nt_b.toml"))
        self.assertEqual(
            strategy_identity(ba.profiles["p"]),
            strategy_identity(bb.profiles["p"]),
        )
        self.assertEqual(
            short_hash(strategy_identity(ba.profiles["p"])),
            short_hash(strategy_identity(bb.profiles["p"])),
        )

    def test_required_members_and_differences(self) -> None:
        expected = {1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 7: 4}
        for m, req in expected.items():
            self.assertEqual(required_members(m), req)

        self.assertEqual(
            differences({"b": 2, "a": 1}, {"a": 1, "b": 3, "c": 4}),
            [("b", 2, 3), ("c", None, 4)],
        )

    def test_paid_models_conflicting_funding_in_same_limit_group_rejected(self) -> None:
        bad = (
            BASE_TOML
            + """
[models.paid_personal]
model = "openrouter/z-ai/glm-5.3-flash"
access = "paid"
funding = "personal"
approved = false
limit_group = "openrouter:shared"
timeout_s = 120
attempts = 3
min_interval_s = 0.5
retry_in_rounds = true
max_output_tokens = 8000
max_input_usd_per_m = 0.15
max_output_usd_per_m = 0.60

[models.paid_credits]
model = "openrouter/google/gemini-2.5-flash"
access = "paid"
funding = "metaculus_credits"
approved = false
limit_group = "openrouter:shared"
timeout_s = 120
attempts = 3
min_interval_s = 0.5
retry_in_rounds = true
max_output_tokens = 8000
max_input_usd_per_m = 0.15
max_output_usd_per_m = 0.60
"""
        )
        with self.assertRaises(ProfileError) as ctx:
            load_profiles(self._write_toml(bad, "funding_conflict.toml"))
        self.assertTrue(any("funding" in msg for msg in ctx.exception.problems))

    def test_huge_number_too_large_for_float_raises_profile_error(self) -> None:
        huge = "9" * 400
        bad = BASE_TOML.replace("timeout_s = 120", f"timeout_s = {huge}", 1).replace(
            "max_usd_per_run = 0.0", f"max_usd_per_run = {huge}", 1
        )
        with self.assertRaises(ProfileError) as ctx:
            load_profiles(self._write_toml(bad, "huge_int.toml"))
        joined = "\n".join(ctx.exception.problems)
        self.assertIn("timeout_s", joined)
        self.assertIn("max_usd_per_run", joined)

    def test_existing_template_identities_unchanged(self) -> None:
        book = load_profiles(REAL_PROFILES_PATH)
        expected = {
            "baseline-noresearch": "86a0e6d6f0aa",
            "gemma-31b-only": "68cbbca243b0",
            "gemma-26b-only": "e1da2911ba1d",
            "nemotron-only": "a1ada3814560",
            "free-wide": "0ba64619c2b3",
            "gemini-36-flash-only": "c4021aa1933d",
            "glm-53-flash-only": "e883ab9ed675",
            "free-then-paid": "60ff74f53be1",
        }
        for name, digest in expected.items():
            self.assertEqual(short_hash(strategy_identity(book.profiles[name])), digest, name)

    def test_agent_profile_validation_and_tool_keys_and_lightweight_import(self) -> None:
        import subprocess
        import sys

        agent_ok = (
            BASE_TOML
            + """
[profiles.my-agent]
description = "Agent"
engine = "agent"
forecast = ["m1", "m2"]
researcher = "no_research"
members = 1
forecast_temperature = 0.3
tools = ["fred", "open_page", "web_search", "calc"]
max_steps = 12
max_searches = 4
max_pages = 6
max_result_chars = 4000
max_context_chars = 36000
"""
        )
        book_ok = load_profiles(self._write_toml(agent_ok, "agent_ok.toml"))
        self.assertEqual(book_ok.profiles["my-agent"].engine, "agent")
        self.assertEqual(book_ok.profiles["my-agent"].parser, ())

        # Missing or REPLACE_ME FRED_API_KEY
        for fred_val in (None, "", "REPLACE_ME"):
            env = {
                "GEMINI_API_KEY": "fake-gemini-key-12345678",
                "TAVILY_API_KEY": "fake-tavily-key-12345678",
            }
            if fred_val is not None:
                env["FRED_API_KEY"] = fred_val
            reasons = check_runnable(book_ok, "my-agent", env)
            self.assertIn("missing tool key FRED_API_KEY", reasons)

        # Invalid agent/template combinations
        bad_cases = [
            agent_ok + 'parser = ["m1"]\n',
            agent_ok.replace('tools = ["fred", "open_page", "web_search", "calc"]\n', ""),
            BASE_TOML + 'tools = ["calc"]\n',
            agent_ok.replace('"calc"', '"unknown_tool"'),
            agent_ok.replace("max_steps = 12", "max_steps = 100"),
            agent_ok.replace('forecast = ["m1", "m2"]', 'forecast = ["or1"]'),
            agent_ok.replace("max_context_chars = 36000", "max_context_chars = 50000"),
        ]
        for idx, text in enumerate(bad_cases):
            with self.subTest(idx=idx), self.assertRaises(ProfileError):
                load_profiles(self._write_toml(text, f"agent_bad_{idx}.toml"))

        # Importing bot_runtime.profiles must not import forecasting_tools or litellm
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, bot_runtime.profiles; "
                "assert 'forecasting_tools' not in sys.modules; "
                "assert 'litellm' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_method_and_second_opinion_options_and_existing_agent_hashes(self) -> None:
        real_book = load_profiles(REAL_PROFILES_PATH)

        # Existing agent profile identity hashes are unchanged
        expected_hashes = {
            "agent-free": "12e345a91838",
            "agent-nemotron": "8424a56a33a0",
            "agent-gemini-flash": "4de888d39d26",
            "agent-nemotron-super": "c262991509e1",
            "agent-free-methods": "69a4a6211704",
            "agent-free-second": "a1d6e3d2e5de",
        }
        for name, digest in expected_hashes.items():
            self.assertEqual(short_hash(strategy_identity(real_book.profiles[name])), digest, name)

        # Nemotron option profiles match agent-nemotron-super plus one option each
        nm_prof = real_book.profiles["agent-nemotron-methods"]
        ns_prof = real_book.profiles["agent-nemotron-second"]
        super_prof = real_book.profiles["agent-nemotron-super"]
        self.assertEqual(nm_prof.forecast, super_prof.forecast)
        self.assertEqual(nm_prof.tools, super_prof.tools)
        self.assertEqual(nm_prof.method, "by_class")
        self.assertIsNone(nm_prof.second_opinion)
        self.assertEqual(ns_prof.forecast, super_prof.forecast)
        self.assertEqual(ns_prof.tools, super_prof.tools)
        self.assertEqual(ns_prof.method, "playbook")
        self.assertIsNotNone(ns_prof.second_opinion)
        assert ns_prof.second_opinion is not None
        self.assertEqual(ns_prof.second_opinion.key, "gemini-36-flash")

        # New profiles exist and differ from agent-free by one option each
        m_prof = real_book.profiles["agent-free-methods"]
        self.assertEqual(m_prof.method, "by_class")
        self.assertIsNone(m_prof.second_opinion)
        self.assertEqual(strategy_identity(m_prof)["method"], "by_class")
        self.assertNotIn("second_opinion", strategy_identity(m_prof))

        s_prof = real_book.profiles["agent-free-second"]
        self.assertEqual(s_prof.method, "playbook")
        self.assertIsNotNone(s_prof.second_opinion)
        assert s_prof.second_opinion is not None
        self.assertEqual(s_prof.second_opinion.key, "gemini-36-flash")
        self.assertNotIn("method", strategy_identity(s_prof))
        self.assertEqual(
            strategy_identity(s_prof)["second_opinion"]["model"],
            "gemini/gemini-3.6-flash",
        )
        self.assertIn("gemini-36-flash", operation_settings(real_book, s_prof)["models"])

        # Validation errors: template profile, bad method, unknown key, duplicate in forecast, :free+fred
        agent_base = (
            BASE_TOML
            + """
[profiles.ag]
description = "Agent"
engine = "agent"
forecast = ["m1"]
researcher = "no_research"
members = 1
forecast_temperature = 0.3
tools = ["fred", "open_page", "web_search", "calc"]
max_steps = 12
max_searches = 4
max_pages = 6
max_result_chars = 4000
max_context_chars = 36000
"""
        )
        bad_cases = [
            BASE_TOML + 'method = "by_class"\n',
            BASE_TOML + 'second_opinion = "m2"\n',
            agent_base + 'method = "other"\n',
            agent_base + 'second_opinion = "missing"\n',
            agent_base + 'second_opinion = "m1"\n',
            agent_base + 'second_opinion = "or1"\n',
        ]
        for idx, text in enumerate(bad_cases):
            with self.subTest(idx=idx), self.assertRaises(ProfileError):
                load_profiles(self._write_toml(text, f"opt_bad_{idx}.toml"))

    def test_second_opinion_unapproved_or_missing_provider_key_reported_by_check_runnable(
        self,
    ) -> None:
        so_toml = (
            BASE_TOML
            + """
[models.so_unapproved]
model = "gemini/gemini-3.6-flash"
access = "free_tier"
approved = false
limit_group = "gemini/gemini-3.6-flash"
timeout_s = 120
attempts = 3
min_interval_s = 13.0
retry_in_rounds = true

[models.so_approved]
model = "gemini/gemini-3.6-flash"
access = "free_tier"
approved = true
limit_group = "gemini/gemini-3.6-flash-ok"
timeout_s = 120
attempts = 3
min_interval_s = 13.0
retry_in_rounds = true

[profiles.ag-unapproved]
description = "Agent with unapproved second model"
engine = "agent"
forecast = ["or1"]
researcher = "no_research"
members = 1
forecast_temperature = 0.3
tools = ["open_page", "web_search", "calc"]
max_steps = 12
max_searches = 4
max_pages = 6
max_result_chars = 4000
max_context_chars = 36000
second_opinion = "so_unapproved"

[profiles.ag-approved]
description = "Agent with approved second model"
engine = "agent"
forecast = ["or1"]
researcher = "no_research"
members = 1
forecast_temperature = 0.3
tools = ["open_page", "web_search", "calc"]
max_steps = 12
max_searches = 4
max_pages = 6
max_result_chars = 4000
max_context_chars = 36000
second_opinion = "so_approved"
"""
        )
        book = load_profiles(self._write_toml(so_toml, "so_check.toml"))

        unapproved_reasons = check_runnable(book, "ag-unapproved", self.fake_keys)
        self.assertTrue(any("not approved" in r for r in unapproved_reasons))

        env_no_gemini = {
            "OPENROUTER_API_KEY": "fake-openrouter-key-12345678",
            "TAVILY_API_KEY": "fake-tavily-key-12345678",
        }
        missing_key_reasons = check_runnable(book, "ag-approved", env_no_gemini)
        self.assertIn("missing provider key GEMINI_API_KEY", missing_key_reasons)
        self.assertEqual(check_runnable(book, "ag-approved", self.fake_keys), [])

    def test_early_answer_option_validation_and_metadata(self) -> None:
        real_book = load_profiles(REAL_PROFILES_PATH)

        # Profiles without early_answer have no 'early_answer' key in identity or metadata
        base_agent = real_book.profiles["agent-free"]
        self.assertFalse(base_agent.early_answer)
        self.assertNotIn("early_answer", strategy_identity(base_agent))
        self.assertNotIn("early_answer", run_metadata(real_book, base_agent)["identity"])

        # New early profiles mirror their parents with early_answer=True
        for child_name, parent_name in (
            ("agent-free-early", "agent-free"),
            ("agent-nemotron-early", "agent-nemotron-super"),
        ):
            child = real_book.profiles[child_name]
            parent = real_book.profiles[parent_name]
            self.assertTrue(child.early_answer)
            self.assertEqual(child.forecast, parent.forecast)
            self.assertEqual(child.tools, parent.tools)
            self.assertEqual(strategy_identity(child).get("early_answer"), True)
            self.assertEqual(run_metadata(real_book, child)["identity"].get("early_answer"), True)

        # Validation: rejected on template profile, non-bool rejected on agent profile
        agent_base = (
            BASE_TOML
            + """
[profiles.ag]
description = "Agent"
engine = "agent"
forecast = ["m1"]
researcher = "no_research"
members = 1
forecast_temperature = 0.3
tools = ["open_page", "web_search", "calc"]
max_steps = 12
max_searches = 4
max_pages = 6
max_result_chars = 4000
max_context_chars = 36000
"""
        )
        for idx, bad_text in enumerate(
            [
                BASE_TOML + "early_answer = true\n",
                agent_base + 'early_answer = "yes"\n',
                agent_base + "early_answer = 1\n",
            ]
        ):
            with self.subTest(idx=idx), self.assertRaises(ProfileError):
                load_profiles(self._write_toml(bad_text, f"early_bad_{idx}.toml"))

        # explicit early_answer = false on agent omits key from identity
        ok_false = load_profiles(
            self._write_toml(agent_base + "early_answer = false\n", "early_false.toml")
        )
        self.assertFalse(ok_false.profiles["ag"].early_answer)
        self.assertNotIn("early_answer", strategy_identity(ok_false.profiles["ag"]))

    def test_r8_r9_low_confidence_option_profile_and_existing_hashes(self) -> None:
        real_book = load_profiles(REAL_PROFILES_PATH)
        # Whichever profile runs by default must withhold low-confidence forecasts
        default = real_book.profiles[real_book.default_profile]
        self.assertEqual(default.low_confidence, "withhold")

        # R9 / S4: existing profiles do not carry low_confidence in identity/metadata
        for name, prof in real_book.profiles.items():
            if name in ("agent-free-careful", "agent-glm-53-careful"):
                continue
            self.assertEqual(prof.low_confidence, "publish", name)
            self.assertNotIn("low_confidence", strategy_identity(prof), name)
            self.assertNotIn("low_confidence", run_metadata(real_book, prof)["identity"], name)

        # Careful profile copies agent-free-methods plus low_confidence = "withhold"
        careful = real_book.profiles["agent-free-careful"]
        parent = real_book.profiles["agent-free-methods"]
        self.assertEqual(
            careful.description,
            "The bot that runs in the testing area: one method per kind of question; "
            "tries again, then withholds, when far from a price. Needs an account in "
            "the EEA, Switzerland or the UK for the fred tool.",
        )
        self.assertEqual(careful.forecast, parent.forecast)
        self.assertEqual(careful.tools, parent.tools)
        self.assertEqual(careful.limits, parent.limits)
        self.assertEqual(careful.method, "by_class")
        self.assertEqual(careful.low_confidence, "withhold")
        self.assertEqual(strategy_identity(careful).get("low_confidence"), "withhold")
        self.assertEqual(
            run_metadata(real_book, careful)["identity"].get("low_confidence"), "withhold"
        )
        self.assertNotEqual(
            short_hash(strategy_identity(careful)),
            short_hash(strategy_identity(parent)),
        )

        # R8: each invalid combination raises ProfileError with one clear problem
        agent_by_class = (
            BASE_TOML
            + """
[profiles.ag]
description = "Agent"
engine = "agent"
forecast = ["m1"]
researcher = "no_research"
members = 1
forecast_temperature = 0.3
tools = ["open_page", "web_search", "calc"]
max_steps = 12
max_searches = 4
max_pages = 6
max_result_chars = 4000
max_context_chars = 36000
method = "by_class"
"""
        )
        r8_cases = [
            (
                "playbook",
                agent_by_class.replace('method = "by_class"', 'method = "playbook"')
                + 'low_confidence = "withhold"\n',
            ),
            (
                "members_3",
                agent_by_class.replace("members = 1", "members = 3")
                + 'low_confidence = "withhold"\n',
            ),
            (
                "template",
                BASE_TOML + 'low_confidence = "withhold"\n',
            ),
            (
                "early_answer",
                agent_by_class + 'early_answer = true\nlow_confidence = "withhold"\n',
            ),
            (
                "maybe",
                agent_by_class + 'low_confidence = "maybe"\n',
            ),
        ]
        for label, toml_text in r8_cases:
            with self.subTest(case=label), self.assertRaises(ProfileError) as ctx:
                load_profiles(self._write_toml(toml_text, f"lc_bad_{label}.toml"))
            self.assertEqual(len(ctx.exception.problems), 1, ctx.exception.problems)
            self.assertIn("low_confidence", ctx.exception.problems[0])

        # Explicit low_confidence = "publish" is accepted and omitted from identity
        ok_pub = load_profiles(
            self._write_toml(agent_by_class + 'low_confidence = "publish"\n', "lc_pub.toml")
        )
        self.assertEqual(ok_pub.profiles["ag"].low_confidence, "publish")
        self.assertNotIn("low_confidence", strategy_identity(ok_pub.profiles["ag"]))


class TestPaidProfiles(unittest.TestCase):
    """What a profile with a paid model needs before it may run."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.tmp_path = Path(self._tmpdir.name)
        self.keys = {
            "OPENROUTER_PERSONAL_API_KEY": "fake-personal-key-12345678",
            "OPENROUTER_API_KEY": "fake-openrouter-key-12345678",
            "FRED_API_KEY": "fake-fred-key-12345678",
            "TAVILY_API_KEY": "fake-tavily-key-12345678",
        }

    def _reasons(
        self, *replacements: tuple[str, str], keys: dict[str, str] | None = None
    ) -> list[str]:
        path = write_paid_profiles(self.tmp_path / "paid.toml", replacements=replacements)
        book = load_profiles(path)
        return check_runnable(book, book.default_profile, self.keys if keys is None else keys)

    def test_owner_switch_loads_and_is_runnable(self) -> None:
        book = load_profiles(write_paid_profiles(self.tmp_path / "paid.toml"))
        self.assertEqual(book.default_profile, "agent-glm-53-careful")
        self.assertEqual(
            (
                book.max_usd_per_question,
                book.max_usd_per_run,
                book.max_usd_per_day,
                book.max_key_limit_usd,
            ),
            (0.50, 1.50, 4.00, 10.00),
        )
        self.assertEqual(check_runnable(book, "agent-glm-53-careful", self.keys), [])
        self.assertEqual(
            paid_key_name(book.profiles["agent-glm-53-careful"]), "OPENROUTER_PERSONAL_API_KEY"
        )
        self.assertIsNone(paid_key_name(book.profiles["agent-free-careful"]))

    def test_each_reason_alone(self) -> None:
        chain = 'forecast = ["glm-53"]'
        without_free_key = {k: v for k, v in self.keys.items() if k != "OPENROUTER_API_KEY"}
        self.assertEqual(self._reasons(keys=without_free_key), [])
        self.assertEqual(
            self._reasons(
                (chain, 'forecast = ["glm-53", "gemma-31b"]'),
                keys={**self.keys, "GEMINI_API_KEY": "fake-gemini-key-12345678"},
            ),
            ["a paid profile may not contain a free model"],
        )
        self.assertEqual(
            self._reasons(
                (
                    f"{chain}\nresearcher",
                    f'{chain}\nsecond_opinion = "gemma-31b"\nresearcher',
                ),
                keys={**self.keys, "GEMINI_API_KEY": "fake-gemini-key-12345678"},
            ),
            ["a paid profile may not contain a free model"],
        )
        self.assertEqual(
            self._reasons(('funding = "personal"', 'funding = "metaculus_credits"')),
            ["donated credits are not supported yet"],
        )
        self.assertEqual(
            self._reasons(("max_usd_per_question = 0.50", "max_usd_per_question = 0.0")),
            ["paid models are locked: max_usd_per_question is 0"],
        )
        no_key = {k: v for k, v in self.keys.items() if k != "OPENROUTER_PERSONAL_API_KEY"}
        self.assertEqual(
            self._reasons(keys=no_key), ["missing provider key OPENROUTER_PERSONAL_API_KEY"]
        )
        same = {**self.keys, "OPENROUTER_API_KEY": self.keys["OPENROUTER_PERSONAL_API_KEY"]}
        self.assertEqual(
            self._reasons(keys=same),
            ["OPENROUTER_PERSONAL_API_KEY must not be the same key as OPENROUTER_API_KEY"],
        )

        # A template profile with one paid model: only the engine is wrong.
        book = load_profiles(write_paid_profiles(self.tmp_path / "template.toml"))
        paid = book.profiles["agent-glm-53-careful"]
        template = replace(
            book.profiles["baseline-noresearch"], forecast=paid.forecast, parser=paid.forecast
        )
        with_template = replace(book, profiles={**book.profiles, "tpl": template})
        self.assertEqual(
            check_runnable(with_template, "tpl", self.keys),
            ["paid models need the agent engine with members = 1"],
        )

    def test_caps_order_and_effort_are_validated(self) -> None:
        bad_cases = [
            (("max_usd_per_day = 4.00", "max_usd_per_day = 1.00"), "max_usd_per_run"),
            (("max_key_limit_usd = 10.00", "max_key_limit_usd = -1.0"), "max_key_limit_usd"),
            (("max_usd_per_question = 0.50", "max_usd_per_question = true"), "per_question"),
            (('reasoning_effort = "high"', 'reasoning_effort = "huge"'), "reasoning_effort"),
        ]
        for replacement, text in bad_cases:
            with self.subTest(text=text), self.assertRaises(ProfileError) as ctx:
                load_profiles(
                    write_paid_profiles(self.tmp_path / "bad.toml", replacements=(replacement,))
                )
            self.assertEqual(len(ctx.exception.problems), 1)
            self.assertIn(text, ctx.exception.problems[0])

        effort_on_google = BASE_TOML.replace(
            'limit_group = "gemini/gemma-4-31b-it"',
            'limit_group = "gemini/gemma-4-31b-it"\nreasoning_effort = "high"',
        )
        path = self.tmp_path / "google.toml"
        path.write_text(effort_on_google, encoding="utf-8")
        with self.assertRaises(ProfileError) as ctx2:
            load_profiles(path)
        self.assertIn("only for 'openrouter/' models", str(ctx2.exception.problems))

    def test_free_profiles_keep_their_identity_and_operation_settings(self) -> None:
        shipped = load_profiles(REAL_PROFILES_PATH)
        for name, prof in shipped.profiles.items():
            if paid_key_name(prof) is not None:
                continue
            with self.subTest(name=name):
                self.assertNotIn("reasoning_effort", json.dumps(strategy_identity(prof)))
                settings = operation_settings(shipped, prof)
                self.assertEqual(set(settings), {"max_usd_per_run", "max_usd_per_day", "models"})
                self.assertNotIn("reasoning_effort", json.dumps(settings))

        paid = shipped.profiles["agent-glm-53-careful"]
        self.assertEqual(strategy_identity(paid)["forecast"][0]["reasoning_effort"], "high")
        settings = operation_settings(shipped, paid)
        self.assertEqual(settings["max_usd_per_question"], shipped.max_usd_per_question)
        self.assertEqual(settings["max_key_limit_usd"], shipped.max_key_limit_usd)
        self.assertEqual(settings["models"]["glm-53"]["reasoning_effort"], "high")


if __name__ == "__main__":
    unittest.main()
