from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Any

import yaml

from bot_runtime.profiles import check_runnable, load_profiles

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "bot_runs.yaml"
PROFILES_PATH = REPO_ROOT / "bot_profiles.toml"
_PINNED_SHA_RE = re.compile(r"^[^@]+@[0-9a-f]{40}$")


class TestWorkflowFile(unittest.TestCase):
    def test_bot_runs_workflow_safety_and_env(self) -> None:
        raw_text = WORKFLOW_PATH.read_text(encoding="utf-8")
        self.assertNotIn("main.py", raw_text)

        data: dict[str, Any] = yaml.safe_load(raw_text)

        # YAML 1.1 parses bare `on` as boolean True
        triggers = data.get(True) if True in data else data.get("on")
        self.assertIsInstance(triggers, dict)
        self.assertEqual(set(triggers.keys()), {"workflow_dispatch"})

        self.assertEqual(data.get("permissions"), {"contents": "read"})
        self.assertEqual(
            data.get("concurrency"),
            {"group": "bot-runs", "cancel-in-progress": False},
        )

        jobs = data["jobs"]
        self.assertEqual(len(jobs), 1)
        job = next(iter(jobs.values()))
        self.assertEqual(job.get("if"), "vars.BOT_ENABLED == 'true'")
        self.assertEqual(job.get("environment"), "bot")
        self.assertEqual(job.get("runs-on"), "ubuntu-latest")
        self.assertEqual(job.get("timeout-minutes"), 65)

        steps: list[dict[str, Any]] = job["steps"]
        checkout_steps = [
            s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@")
        ]
        self.assertEqual(len(checkout_steps), 2)

        code_co, log_co = checkout_steps
        self.assertEqual(code_co["with"].get("ref"), "live")
        self.assertEqual(code_co["with"].get("persist-credentials"), False)
        self.assertTrue(code_co["with"].get("path"))
        self.assertTrue(log_co["with"].get("path"))
        self.assertNotEqual(code_co["with"]["path"], log_co["with"]["path"])
        self.assertIn("LOG_REPO", str(log_co["with"].get("repository", "")))
        self.assertIn("LOG_REPO_KEY", str(log_co["with"].get("ssh-key", "")))

        for step in steps:
            uses = step.get("uses")
            if uses is not None:
                self.assertRegex(str(uses), _PINNED_SHA_RE)

        # Secrets live only on the last step's env, and cover everything check_runnable needs (S2)
        for step in steps[:-1]:
            self.assertNotIn("env", step)
        last_env: dict[str, Any] = steps[-1]["env"]
        expected_env_names = {
            "METACULUS_TOKEN",
            "GEMINI_API_KEY",
            "OPENROUTER_API_KEY",
            "OPENROUTER_PERSONAL_API_KEY",
            "TAVILY_API_KEY",
            "FRED_API_KEY",
            "HEARTBEAT_CYCLE_SECRET",
            "HEARTBEAT_COVERAGE_SECRET",
        }
        self.assertEqual(set(last_env.keys()), expected_env_names)

        fake_env = {name: f"fake-{name}-12345678" for name in last_env}
        book = load_profiles(PROFILES_PATH)
        self.assertEqual(check_runnable(book, book.default_profile, fake_env), [])

        for required_tool_key in ("TAVILY_API_KEY", "FRED_API_KEY"):
            reduced_env = {k: v for k, v in fake_env.items() if k != required_tool_key}
            reasons = check_runnable(book, book.default_profile, reduced_env)
            self.assertTrue(
                any(required_tool_key in r for r in reasons),
                f"Expected missing {required_tool_key} error, got {reasons}",
            )


if __name__ == "__main__":
    unittest.main()
