from __future__ import annotations

import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from past_exam.__main__ import main
from past_exam.runner import RunSummary
from tests.past_exam.sample import make_exam


class MainTests(unittest.TestCase):
    """Commands and exit codes, without network and without a model."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.folder = Path(cls._tmp.name)
        make_exam(cls.folder)

    def call(self, *args: str, environ: dict[str, str] | None = None) -> tuple[int, str]:
        """Run one command; returns its exit code and everything it printed."""
        text = io.StringIO()
        with (
            patch.dict(os.environ, environ or {}, clear=True),
            patch("past_exam.__main__._configure_logging"),
            redirect_stdout(text),
            redirect_stderr(text),
        ):
            code = main(["--folder", str(self.folder), *args], load_dotenv_file=False)
        return code, text.getvalue()

    def test_data_and_questions_are_written_once(self) -> None:
        code, text = self.call("fetch")
        self.assertEqual(code, 2)
        self.assertIn("never replaced", text)
        before = (self.folder / "pool.json").read_bytes()
        code, text = self.call("pool")
        self.assertEqual(code, 0)
        self.assertIn("304 questions", text)
        self.assertEqual(before, (self.folder / "pool.json").read_bytes())

    def test_a_start_that_is_not_allowed_ends_with_two(self) -> None:
        for args in (
            ("run", "--form", "1", "--profile", "agent-glm-53-careful"),
            ("run", "--form", "1", "--profile", "no-such-profile"),
            ("memory", "--profile", "agent-glm-53-careful"),
            ("report", "--form", "9", "--profile", "agent-free-careful"),
        ):
            with self.subTest(args=args):
                self.assertEqual(self.call(*args, environ={"GEMINI_API_KEY": "x" * 20})[0], 2)

    def test_later_forms_carry_their_warning_and_arguments_arrive(self) -> None:
        done = RunSummary(1, 0, 0, 0, 0.0, "done", 0)
        with patch("past_exam.runner.run_form", return_value=done) as run:
            code, text = self.call(
                "run",
                "--form=2",
                "--profile=agent-free-careful",
                "--part=2/3",
                "--limit=4",
                environ={"GEMINI_API_KEY": "x" * 20},
            )
        self.assertEqual(code, 0, text)
        self.assertIn("Do not use it to look for faults", text)
        given = run.call_args.kwargs
        self.assertEqual((given["form"], given["part"], given["limit"]), (2, (2, 3), 4))
        self.assertFalse(given["again"])

    def test_a_report_without_answers(self) -> None:
        code, text = self.call("report", "--form=1", "--profile=agent-free-careful")
        self.assertEqual(code, 2)
        self.assertIn("NOT ENOUGH ANSWERS", text)


if __name__ == "__main__":
    unittest.main()
