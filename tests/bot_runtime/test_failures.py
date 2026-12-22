from __future__ import annotations

import types
import unittest

import litellm

from bot_runtime.failures import (
    BadReply,
    FailureKind,
    check_reply,
    classify,
    server_retry_hint,
    wait_seconds,
)
from bot_runtime.settings import check_models, default_model_map


def _fake_response(
    *,
    content: str | None = "ok",
    finish_reason: str | None = "stop",
    native_finish_reason: str | None = None,
    reasoning_content: str | None = None,
    no_choices: bool = False,
) -> types.SimpleNamespace:
    if no_choices:
        return types.SimpleNamespace(choices=[])
    msg = types.SimpleNamespace(content=content, reasoning_content=reasoning_content)
    psf = (
        {"native_finish_reason": native_finish_reason} if native_finish_reason is not None else None
    )
    choice = types.SimpleNamespace(
        message=msg,
        finish_reason=finish_reason,
        provider_specific_fields=psf,
    )
    return types.SimpleNamespace(choices=[choice])


class TestWaitSecondsAndHints(unittest.TestCase):
    def test_wait_server_bounds(self) -> None:
        self.assertEqual(
            [wait_seconds(FailureKind.SERVER, a, None, 0.0) for a in range(1, 6)],
            [2.5, 5.0, 10.0, 20.0, 30.0],
        )
        upper = [wait_seconds(FailureKind.SERVER, a, None, 1.0 - 1e-12) for a in range(1, 6)]
        for got, exp in zip(upper, [5.0, 10.0, 20.0, 40.0, 60.0], strict=True):
            assert got is not None
            self.assertAlmostEqual(got, exp, delta=1e-6)

    def test_wait_rate_limit_no_hint(self) -> None:
        self.assertEqual(
            [wait_seconds(FailureKind.RATE_LIMIT, a, None, 0.0) for a in range(1, 4)],
            [10.0, 20.0, 30.0],
        )
        upper = [wait_seconds(FailureKind.RATE_LIMIT, a, None, 1.0 - 1e-12) for a in range(1, 4)]
        for got, exp in zip(upper, [20.0, 40.0, 60.0], strict=True):
            assert got is not None
            self.assertAlmostEqual(got, exp, delta=1e-6)

    def test_wait_with_hint(self) -> None:
        self.assertEqual(wait_seconds(FailureKind.RATE_LIMIT, 1, 34.0, 0.0), 34.0)
        self.assertEqual(wait_seconds(FailureKind.RATE_LIMIT, 1, 1.0, 0.0), 2.5)
        self.assertIsNone(wait_seconds(FailureKind.RATE_LIMIT, 1, 90.0, 0.0))
        self.assertEqual(wait_seconds(FailureKind.RATE_LIMIT, 1, 34.0, 0.5), 36.5)
        # Negative or non-finite hints are ignored
        self.assertEqual(wait_seconds(FailureKind.RATE_LIMIT, 1, -5.0, 0.0), 10.0)
        self.assertEqual(wait_seconds(FailureKind.RATE_LIMIT, 1, float("nan"), 0.0), 10.0)

    def test_server_retry_hint_parsing(self) -> None:
        self.assertEqual(server_retry_hint(RuntimeError('{"retryDelay": "34s"}')), 34.0)
        self.assertEqual(server_retry_hint(RuntimeError('{"retryDelay": "1.5s"}')), 1.5)
        self.assertIsNone(server_retry_hint(RuntimeError('{"retryDelay": "soon"}')))

        err = RuntimeError("rate limited")
        err.response = types.SimpleNamespace(headers={"Retry-After": "12"})  # type: ignore[attr-defined]
        self.assertEqual(server_retry_hint(err), 12.0)

    def test_non_retryable_kinds_return_none(self) -> None:
        for kind in (
            FailureKind.DAILY_QUOTA,
            FailureKind.BLOCKED,
            FailureKind.REJECTED,
            FailureKind.UNEXPECTED,
        ):
            self.assertIsNone(wait_seconds(kind, 1, None, 0.5))


class TestClassifyAndCheckReply(unittest.TestCase):
    def test_classify_all_provider_errors(self) -> None:
        self.assertEqual(classify(BadReply(FailureKind.TRUNCATED)), FailureKind.TRUNCATED)

        in_band = litellm.BadRequestError(
            message="Error converting to valid response block",
            model="gemini/gemma-4-31b-it",
            llm_provider="gemini",
        )
        in_band.status_code = 422
        self.assertEqual(classify(in_band), FailureKind.IN_BAND_ERROR)

        daily_google = litellm.RateLimitError(
            message="Quota exceeded: GenerateRequestsPerDayPerProjectPerModel-FreeTier",
            model="gemini/gemma-4-31b-it",
            llm_provider="gemini",
        )
        self.assertEqual(classify(daily_google), FailureKind.DAILY_QUOTA)

        daily_or = litellm.RateLimitError(
            message="Rate limit exceeded: free-models-per-day",
            model="openrouter/google/gemma-4-31b-it:free",
            llm_provider="openrouter",
        )
        self.assertEqual(classify(daily_or), FailureKind.DAILY_QUOTA)

        rl = litellm.RateLimitError(
            message="Too many requests",
            model="gemini/gemma-4-31b-it",
            llm_provider="gemini",
        )
        self.assertEqual(classify(rl), FailureKind.RATE_LIMIT)

        self.assertEqual(classify(TimeoutError("timed out")), FailureKind.TIMEOUT)
        err_408 = RuntimeError("timeout")
        err_408.status_code = 408  # type: ignore[attr-defined]
        self.assertEqual(classify(err_408), FailureKind.TIMEOUT)

        conn = litellm.APIConnectionError(
            message="connection reset",
            model="gemini/gemma-4-31b-it",
            llm_provider="gemini",
        )
        self.assertEqual(classify(conn), FailureKind.CONNECTION)

        for code in (500, 503):
            srv = RuntimeError("boom")
            srv.status_code = code  # type: ignore[attr-defined]
            self.assertEqual(classify(srv), FailureKind.SERVER)

        google_403 = litellm.BadRequestError(
            message="forbidden",
            model="gemini/gemma-4-31b-it",
            llm_provider="gemini",
        )
        google_403.status_code = 403
        self.assertEqual(classify(google_403), FailureKind.REJECTED)

        self.assertEqual(classify(ValueError("weird")), FailureKind.UNEXPECTED)

    def test_check_reply_all_cases(self) -> None:
        check_reply(_fake_response(content="Probability: 50%"))

        with self.assertRaises(BadReply) as ctx:
            check_reply(_fake_response(no_choices=True))
        self.assertEqual(ctx.exception.kind, FailureKind.EMPTY)

        with self.assertRaises(BadReply) as ctx:
            check_reply(
                _fake_response(
                    content="partial", finish_reason="stop", native_finish_reason="ERROR"
                )
            )
        self.assertEqual(ctx.exception.kind, FailureKind.IN_BAND_ERROR)

        with self.assertRaises(BadReply) as ctx:
            check_reply(_fake_response(content="cut off", finish_reason="length"))
        self.assertEqual(ctx.exception.kind, FailureKind.TRUNCATED)

        with self.assertRaises(BadReply) as ctx:
            check_reply(_fake_response(content="safe?", finish_reason="content_filter"))
        self.assertEqual(ctx.exception.kind, FailureKind.BLOCKED)

        with self.assertRaises(BadReply) as ctx:
            check_reply(_fake_response(content=None, reasoning_content="thinking only"))
        self.assertEqual(ctx.exception.kind, FailureKind.EMPTY)

        with self.assertRaises(BadReply) as ctx:
            check_reply(_fake_response(content="   \n  "))
        self.assertEqual(ctx.exception.kind, FailureKind.EMPTY)


class TestCheckModels(unittest.TestCase):
    def test_default_map_passes_with_keys(self) -> None:
        env = {"GEMINI_API_KEY": "secret-g-1234", "OPENROUTER_API_KEY": "secret-o-5678"}
        self.assertEqual(check_models(default_model_map(), env), [])

    def test_rejects_paid_model_researcher_missing_role_and_keys(self) -> None:
        env = {"GEMINI_API_KEY": "my-secret-value-1234"}
        bad = {
            "default": ("openrouter/openai/gpt-4o",),
            "parser": ("gemini/gemma-4-26b-a4b-it",),
            "researcher": ("asknews/news-summaries",),
        }
        problems = check_models(bad, env)
        joined = "\n".join(problems)
        self.assertIn("openrouter/openai/gpt-4o", joined)
        self.assertIn("asknews/news-summaries", joined)
        self.assertIn("summarizer", joined)
        self.assertIn("OPENROUTER_API_KEY", joined)
        self.assertNotIn("my-secret-value-1234", joined)


if __name__ == "__main__":
    unittest.main()
