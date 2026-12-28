from __future__ import annotations

import asyncio
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import patch

from forecasting_tools.data_models.binary_report import BinaryReport
from forecasting_tools.data_models.conditional_models import (
    ConditionalPrediction,
    PredictionAffirmed,
)
from forecasting_tools.data_models.multiple_choice_report import (
    MultipleChoiceReport,
    PredictedOption,
    PredictedOptionList,
)
from forecasting_tools.data_models.numeric_report import (
    DiscreteReport,
    NumericDistribution,
    NumericReport,
    Percentile,
)
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    ConditionalQuestion,
    DateQuestion,
    DiscreteQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from forecast_log.records import (
    SCHEMA_VERSION,
    ForecastRecord,
    LlmCall,
    LogEvent,
    MemberEntry,
    ResearchEntry,
    UnsupportedSchemaError,
    config_hash,
    degraded_reasons,
    member_value,
    payload_problems,
    prediction_to_payload,
    question_snapshot,
)


def _sample_percentiles() -> list[Percentile]:
    return [
        Percentile(percentile=0.1, value=10.0),
        Percentile(percentile=0.2, value=20.0),
        Percentile(percentile=0.4, value=40.0),
        Percentile(percentile=0.6, value=60.0),
        Percentile(percentile=0.8, value=80.0),
        Percentile(percentile=0.9, value=90.0),
    ]


class TestConfigHash(unittest.TestCase):
    def test_key_order_independent_and_length_12(self) -> None:
        h1 = config_hash({"b": 1, "a": "x"})
        h2 = config_hash({"a": "x", "b": 1})
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 12)
        int(h1, 16)


class TestQuestionSnapshot(unittest.TestCase):
    def test_binary_snapshot_whitelisted_no_api_json(self) -> None:
        q = BinaryQuestion(
            question_text="Will X happen?",
            id_of_question=101,
            id_of_post=202,
            page_url="https://www.metaculus.com/questions/202",
            resolution_criteria="Resolves yes if X.",
            fine_print="Fine print.",
            background_info="Background.",
            tournament_slugs=["bot-testing-area"],
            default_project_id=32977,
            group_question_option="Option 1",
            question_ids_of_group=[101, 102],
            question_weight=0.5,
            open_time=datetime(2026, 12, 1, 12, 0, tzinfo=UTC),
            close_time=datetime(2026, 12, 1, 15, 0, tzinfo=UTC),
            cp_reveal_time=datetime(2026, 12, 1, 15, 0, tzinfo=UTC),
            scheduled_resolution_time=datetime(2026, 12, 2, 0, 0, tzinfo=UTC),
            unit_of_measure=None,
            api_json={"secret_extra": "should_not_appear"},
            previous_forecasts=[],
        )
        snap = question_snapshot(q)
        self.assertEqual(snap["title"], "Will X happen?")
        self.assertEqual(snap["background"], "Background.")
        self.assertEqual(snap["group_option"], "Option 1")
        self.assertEqual(snap["group_question_ids"], [101, 102])
        self.assertEqual(snap["open_time"], "2026-12-01T12:00:00+00:00")
        self.assertNotIn("api_json", snap)
        self.assertNotIn("previous_forecasts", snap)
        self.assertNotIn("options", snap)
        self.assertNotIn("lower_bound", snap)

    def test_multiple_choice_and_date_snapshots(self) -> None:
        mc = MultipleChoiceQuestion(
            question_text="Which?",
            options=["Z", "A", "M"],
        )
        mc_snap = question_snapshot(mc)
        self.assertEqual(mc_snap["options"], ["Z", "A", "M"])
        self.assertNotIn("lower_bound", mc_snap)

        lb = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
        ub = datetime(2027, 1, 1, 0, 0, tzinfo=UTC)
        dq = DateQuestion(
            question_text="When?",
            lower_bound=lb,
            upper_bound=ub,
            open_lower_bound=False,
            open_upper_bound=True,
        )
        dq_snap = question_snapshot(dq)
        self.assertEqual(dq_snap["lower_bound"], lb.timestamp())
        self.assertEqual(dq_snap["upper_bound"], ub.timestamp())
        self.assertEqual(dq_snap["open_lower_bound"], False)
        self.assertEqual(dq_snap["open_upper_bound"], True)
        self.assertEqual(dq_snap["cdf_size"], 201)
        self.assertNotIn("nominal_lower_bound", dq_snap)


class TestPayloadsAndMemberValues(unittest.TestCase):
    def test_binary_payload_matches_library(self) -> None:
        q = BinaryQuestion(question_text="Q?", id_of_question=11, id_of_post=22)
        payload = prediction_to_payload(0.2, q)
        self.assertEqual(payload, {"probability_yes": 0.2})

        posted: list[dict] = []
        client = MetaculusClient(
            token="fake", sleep_seconds_between_requests=0, sleep_jitter_seconds=0
        )
        with (
            patch.object(
                client, "_post_question_prediction", side_effect=lambda qid, p: posted.append(p)
            ),
            patch.object(client, "post_question_comment"),
        ):
            report = BinaryReport(question=q, prediction=0.2, explanation="# Summary")
            asyncio.run(report.publish_report_to_metaculus(client))
        self.assertEqual(posted, [payload])
        self.assertEqual(member_value(0.2), {"probability_yes": 0.2})

    def test_multiple_choice_payload_matches_library(self) -> None:
        q = MultipleChoiceQuestion(
            question_text="Q?",
            id_of_question=12,
            id_of_post=23,
            options=["A", "B"],
        )
        pred = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.7),
                PredictedOption(option_name="B", probability=0.3),
            ]
        )
        payload = prediction_to_payload(pred, q)
        self.assertEqual(payload, {"probability_yes_per_category": {"A": 0.7, "B": 0.3}})

        posted: list[dict] = []
        client = MetaculusClient(
            token="fake", sleep_seconds_between_requests=0, sleep_jitter_seconds=0
        )
        with (
            patch.object(
                client, "_post_question_prediction", side_effect=lambda qid, p: posted.append(p)
            ),
            patch.object(client, "post_question_comment"),
        ):
            report = MultipleChoiceReport(question=q, prediction=pred, explanation="# Summary")
            asyncio.run(report.publish_report_to_metaculus(client))
        self.assertEqual(posted, [payload])
        self.assertEqual(member_value(pred), {"options": {"A": 0.7, "B": 0.3}})

    def test_numeric_payload_matches_library(self) -> None:
        q = NumericQuestion(
            question_text="How many?",
            id_of_question=13,
            id_of_post=24,
            lower_bound=0.0,
            upper_bound=100.0,
            open_lower_bound=False,
            open_upper_bound=True,
        )
        dist = NumericDistribution.from_question(_sample_percentiles(), q)
        agg = asyncio.run(NumericReport.aggregate_predictions([dist], q))
        payload = prediction_to_payload(agg, q)
        assert payload is not None
        cdf = payload["continuous_cdf"]
        self.assertEqual(len(cdf), 201)
        self.assertAlmostEqual(cdf[0], 0.0, delta=1e-8)
        self.assertAlmostEqual(cdf[-1], 0.94910495, delta=1e-8)

        posted: list[dict] = []
        client = MetaculusClient(
            token="fake", sleep_seconds_between_requests=0, sleep_jitter_seconds=0
        )
        with (
            patch.object(
                client, "_post_question_prediction", side_effect=lambda qid, p: posted.append(p)
            ),
            patch.object(client, "post_question_comment"),
        ):
            report = NumericReport(question=q, prediction=agg, explanation="# Summary")
            asyncio.run(report.publish_report_to_metaculus(client))
        self.assertEqual(posted, [payload])
        self.assertEqual(
            member_value(dist),
            {
                "percentiles": [
                    [0.1, 10.0],
                    [0.2, 20.0],
                    [0.4, 40.0],
                    [0.6, 60.0],
                    [0.8, 80.0],
                    [0.9, 90.0],
                ]
            },
        )

    def test_discrete_payload_matches_library(self) -> None:
        q = DiscreteQuestion(
            question_text="How many?",
            id_of_question=14,
            id_of_post=25,
            lower_bound=0.0,
            upper_bound=100.0,
            open_lower_bound=False,
            open_upper_bound=True,
            cdf_size=11,
        )
        dist = NumericDistribution.from_question(_sample_percentiles(), q)
        agg = asyncio.run(DiscreteReport.aggregate_predictions([dist], q))
        payload = prediction_to_payload(agg, q)
        assert payload is not None
        cdf = payload["continuous_cdf"]
        self.assertEqual(len(cdf), 11)
        self.assertAlmostEqual(cdf[0], 0.0, delta=1e-8)
        self.assertAlmostEqual(cdf[-1], 0.94910495, delta=1e-8)

        posted: list[dict] = []
        client = MetaculusClient(
            token="fake", sleep_seconds_between_requests=0, sleep_jitter_seconds=0
        )
        with (
            patch.object(
                client, "_post_question_prediction", side_effect=lambda qid, p: posted.append(p)
            ),
            patch.object(client, "post_question_comment"),
        ):
            report = DiscreteReport(question=q, prediction=agg, explanation="# Summary")
            asyncio.run(report.publish_report_to_metaculus(client))
        self.assertEqual(posted, [payload])

    def test_conditional_returns_none(self) -> None:
        b = BinaryQuestion(question_text="Sub?", id_of_question=1, id_of_post=1)
        cq = ConditionalQuestion(
            question_text="Cond?",
            id_of_question=10,
            id_of_post=10,
            parent=b,
            child=b,
            question_yes=b,
            question_no=b,
        )
        cp = ConditionalPrediction(
            parent=PredictionAffirmed(),
            child=PredictionAffirmed(),
            prediction_yes=0.6,
            prediction_no=0.4,
        )
        self.assertIsNone(prediction_to_payload(cp, cq))
        self.assertIsNone(member_value(cp))


class TestPayloadProblems(unittest.TestCase):
    def test_binary_out_of_range(self) -> None:
        problems = payload_problems({"probability_yes": 0.0005}, {})
        self.assertEqual(len(problems), 1)
        self.assertEqual(payload_problems({"probability_yes": 0.001}, {}), [])
        self.assertEqual(payload_problems({"probability_yes": 0.999}, {}), [])

    def test_multiple_choice_checks(self) -> None:
        snap = {"options": ["A", "B"]}
        self.assertEqual(
            payload_problems({"probability_yes_per_category": {"A": 0.6, "B": 0.4}}, snap),
            [],
        )
        self.assertTrue(
            payload_problems({"probability_yes_per_category": {"A": 0.6, "C": 0.4}}, snap)
        )
        self.assertTrue(
            payload_problems({"probability_yes_per_category": {"A": 0.6, "B": 0.6}}, snap)
        )
        self.assertTrue(
            payload_problems({"probability_yes_per_category": {"A": 0.9995, "B": 0.0005}}, snap)
        )

    def test_cdf_short_and_steep_fails(self) -> None:
        snap = {
            "cdf_size": 201,
            "open_lower_bound": False,
            "open_upper_bound": False,
        }
        problems = payload_problems({"continuous_cdf": [0.0, 0.5, 1.0]}, snap)
        self.assertGreaterEqual(len(problems), 1)

    def test_library_cdfs_pass_all_bound_combinations(self) -> None:
        for cdf_size in (201, 11):
            for open_lower in (False, True):
                for open_upper in (False, True):
                    q = NumericQuestion(
                        question_text="Q",
                        lower_bound=0.0,
                        upper_bound=100.0,
                        open_lower_bound=open_lower,
                        open_upper_bound=open_upper,
                        cdf_size=cdf_size,
                    )
                    dist = NumericDistribution.from_question(_sample_percentiles(), q)
                    payload = prediction_to_payload(dist, q)
                    assert payload is not None
                    snap = question_snapshot(q)
                    self.assertEqual(
                        payload_problems(payload, snap),
                        [],
                        msg=f"Failed for cdf_size={cdf_size}, open_lower={open_lower}, open_upper={open_upper}",
                    )


class TestRecordSerialization(unittest.TestCase):
    def _sample_record(self) -> ForecastRecord:
        return ForecastRecord(
            schema_version=SCHEMA_VERSION,
            record_id="rec1",
            run_id="run1",
            variant="variant-a",
            account="main",
            config_hash="0123456789ab",
            source_hash="fedcba987654",
            question_id=47001,
            post_id=47236,
            question_type="binary",
            question={"title": "Q?"},
            already_forecasted=False,
            started_at="2026-12-22T00:00:00+00:00",
            predicted_at="2026-12-22T00:00:10+00:00",
            finished_at="2026-12-22T00:00:11+00:00",
            status="ok",
            error=None,
            research=[
                ResearchEntry(
                    researcher="no_research",
                    status="empty",
                    text_sha256=None,
                    chars=0,
                    seconds=0.01,
                    error=None,
                )
            ],
            members=[
                MemberEntry(
                    status="ok",
                    value={"probability_yes": 0.25},
                    research_sha256=None,
                    reasoning_sha256="abc",
                    seconds=1.2,
                    error_stage=None,
                    error=None,
                )
            ],
            members_configured=1,
            members_used=1,
            aggregation="median(1)",
            payload={"probability_yes": 0.25},
            payload_problems=[],
            publish=False,
            submit_status="dry_run",
            submitted_at=None,
            submit_error=None,
            comment_status="not_attempted",
            cost_usd=None,
            llm_calls=None,
        )

    def test_round_trip_and_unknown_fields_ignored(self) -> None:
        rec = self._sample_record()
        data = rec.to_json_dict()
        data["future_extra_field"] = "ignored"
        parsed = ForecastRecord.from_json_dict(data)
        self.assertEqual(parsed, rec)

        ev = LogEvent(
            schema_version=SCHEMA_VERSION,
            event="run_started",
            run_id="run1",
            at="2026-12-22T00:00:00+00:00",
            question_id=None,
            data={"variant": "variant-a"},
        )
        ev_dict = ev.to_json_dict()
        ev_dict["extra"] = 123
        self.assertEqual(LogEvent.from_json_dict(ev_dict), ev)

    def test_unsupported_schema_and_missing_field(self) -> None:
        data = self._sample_record().to_json_dict()
        data["schema_version"] = SCHEMA_VERSION + 1
        with self.assertRaises(UnsupportedSchemaError):
            ForecastRecord.from_json_dict(data)

        data2 = self._sample_record().to_json_dict()
        del data2["question_id"]
        with self.assertRaises(KeyError):
            ForecastRecord.from_json_dict(data2)

    def test_old_member_format_still_parses_and_llm_calls_round_trip(self) -> None:
        raw = self._sample_record().to_json_dict()
        # Simulate pre-upgrade member dict without the 5 new optional fields
        for key in ("member", "model", "link", "tries", "earlier_errors"):
            raw["members"][0].pop(key, None)
        parsed = ForecastRecord.from_json_dict(raw)
        self.assertIsNone(parsed.members[0].member)
        self.assertIsNone(parsed.members[0].model)
        self.assertIsNone(parsed.members[0].link)
        self.assertIsNone(parsed.members[0].tries)
        self.assertIsNone(parsed.members[0].earlier_errors)
        self.assertIsNone(parsed.llm_calls)

        call = LlmCall(
            role="default",
            member=0,
            member_try=1,
            model="gemini/gemma-4-26b-a4b-it",
            response_model="gemma-4-26b-a4b-it",
            provider=None,
            link=1,
            attempt=1,
            started_at="2026-12-22T00:00:01+00:00",
            seconds=1.5,
            outcome="ok",
            finish_reason="stop",
            http_status=200,
            prompt_tokens=100,
            completion_tokens=50,
            reply_sha256="deadbeef",
            error=None,
        )
        raw_with_calls = dict(raw, llm_calls=[call.to_json_dict()])
        parsed2 = ForecastRecord.from_json_dict(raw_with_calls)
        self.assertEqual(parsed2.llm_calls, [call])

        # Old LlmCall lines without cost_usd, cost_source, reasoning_tokens still parse
        old_call_dict = call.to_json_dict()
        for key in ("cost_usd", "cost_source", "reasoning_tokens"):
            old_call_dict.pop(key, None)
        parsed_old_call = LlmCall.from_json_dict(old_call_dict)
        self.assertIsNone(parsed_old_call.cost_usd)
        self.assertIsNone(parsed_old_call.cost_source)
        self.assertIsNone(parsed_old_call.reasoning_tokens)

        rich_call = LlmCall(
            role="default",
            member=0,
            member_try=1,
            model="openrouter/google/gemma-4-31b-it:free",
            response_model="google/gemma-4-31b-it",
            provider="google",
            link=2,
            attempt=1,
            started_at="2026-12-22T00:00:02+00:00",
            seconds=2.0,
            outcome="ok",
            finish_reason="stop",
            http_status=200,
            prompt_tokens=120,
            completion_tokens=80,
            reply_sha256="cafebabe",
            error=None,
            cost_usd=0.002,
            cost_source="reported",
            reasoning_tokens=30,
        )
        self.assertEqual(LlmCall.from_json_dict(rich_call.to_json_dict()), rich_call)

    def test_degraded_reasons_ordering(self) -> None:
        healthy = self._sample_record()
        self.assertEqual(degraded_reasons(healthy), [])

        degraded = ForecastRecord(
            **{
                **healthy.to_json_dict(),
                "research": [
                    ResearchEntry(
                        researcher="r",
                        status="error",
                        text_sha256=None,
                        chars=0,
                        seconds=1.0,
                        error="timeout",
                    )
                ],
                "members": [
                    MemberEntry(
                        status="ok",
                        value={"probability_yes": 0.4},
                        research_sha256=None,
                        reasoning_sha256="h",
                        seconds=1.0,
                        error_stage=None,
                        error=None,
                        member=0,
                        model="gemini/gemma-4-26b-a4b-it",
                        link=1,
                        tries=1,
                        earlier_errors=[],
                    )
                ],
                "members_configured": 5,
                "members_used": 1,
            }
        )
        self.assertEqual(
            degraded_reasons(degraded),
            ["fallback_model", "research_error", "missing_members"],
        )

        stopped = LlmCall(
            role="default",
            member=0,
            member_try=1,
            model="openrouter/z-ai/glm-5.3",
            response_model=None,
            provider=None,
            link=0,
            attempt=0,
            started_at="2027-01-01T00:00:00+00:00",
            seconds=0.0,
            outcome="skipped_budget",
            finish_reason=None,
            http_status=None,
            prompt_tokens=None,
            completion_tokens=None,
            reply_sha256=None,
            error=None,
        )
        self.assertEqual(
            degraded_reasons(replace(degraded, llm_calls=[stopped])),
            ["fallback_model", "research_error", "missing_members", "budget_exhausted"],
        )


if __name__ == "__main__":
    unittest.main()
