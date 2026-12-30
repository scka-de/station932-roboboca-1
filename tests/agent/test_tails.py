from __future__ import annotations

import itertools
import random
import unittest
from datetime import UTC, datetime

from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile
from forecasting_tools.data_models.questions import DateQuestion

from agent.calc import LEVELS
from agent.tails import location_of, tail_points, value_at

B = [30, 34, 40, 47, 50, 53, 60, 66, 70]
C = [15, 20, 25, 30, 40, 46, 50]
LINEAR = {"lower": 0.0, "upper": 100.0, "zero_point": None}
LOG = {"lower": 10.0, "upper": 1000.0, "zero_point": 0.0}
LOG_FROM_ONE = {"lower": 1.0, "upper": 1000.0, "zero_point": 0.0}
NOW = datetime(2026, 12, 29, tzinfo=UTC).timestamp()


def _ts(text: str) -> float:
    return datetime.fromisoformat(text).replace(tzinfo=UTC).timestamp()


V = [
    _ts(day)
    for day in (
        "2027-03-15",
        "2027-05-20",
        "2027-08-01",
        "2027-12-01",
        "2028-03-01",
        "2028-07-01",
        "2029-04-01",
        "2030-06-01",
        "2032-01-01",
    )
]
MINUTE = 60.0


class TestTails(unittest.TestCase):
    def _check(
        self,
        got: list[tuple[float, float]],
        want: list[tuple[float, float]],
        *,
        value_tol: float,
        level_tol: float = 1e-6,
    ) -> None:
        self.assertEqual(len(got), len(want), f"{got} != {want}")
        for (lv, val), (want_lv, want_val) in zip(got, want, strict=True):
            self.assertAlmostEqual(lv, want_lv, delta=level_tol)
            self.assertAlmostEqual(val, want_val, delta=value_tol)

    def _linear(self, values: list[float], **kwargs: object) -> tuple[list, list]:
        return tail_points(values, **LINEAR, **kwargs)  # type: ignore[arg-type]

    def test_scale_round_trip(self) -> None:
        for zero_point, lower, upper in ((None, 0.0, 100.0), (0.0, 10.0, 1000.0)):
            for place in (0.0, 0.1, 0.5, 0.99, 1.0):
                value = value_at(place, lower, upper, zero_point)
                self.assertAlmostEqual(location_of(value, lower, upper, zero_point), place)
        with self.assertRaises(ValueError):
            location_of(-5.0, 10.0, 1000.0, 0.0)

    def test_t1_open_bounds(self) -> None:
        low, up = self._linear(B, open_lower=True, open_upper=True)
        tol = 1e-4 * 100
        self._check(
            low,
            [(0.01, 0), (0.02, 22.6697), (0.03, 25.9134), (0.04, 28.2149)],
            value_tol=tol,
        )
        self._check(
            up,
            [(0.96, 71.7851), (0.97, 74.0866), (0.98, 77.3303), (0.99, 100)],
            value_tol=tol,
        )

    def test_t2_closed_bounds(self) -> None:
        low, up = self._linear(B, open_lower=False, open_upper=False)
        tol = 1e-4 * 100
        self._check(low, [(0.02, 22.9470), (0.03, 26.0378), (0.04, 28.2617)], value_tol=tol)
        self._check(up, [(0.96, 71.7383), (0.97, 73.9622), (0.98, 77.0530)], value_tol=tol)

    def test_t3_p5_close_to_the_bound(self) -> None:
        values = [5, 9, *C]
        low, _ = self._linear(values, open_lower=True, open_upper=True)
        self._check(low, [(0.026763, 0), (0.03, 0.9134), (0.04, 3.2149)], value_tol=0.01)
        low, _ = self._linear(values, open_lower=False, open_upper=False)
        self._check(low, [(0.02, 2.3848), (0.03, 3.3547), (0.04, 4.2196)], value_tol=0.01)

    def test_t4_to_t6_nothing_to_add(self) -> None:
        low, up = self._linear([0, 4, 10, 20, 25, 30, 40, 46, 50], open_lower=True, open_upper=True)
        self.assertEqual(low, [])
        self._check(
            up,
            [(0.96, 52.2314), (0.97, 55.1083), (0.98, 59.1629), (0.99, 100)],
            value_tol=0.01,
        )
        low, up = self._linear([30] * 5 + [35, 40, 46, 50], open_lower=True, open_upper=True)
        self.assertEqual(low, [])
        self.assertTrue(up)
        low, _ = self._linear(
            [0.9, 4, 10, 20, 25, 30, 40, 46, 50], open_lower=False, open_upper=True
        )
        self.assertEqual(low, [])

    def test_closed_bound_drops_points_inside_the_margin(self) -> None:
        """The outermost point would lie 0.63 from the bound, inside the margin of 1: no points."""
        low, _ = self._linear(
            [1.5, 4, 10, 20, 25, 30, 40, 46, 50], open_lower=False, open_upper=True
        )
        self.assertEqual(low, [])
        _, up = self._linear(
            [50, 54, 60, 70, 75, 80, 90, 96, 98.5], open_lower=True, open_upper=False
        )
        self.assertEqual(up, [])

    def test_t7_log_scale(self) -> None:
        values = [20, 30, 50, 90, 120, 160, 300, 450, 600]
        low, up = tail_points(values, **LOG, open_lower=True, open_upper=True)
        self._check(
            low,
            [(0.021269, 10), (0.03, 13.2168), (0.04, 16.6895)],
            value_tol=0.01,
            level_tol=1e-5,
        )
        self._check(
            up,
            [(0.96, 692.691), (0.97, 833.627), (0.977387, 1000)],
            value_tol=0.01,
            level_tol=1e-5,
        )
        values = [8, 12, 20, 40, 60, 90, 200, 350, 500]
        low, up = tail_points(values, **LOG_FROM_ONE, open_lower=False, open_upper=False)
        self._check(low, [(0.02, 4.1579), (0.03, 5.5057), (0.04, 6.7798)], value_tol=0.01)
        self._check(up, [(0.96, 552.823), (0.97, 619.541), (0.98, 706.723)], value_tol=0.01)

    def test_t7c_p5_on_the_zero_point(self) -> None:
        values = [0, 3, 20, 40, 60, 90, 200, 350, 500]
        low, up = tail_points(values, **LOG_FROM_ONE, open_lower=True, open_upper=True)
        self.assertEqual(low, [])
        self._check(
            up,
            [(0.96, 604.171), (0.97, 771.119), (0.977919, 1000)],
            value_tol=0.01,
            level_tol=1e-5,
        )

    def _dates(self, values: list[float], lower: str, upper: str, **kwargs: object) -> tuple:
        return tail_points(
            values,
            lower=_ts(lower),
            upper=_ts(upper),
            zero_point=None,
            now=NOW,
            **kwargs,  # type: ignore[arg-type]
        )

    def test_t8_t10_past_of_dates(self) -> None:
        low, up = self._dates(V, "2022-05-29", "2027-05-27", open_lower=False, open_upper=True)
        self._check(low, [(0.005, NOW)], value_tol=MINUTE)
        self.assertEqual(up, [])
        low, up = self._dates(V, "2026-12-22", "2028-12-22", open_lower=False, open_upper=True)
        self.assertEqual(low, [])
        low, up = self._dates(V, "2022-05-29", "2033-05-27", open_lower=True, open_upper=True)
        self._check(low, [(0.005, NOW)], value_tol=MINUTE)
        self._check(
            up,
            [(0.96, _ts("2032-09-15T09:36")), (0.967867, _ts("2033-05-27"))],
            value_tol=MINUTE,
            level_tol=1e-5,
        )

    def test_t9b_p5_less_than_one_step_after_now(self) -> None:
        for p5, expected in (("2027-01-08", False), ("2027-01-28", True)):
            low, _ = self._dates(
                [_ts(p5), *V[1:]], "2022-05-29", "2033-05-27", open_lower=True, open_upper=True
            )
            self.assertEqual(bool(low), expected, p5)

    def test_t11_t12_dates_without_a_past_to_cut(self) -> None:
        low, _ = self._dates(
            [_ts("2026-12-01"), *V[1:]],
            "2022-05-29",
            "2033-05-27",
            open_lower=False,
            open_upper=True,
        )
        self._check(
            low,
            [
                (0.02, _ts("2026-01-27T10:53")),
                (0.03, _ts("2026-06-12T02:23")),
                (0.04, _ts("2026-09-16T19:11")),
            ],
            value_tol=MINUTE,
        )
        low, _ = self._dates(V, "2027-01-15", "2033-05-27", open_lower=False, open_upper=True)
        self._check(
            low,
            [
                (0.02, _ts("2027-02-10T15:06")),
                (0.03, _ts("2027-02-22T06:23")),
                (0.04, _ts("2027-03-05T00:20")),
            ],
            value_tol=MINUTE,
        )

    def test_t13_t14_discrete(self) -> None:
        spec = {"lower": -0.5, "upper": 15.5, "zero_point": None, "outcomes": 16}
        low, up = tail_points(
            [1, 2, 4, 5, 6, 7, 9, 10, 11], **spec, open_lower=False, open_upper=False
        )
        tol = 1e-4 * 16
        self._check(low, [(0.02, 0.2387), (0.03, 0.5259), (0.04, 0.7770)], value_tol=tol)
        self._check(up, [(0.96, 11.3943), (0.97, 11.8858), (0.98, 12.5390)], value_tol=tol)
        low, _ = tail_points(
            [2, 2, 2, 3, 3, 4, 5, 6, 7],
            lower=-0.5,
            upper=10.5,
            zero_point=None,
            outcomes=11,
            open_lower=False,
            open_upper=True,
        )
        self._check(low, [(0.02, 0.8824), (0.03, 1.3279), (0.04, 1.6921)], value_tol=1e-4 * 11)

    def test_nine_values_are_needed(self) -> None:
        with self.assertRaises(ValueError):
            self._linear(B[:8], open_lower=True, open_upper=True)

    def test_p1_tails_always_fade(self) -> None:
        rng = random.Random(1)
        with_points = 0
        for _ in range(2000):
            kind = rng.choice(("linear", "log", "discrete"))
            open_lower, open_upper = rng.random() < 0.5, rng.random() < 0.5
            outcomes = None
            if kind == "log":
                lower, upper, zero_point = 1.0, 1000.0, 0.0
            elif kind == "discrete":
                outcomes = rng.randint(4, 100)
                lower, upper, zero_point = -0.5, outcomes - 0.5, None
            else:
                lower, upper, zero_point = 0.0, 100.0, None
            span = upper - lower
            low_edge = (
                (
                    max(zero_point, lower - 0.3 * span)
                    if zero_point is not None
                    else lower - 0.3 * span
                )
                if open_lower
                else lower
            )
            high_edge = upper + 0.3 * span if open_upper else upper
            raw = sorted(rng.uniform(low_edge, high_edge) for _ in range(9))
            if kind == "discrete" or rng.random() < 0.15:
                raw = [float(round(v)) for v in raw]
                if not open_lower:
                    raw = [max(lower, v) for v in raw]
                if not open_upper:
                    raw = [min(upper, v) for v in raw]
                if zero_point is not None:
                    raw = [max(zero_point, v) for v in raw]
            low, up = tail_points(
                raw,
                lower=lower,
                upper=upper,
                zero_point=zero_point,
                open_lower=open_lower,
                open_upper=open_upper,
                outcomes=outcomes,
            )
            with_points += bool(low or up)
            for side, points in ((0, low), (1, up)):
                if not points:
                    continue
                levels = [lv for lv, _ in points]
                self.assertEqual(levels, sorted(set(levels)))
                values = [v for _, v in points]
                self.assertEqual(values, sorted(values))
                self._assert_fading(
                    side, points, raw, (lower, upper, zero_point), (open_lower, open_upper)
                )
        self.assertGreater(with_points, 500)

    def _assert_fading(
        self,
        side: int,
        points: list[tuple[float, float]],
        raw: list[float],
        scale: tuple[float, float, float | None],
        opened: tuple[bool, bool],
    ) -> None:
        """The slope of the added tail never rises, from P5 (or P95) outwards to the bound."""
        lower, upper, zero_point = scale

        def place(value: float) -> float:
            return location_of(value, lower, upper, zero_point)

        if side == 0:
            chain = [(place(v), lv) for lv, v in reversed(points)]
            chain = [(place(raw[0]), 0.05), *chain]
            if not opened[0]:
                chain.append((0.0, 0.0))
        else:
            chain = [(1 - place(v), 1 - lv) for lv, v in points]
            chain = [(1 - place(raw[8]), 0.05), *reversed(chain)]
            if not opened[1]:
                chain.append((0.0, 0.0))
        slopes = []
        for (x_a, y_a), (x_b, y_b) in itertools.pairwise(chain):
            if x_a - x_b > 1e-12:
                slopes.append((y_a - y_b) / (x_a - x_b))
        for earlier, later in itertools.pairwise(slopes):
            self.assertLessEqual(later, earlier * (1 + 1e-9) + 1e-12)

    def test_p2_the_point_at_now_never_adds_to_the_past(self) -> None:
        rng = random.Random(2)
        lower, upper = _ts("2022-05-29"), _ts("2033-05-27")
        question = DateQuestion(
            question_text="When?",
            id_of_question=1,
            id_of_post=1,
            lower_bound=datetime.fromtimestamp(lower, UTC),
            upper_bound=datetime.fromtimestamp(upper, UTC),
            open_lower_bound=True,
            open_upper_bound=True,
            cdf_size=201,
        )
        step = (upper - lower) / 200
        place_now = (NOW - lower) / (upper - lower)

        def past_share(extra: list[tuple[float, float]], nine: list[float]) -> float:
            declared = sorted(
                [Percentile(percentile=lv, value=v) for lv, v in zip(LEVELS, nine, strict=True)]
                + [Percentile(percentile=lv, value=v) for lv, v in extra],
                key=lambda p: p.percentile,
            )
            cdf = NumericDistribution.from_question(declared, question).get_cdf()
            index = int(place_now * 200)
            frac = place_now * 200 - index
            return cdf[index].percentile * (1 - frac) + cdf[index + 1].percentile * frac

        added = 0
        for _ in range(100):
            first = NOW + rng.uniform(0.01, 60) * step
            gaps = sorted(rng.uniform(0, 400) * step for _ in range(8))
            nine = [first, *(first + g + (i + 1) * 1.0 for i, g in enumerate(gaps))]
            low, _ = tail_points(
                nine,
                lower=lower,
                upper=upper,
                zero_point=None,
                open_lower=True,
                open_upper=True,
                now=NOW,
            )
            if not low:
                continue
            added += 1
            self.assertLessEqual(past_share(low, nine), past_share([], nine) + 1e-4)
        self.assertGreater(added, 50)


if __name__ == "__main__":
    unittest.main()
