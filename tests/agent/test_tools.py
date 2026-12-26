from __future__ import annotations

import asyncio
import unittest
from datetime import date
from pathlib import Path
from typing import Any

from agent.fred import FredClient, FredSeries
from agent.limits import TOOL_NAMES, AgentLimits
from agent.loop import load_texts
from agent.search import SearchHit
from agent.tools import Tool, Toolbox, ToolResult, build_toolbox
from agent.web import Page, PageError, PageRefused


class _FakeFred(FredClient):
    def __init__(self) -> None:
        super().__init__("unused-key")

    def search(self, text: str) -> list[dict[str, str]]:
        return [
            {
                "id": "DGS10",
                "title": "10-Year Treasury",
                "units": "Percent",
                "frequency": "Daily",
                "seasonal_adjustment": "NSA",
                "last_date": "2026-12-22",
            }
        ]

    def series(self, series_id: str) -> FredSeries:
        dates = tuple(date(2026, 11, 1 + i) for i in range(30))
        values = tuple(4.0 + (i % 5) * 0.1 for i in range(30))
        return FredSeries(
            series_id=series_id,
            title="10-Year Treasury",
            units="Percent",
            frequency="Daily, 7-Day",
            seasonal_adjustment="Not Seasonally Adjusted",
            last_updated="2026-11-30",
            dates=dates,
            values=values,
        )


class TestTools(unittest.TestCase):
    def _limits(self, **overrides: Any) -> AgentLimits:
        base = {
            "max_steps": 12,
            "max_searches": 4,
            "max_pages": 6,
            "max_result_chars": 4000,
            "max_context_chars": 36000,
        }
        base.update(overrides)
        return AgentLimits(**base)

    def test_describe_with_all_tools_fits_under_4000_chars(self) -> None:
        tb = build_toolbox(
            TOOL_NAMES,
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [],
            fred=_FakeFred(),
        )
        desc = tb.describe()
        self.assertLessEqual(len(desc), 4000)
        for expected in (
            "fred_search",
            "fred_series",
            "open_page",
            "web_search",
            "range_from_values",
            "summarize_values",
            "count_range",
        ):
            self.assertIn(expected, desc)
        ws_line = next(ln for ln in desc.splitlines() if ln.startswith("- web_search:"))
        self.assertFalse(any(ch.isdigit() for ch in ws_line), ws_line)
        self.assertIn("leave it out for history, rules and background.", ws_line)

    def test_page_limit_cache_and_find(self) -> None:
        reads: list[str] = []

        def fake_read(url: str) -> Page:
            reads.append(url)
            return Page(
                url=url,
                text="prefix " + "foo target_word bar " + "x" * 1000,
                truncated=False,
                attempts=1,
            )

        tb = build_toolbox(
            ("open_page",),
            self._limits(max_pages=1),
            read_page=fake_read,
            search=None,
            fred=None,
        )
        r1 = asyncio.run(tb.call("open_page", {"url": "https://a.example/p1"}, timeout_s=5.0))
        self.assertEqual(r1.status, "ok")
        self.assertTrue(r1.keep_text)

        # Same address again with find -> cached, no download, ok
        r2 = asyncio.run(
            tb.call(
                "open_page", {"url": "https://a.example/p1", "find": "TARGET_WORD"}, timeout_s=5.0
            )
        )
        self.assertEqual(r2.status, "ok")
        self.assertIn("target_word", r2.text)
        self.assertEqual(len(reads), 1)

        # Second distinct address -> limit
        r3 = asyncio.run(tb.call("open_page", {"url": "https://a.example/p2"}, timeout_s=5.0))
        self.assertEqual(r3.status, "limit")
        self.assertEqual(len(reads), 1)
        self.assertTrue(tb.usage().evidence)

    def test_crash_hides_secret_and_refused_and_fred_keep_text_false(self) -> None:
        async def boom(args: Any) -> ToolResult:
            raise RuntimeError("super-secret-value")

        tb_crash = Toolbox([Tool(name="x", usage="u", run=boom)], self._limits())
        res = asyncio.run(tb_crash.call("x", {}, timeout_s=5.0))
        self.assertEqual(res.status, "error")
        self.assertIn("RuntimeError", res.text)
        self.assertNotIn("super-secret-value", res.text)

        tb_refused = build_toolbox(
            ("open_page", "fred", "web_search"),
            self._limits(),
            read_page=lambda u: (_ for _ in ()).throw(PageRefused("nope", reason="robots")),
            search=lambda q, recent_days=None: [
                SearchHit(title="T", url="https://e.org", published="2027-01-01", snippet="S")
            ],
            fred=_FakeFred(),
        )
        r_ref = asyncio.run(tb_refused.call("open_page", {"url": "https://e.org"}, timeout_s=5.0))
        self.assertEqual(r_ref.status, "refused")
        self.assertEqual(r_ref.log["reason"], "robots")

        r_fred = asyncio.run(
            tb_refused.call(
                "fred_series",
                {"series_id": "DGS10", "target_date": "2026-12-03", "threshold": 4.2},
                timeout_s=5.0,
            )
        )
        self.assertEqual(r_fred.status, "ok")
        self.assertFalse(r_fred.keep_text)
        self.assertIn("trend=removed", r_fred.text)
        self.assertIn("scale=level", r_fred.text)
        self.assertIn("do not copy the values", r_fred.text)

        # Missing backend raises ValueError
        with self.assertRaises(ValueError):
            build_toolbox(
                ("fred",),
                self._limits(),
                read_page=lambda u: (_ for _ in ()).throw(PageError("no")),
                search=None,
                fred=None,
            )

    def test_large_series_values_and_percentiles_keep_precision_without_exponent(self) -> None:
        class _LargeFred(FredClient):
            def __init__(self) -> None:
                super().__init__("unused-key")

            def series(self, series_id: str) -> FredSeries:
                from datetime import timedelta

                base = date(2025, 1, 1)
                dates = tuple(base + timedelta(days=7 * i) for i in range(40))
                values = tuple(6743030.5 + ((i % 7) - 3) * 1.25 for i in range(40))
                return FredSeries(
                    series_id=series_id,
                    title="Assets: Total Assets",
                    units="Millions of U.S. Dollars",
                    frequency="Weekly, As of Wednesday",
                    seasonal_adjustment="Not Seasonally Adjusted",
                    last_updated="2025-10-01",
                    dates=dates,
                    values=values,
                )

        tb = build_toolbox(
            ("fred",),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=None,
            fred=_LargeFred(),
        )
        res = asyncio.run(
            tb.call(
                "fred_series",
                {"series_id": "WALCL", "target_date": "2025-10-15", "threshold": 6743031.5},
                timeout_s=5.0,
            )
        )
        self.assertEqual(res.status, "ok")
        self.assertIn("6743030.5", res.text)
        self.assertIn("6743031.5", res.text)
        self.assertNotIn("e+06", res.text.lower())
        pct_line = next(line for line in res.text.splitlines() if line.startswith("Percentiles:"))
        pct_values = [part.split("=", 1)[1] for part in pct_line.split(": ", 1)[1].split(", ")]
        self.assertGreater(len(set(pct_values)), 1)

    def test_web_search_empty_hits_ok_without_evidence_and_nonempty_sets_evidence(self) -> None:
        tb_empty = build_toolbox(
            ("web_search",),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [],
            fred=None,
        )
        r_empty = asyncio.run(tb_empty.call("web_search", {"query": "nothing"}, timeout_s=5.0))
        self.assertEqual(r_empty.status, "ok")
        self.assertFalse(tb_empty.usage().evidence)

        tb_hit = build_toolbox(
            ("web_search",),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [
                SearchHit(title="Hit", url="https://e.org/1", published="2027-01-01", snippet="S")
            ],
            fred=None,
        )
        r_hit = asyncio.run(tb_hit.call("web_search", {"query": "something"}, timeout_s=5.0))
        self.assertEqual(r_hit.status, "ok")
        self.assertTrue(tb_hit.usage().evidence)

    def test_open_page_pagination_returns_every_character_once(self) -> None:
        import re

        full_text = "".join(f"{i:04d}|" for i in range(1800))
        self.assertEqual(len(full_text), 9000)

        tb = build_toolbox(
            ("open_page",),
            self._limits(max_result_chars=4000),
            read_page=lambda u: Page(url=u, text=full_text, truncated=False, attempts=1),
            search=None,
            fred=None,
        )

        collected: list[str] = []
        start = 0
        for _ in range(10):
            res = asyncio.run(
                tb.call(
                    "open_page", {"url": "https://a.example/long", "start": start}, timeout_s=5.0
                )
            )
            self.assertEqual(res.status, "ok")
            self.assertLessEqual(len(res.text), 4000)

            first_line, rest = res.text.split("\n", 1)
            m_hdr = re.fullmatch(r"\[chars (\d+)\.\.(\d+) of (\d+) total\]", first_line)
            self.assertIsNotNone(m_hdr, msg=f"unexpected header: {first_line!r}")
            assert m_hdr is not None
            lo, hi, total = int(m_hdr.group(1)), int(m_hdr.group(2)), int(m_hdr.group(3))
            self.assertEqual(lo, start)
            self.assertEqual(total, 9000)

            m_next = re.search(r"\n\[more text: use start=(\d+) to continue\]\Z", rest)
            if m_next is not None:
                chunk = rest[: m_next.start()]
                next_start = int(m_next.group(1))
                self.assertEqual(next_start, hi)
                self.assertEqual(len(chunk), hi - lo)
                collected.append(chunk)
                start = next_start
            else:
                self.assertEqual(hi, total)
                self.assertEqual(len(rest), hi - lo)
                collected.append(rest)
                break
        else:
            self.fail("pagination did not finish within 10 calls")

        self.assertEqual("".join(collected), full_text)

    def test_search_limit_weekly_trend_removed_and_few_windows_boundary(self) -> None:
        # 1. Search over max_searches returns "limit" and does not reach the backend
        calls = {"n": 0}

        def count_search(query: str, *, recent_days: int | None = None) -> list[SearchHit]:
            calls["n"] += 1
            return [SearchHit(title="T", url="https://e.org/1", published=None, snippet="S")]

        tb_s = build_toolbox(
            ("web_search",),
            self._limits(max_searches=1),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=count_search,
            fred=None,
        )
        r1 = asyncio.run(tb_s.call("web_search", {"query": "first"}, timeout_s=5.0))
        r2 = asyncio.run(tb_s.call("web_search", {"query": "second"}, timeout_s=5.0))
        self.assertEqual(r1.status, "ok")
        self.assertEqual(r2.status, "limit")
        self.assertEqual(calls["n"], 1)

        # 2. Weekly series has trend removed (and Monthly keeps trend)
        from datetime import timedelta

        class _FreqFred(FredClient):
            def __init__(self, freq: str, n_obs: int) -> None:
                super().__init__("unused")
                self._freq = freq
                self._n_obs = n_obs

            def series(self, series_id: str) -> FredSeries:
                if self._freq.startswith("Weekly"):
                    base = date(2025, 1, 3)
                    dates = tuple(base + timedelta(days=7 * i) for i in range(self._n_obs))
                else:
                    dates = tuple(date(2022 + i // 12, (i % 12) + 1, 1) for i in range(self._n_obs))
                values = tuple(100.0 + float(i) + (i % 3) for i in range(self._n_obs))
                return FredSeries(
                    series_id=series_id,
                    title="Test Series",
                    units="Index",
                    frequency=self._freq,
                    seasonal_adjustment="SA",
                    last_updated="2026-01-01",
                    dates=dates,
                    values=values,
                )

        tb_wk = build_toolbox(
            ("fred",),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=None,
            fred=_FreqFred("Weekly, Ending Friday", 40),
        )
        r_wk = asyncio.run(
            tb_wk.call(
                "fred_series", {"series_id": "WK1", "target_date": "2025-10-24"}, timeout_s=5.0
            )
        )
        self.assertEqual(r_wk.status, "ok")
        self.assertIn("trend=removed", r_wk.text)

        tb_mo = build_toolbox(
            ("fred",),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=None,
            fred=_FreqFred("Monthly", 40),
        )
        r_mo = asyncio.run(
            tb_mo.call(
                "fred_series", {"series_id": "MO1", "target_date": "2025-07-01"}, timeout_s=5.0
            )
        )
        self.assertEqual(r_mo.status, "ok")
        self.assertIn("trend=kept", r_mo.text)

        # 3. "Few independent past windows" appears under 10 windows (9) and not at 10+
        tb_calc = build_toolbox(
            ("calc",),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=None,
            fred=None,
        )
        vals_9 = [100.0 + (i % 5) for i in range(30)]  # (30 - 3) // 3 = 9 independent windows
        vals_10 = [100.0 + (i % 5) for i in range(33)]  # (33 - 3) // 3 = 10 independent windows
        r_9 = asyncio.run(
            tb_calc.call("range_from_values", {"values": vals_9, "steps": 3}, timeout_s=5.0)
        )
        r_10 = asyncio.run(
            tb_calc.call("range_from_values", {"values": vals_10, "steps": 3}, timeout_s=5.0)
        )
        self.assertEqual(r_9.status, "ok")
        self.assertEqual(r_10.status, "ok")
        self.assertIn("Few independent past windows", r_9.text)
        self.assertNotIn("Few independent past windows", r_10.text)

        # Also check the same < 10 vs >= 10 boundary on fred_series
        tb_f9 = build_toolbox(
            ("fred",),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=None,
            fred=_FreqFred("Weekly, Ending Friday", 30),
        )
        # Last date of 30 weeks from 2025-01-03 is 2025-07-25; +3 weeks = 2025-08-15 -> 9 indep windows
        r_f9 = asyncio.run(
            tb_f9.call(
                "fred_series", {"series_id": "W9", "target_date": "2025-08-15"}, timeout_s=5.0
            )
        )
        self.assertIn("Few independent past windows", r_f9.text)

        tb_f10 = build_toolbox(
            ("fred",),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=None,
            fred=_FreqFred("Weekly, Ending Friday", 33),
        )
        # Last date of 33 weeks from 2025-01-03 is 2025-08-15; +3 weeks = 2025-09-05 -> 10 indep windows
        r_f10 = asyncio.run(
            tb_f10.call(
                "fred_series", {"series_id": "W10", "target_date": "2025-09-05"}, timeout_s=5.0
            )
        )
        self.assertNotIn("Few independent past windows", r_f10.text)

    def test_has_and_lookup_counters(self) -> None:
        tb = build_toolbox(
            ("web_search", "open_page", "calc"),
            self._limits(),
            read_page=lambda u: (_ for _ in ()).throw(PageRefused("blocked", reason="robots")),
            search=lambda q, recent_days=None: (
                []
                if q == "empty"
                else [SearchHit(title="Hit", url="https://e.org/1", published=None, snippet="S")]
            ),
            fred=None,
        )
        self.assertTrue(tb.has("web_search"))
        self.assertTrue(tb.has("open_page"))
        self.assertTrue(tb.has("summarize_values"))
        self.assertFalse(tb.has("fred_series"))
        self.assertFalse(tb.has("missing_tool"))

        # Calc tool does not count as a lookup
        asyncio.run(tb.call("summarize_values", {"values": [1, 2, 3, 4, 5]}, timeout_s=5.0))
        u0 = tb.usage()
        self.assertEqual(u0.lookups_tried, 0)
        self.assertEqual(u0.lookups_useful, 0)
        self.assertFalse(u0.evidence)

        # Empty search and refused page count as tried, not useful
        asyncio.run(tb.call("web_search", {"query": "empty"}, timeout_s=5.0))
        asyncio.run(tb.call("open_page", {"url": "https://e.org/a"}, timeout_s=5.0))
        asyncio.run(tb.call("web_search", {}, timeout_s=5.0))
        u1 = tb.usage()
        self.assertEqual(u1.lookups_tried, 3)
        self.assertEqual(u1.lookups_useful, 0)
        self.assertFalse(u1.evidence)

        # Search with results counts as tried and useful
        asyncio.run(tb.call("web_search", {"query": "news"}, timeout_s=5.0))
        u2 = tb.usage()
        self.assertEqual(u2.lookups_tried, 4)
        self.assertEqual(u2.lookups_useful, 1)
        self.assertTrue(u2.evidence)

    def test_fred_series_hints_description_and_texts(self) -> None:
        tb = build_toolbox(
            TOOL_NAMES,
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [],
            fred=_FakeFred(),
        )

        # T7: describe() contains updated guidance and stays <= 4000 chars
        desc = tb.describe()
        self.assertIn("only then is the chance calculated", desc)
        self.assertLessEqual(len(desc), 4000)

        first_hint = (
            "No range or chance was calculated, because target_date was left out. "
            "If the question asks about this series on or before a date, call fred_series again "
            "with target_date, and with threshold if it asks whether the series is above, below or "
            "reaches a value. Do not copy the values into another tool."
        )
        second_hint = (
            "No chance was calculated, because threshold was left out. "
            "If the question asks whether the series is above, below or reaches a value, "
            "call fred_series again with target_date and threshold. "
            "If it asks for a number, the percentiles are enough."
        )

        # T1: only series_id, and with target_date=None
        for args in ({"series_id": "DGS10"}, {"series_id": "DGS10", "target_date": None}):
            res = asyncio.run(tb.call("fred_series", args, timeout_s=5.0))
            self.assertEqual(res.status, "ok")
            self.assertEqual(res.hint, first_hint)
            self.assertNotIn(first_hint, res.text)
            self.assertEqual(res.log, {"last_date": "2026-11-30", "steps": None})

        # T2: threshold given without target_date -> first hint
        r2 = asyncio.run(
            tb.call("fred_series", {"series_id": "DGS10", "threshold": 4.2}, timeout_s=5.0)
        )
        self.assertEqual(r2.status, "ok")
        self.assertEqual(r2.hint, first_hint)

        # T3: target_date without threshold, and with threshold=None -> second hint
        for args in (
            {"series_id": "DGS10", "target_date": "2026-12-03"},
            {"series_id": "DGS10", "target_date": "2026-12-03", "threshold": None},
        ):
            r3 = asyncio.run(tb.call("fred_series", args, timeout_s=5.0))
            self.assertEqual(r3.status, "ok")
            self.assertEqual(r3.hint, second_hint)
            self.assertNotIn(second_hint, r3.text)
            self.assertIn("Percentiles:", r3.text)
            self.assertEqual(r3.log["steps"], 3)

        # T4: target_date + threshold (4.2 and 0) -> hint None, prob_above= in text
        for thresh in (4.2, 0):
            r4 = asyncio.run(
                tb.call(
                    "fred_series",
                    {"series_id": "DGS10", "target_date": "2026-12-03", "threshold": thresh},
                    timeout_s=5.0,
                )
            )
            self.assertEqual(r4.status, "ok")
            self.assertIsNone(r4.hint)
            self.assertIn("prob_above=", r4.text)

        # T5: range failed (target_date == last_date) -> Range note, hint None
        r5 = asyncio.run(
            tb.call(
                "fred_series", {"series_id": "DGS10", "target_date": "2026-11-30"}, timeout_s=5.0
            )
        )
        self.assertEqual(r5.status, "ok")
        self.assertIn("Range note:", r5.text)
        self.assertIsNone(r5.hint)

        # T6: invalid threshold string -> error, hint None
        r6 = asyncio.run(
            tb.call("fred_series", {"series_id": "DGS10", "threshold": "4.2"}, timeout_s=5.0)
        )
        self.assertEqual(r6.status, "error")
        self.assertEqual(r6.log["error"], "invalid threshold")
        self.assertIsNone(r6.hint)

        # T8: loaded playbook and MARKET method start mention threshold
        texts, _ = load_texts(Path("agent"), today=date(2026, 12, 26))
        phrase = "with threshold if the question asks about passing a value"
        self.assertIn(phrase, texts.playbook)
        market_cls = next(c for c in texts.methods if c.name == "MARKET")
        self.assertIn(phrase, market_cls.start)


if __name__ == "__main__":
    unittest.main()
