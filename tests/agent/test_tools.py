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
from agent.tools import Tool, Toolbox, ToolResult, build_toolbox, fit_snippets, is_old_value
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
        self.assertIn("Do not move the centre because of it", r_wk.text)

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
        self.assertNotIn("Do not move the centre because of it", r_mo.text)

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

    def test_fit_snippets_cases_and_random_property(self) -> None:
        import random

        # T1
        self.assertEqual(
            fit_snippets([180] * 5, [1020] * 5, 4000),
            [1020, 1020, 456, 300, 300],
        )
        # T2
        self.assertEqual(fit_snippets([100] * 3, [100, 1000, 1000], 1302), [100, 600, 300])
        # T3
        self.assertEqual(fit_snippets([100] * 5, [900] * 5, 1004), [100] * 5)
        # T4
        self.assertEqual(fit_snippets([900] * 5, [10] * 5, 4000), [10] * 4)
        # T5
        self.assertEqual(fit_snippets([180] * 2, [500] * 2, 4000), [500, 500])
        # T6
        self.assertEqual(fit_snippets([], [], 4000), [])
        with self.assertRaises(ValueError):
            fit_snippets([100], [100, 200], 4000)
        self.assertEqual(fit_snippets([5000], [10], 4000), [0])

        # T7: 200 random inputs, fixed seed
        rng = random.Random(20261227)
        for _ in range(200):
            count = rng.randint(1, 5)
            heads = [rng.randint(50, 700) for _ in range(count)]
            excerpts = [rng.randint(0, 1700) for _ in range(count)]
            kept = fit_snippets(heads, excerpts, 4000)
            n = len(kept)
            self.assertGreaterEqual(n, 1)
            self.assertLessEqual(n, count)
            total = sum(heads[:n]) + sum(kept) + (n - 1)
            self.assertLessEqual(total, 4000)
            for k, orig in zip(kept, excerpts[:n], strict=True):
                self.assertGreaterEqual(k, 0)
                self.assertLessEqual(k, orig)
            if sum(heads) + sum(excerpts) + (count - 1) <= 4000:
                self.assertEqual(kept, excerpts)

    def test_web_search_fitting_title_cap_and_open_page_log_keys(self) -> None:
        # T8: 5 hits, excerpts of 1020, each head exactly 180 chars, budget 4000
        hits_t8 = []
        for idx in range(1, 6):
            url = f"https://example.org/p{idx}"
            pub = "2026-12-25"
            title = "T" * 134
            head = f"{idx}. {title} ({pub})\n   {url}\n   "
            self.assertEqual(len(head), 180)
            hits_t8.append(SearchHit(title=title, url=url, published=pub, snippet="x" * 1020))

        tb_t8 = build_toolbox(
            ("web_search",),
            self._limits(max_result_chars=4000),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: hits_t8,
            fred=None,
        )
        r_t8 = asyncio.run(tb_t8.call("web_search", {"query": "test"}, timeout_s=5.0))
        self.assertEqual(r_t8.status, "ok")
        self.assertLessEqual(len(r_t8.text), 4000)
        self.assertNotIn("[cut:", r_t8.text)
        for hit in hits_t8:
            self.assertIn(hit.url, r_t8.text)
        self.assertEqual(r_t8.log["excerpt_chars"], [1020] * 5)
        self.assertEqual(r_t8.log["kept_chars"], [1020, 1020, 456, 300, 300])
        self.assertEqual(r_t8.log["hits_dropped"], 0)

        # T9: one hit with a title of 600 chars -> 200-char title ending in ellipsis, address whole
        long_url = "https://example.org/articles/very-specific-slug-2026"
        tb_t9 = build_toolbox(
            ("web_search",),
            self._limits(max_result_chars=4000),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [
                SearchHit(title="A" * 600, url=long_url, published=None, snippet="Short excerpt.")
            ],
            fred=None,
        )
        r_t9 = asyncio.run(tb_t9.call("web_search", {"query": "long"}, timeout_s=5.0))
        first_line = r_t9.text.splitlines()[0]
        self.assertTrue(first_line.startswith("1. "))
        rendered_title = first_line[len("1. ") :]
        self.assertEqual(len(rendered_title), 200)
        self.assertTrue(rendered_title.endswith("…"))
        self.assertIn(long_url, r_t9.text)

        # T20: open_page with find (no match; two matches) and without find
        page_text = "alpha needle beta middle needle omega"
        tb_t20 = build_toolbox(
            ("open_page",),
            self._limits(),
            read_page=lambda u: Page(url=u, text=page_text, truncated=False, attempts=1),
            search=None,
            fred=None,
        )
        r_none = asyncio.run(
            tb_t20.call(
                "open_page", {"url": "https://a.example/doc", "find": "missing"}, timeout_s=5.0
            )
        )
        self.assertEqual(r_none.log["find_matches"], 0)
        self.assertEqual(r_none.log["page_chars"], len(page_text))

        r_two = asyncio.run(
            tb_t20.call(
                "open_page", {"url": "https://a.example/doc", "find": "needle"}, timeout_s=5.0
            )
        )
        self.assertEqual(r_two.log["find_matches"], 2)
        self.assertEqual(r_two.log["page_chars"], len(page_text))

        r_plain = asyncio.run(
            tb_t20.call("open_page", {"url": "https://a.example/doc"}, timeout_s=5.0)
        )
        self.assertNotIn("find_matches", r_plain.log)
        self.assertEqual(r_plain.log["page_chars"], len(page_text))

    def test_open_page_hint_conditions_and_refused_page(self) -> None:
        from agent.search import SearchError

        one_hit = [SearchHit(title="T", url="https://e.org/1", published="2026-12-25", snippet="S")]

        # T10: search with a hit, open_page available, three times -> hint in first two, none in third
        tb_t10 = build_toolbox(
            ("web_search", "open_page"),
            self._limits(max_searches=4, max_pages=4),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: one_hit,
            fred=None,
        )
        r1 = asyncio.run(tb_t10.call("web_search", {"query": "q1"}, timeout_s=5.0))
        r2 = asyncio.run(tb_t10.call("web_search", {"query": "q2"}, timeout_s=5.0))
        r3 = asyncio.run(tb_t10.call("web_search", {"query": "q3"}, timeout_s=5.0))
        self.assertIsNotNone(r1.hint)
        self.assertEqual(r1.hint_names, ("open_page",))
        self.assertIn("These are only excerpts.", r1.hint or "")
        self.assertIsNotNone(r2.hint)
        self.assertEqual(r2.hint_names, ("open_page",))
        self.assertIsNone(r3.hint)
        self.assertEqual(r3.hint_names, ())

        # T11a: without open_page
        tb_no_op = build_toolbox(
            ("web_search",),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: one_hit,
            fred=None,
        )
        r_no_op = asyncio.run(tb_no_op.call("web_search", {"query": "q"}, timeout_s=5.0))
        self.assertIsNone(r_no_op.hint)
        self.assertEqual(r_no_op.hint_names, ())

        # T11b: no hits
        tb_empty = build_toolbox(
            ("web_search", "open_page"),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [],
            fred=None,
        )
        r_empty = asyncio.run(tb_empty.call("web_search", {"query": "q"}, timeout_s=5.0))
        self.assertIsNone(r_empty.hint)
        self.assertEqual(r_empty.hint_names, ())

        # T11c: search error
        tb_err = build_toolbox(
            ("web_search", "open_page"),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: (_ for _ in ()).throw(SearchError("down")),
            fred=None,
        )
        r_err = asyncio.run(tb_err.call("web_search", {"query": "q"}, timeout_s=5.0))
        self.assertIsNone(r_err.hint)
        self.assertEqual(r_err.hint_names, ())

        # T11d: after max_pages reached
        tb_max_p = build_toolbox(
            ("web_search", "open_page"),
            self._limits(max_pages=1),
            read_page=lambda u: (_ for _ in ()).throw(PageRefused("nope", reason="robots")),
            search=lambda q, recent_days=None: one_hit,
            fred=None,
        )
        asyncio.run(tb_max_p.call("open_page", {"url": "https://e.org/1"}, timeout_s=5.0))
        r_max_p = asyncio.run(tb_max_p.call("web_search", {"query": "q"}, timeout_s=5.0))
        self.assertIsNone(r_max_p.hint)
        self.assertEqual(r_max_p.hint_names, ())

        # T11e: after a page with status ok
        tb_ok_p = build_toolbox(
            ("web_search", "open_page"),
            self._limits(max_pages=4),
            read_page=lambda u: Page(url=u, text="page body", truncated=False, attempts=1),
            search=lambda q, recent_days=None: one_hit,
            fred=None,
        )
        r_page = asyncio.run(tb_ok_p.call("open_page", {"url": "https://e.org/1"}, timeout_s=5.0))
        self.assertEqual(r_page.status, "ok")
        r_after_ok = asyncio.run(tb_ok_p.call("web_search", {"query": "q"}, timeout_s=5.0))
        self.assertIsNone(r_after_ok.hint)
        self.assertEqual(r_after_ok.hint_names, ())

        # T12: after a page with status refused, pages left -> still gives hint
        tb_ref = build_toolbox(
            ("web_search", "open_page"),
            self._limits(max_pages=2),
            read_page=lambda u: (_ for _ in ()).throw(PageRefused("blocked", reason="robots")),
            search=lambda q, recent_days=None: one_hit,
            fred=None,
        )
        r_ref = asyncio.run(tb_ref.call("open_page", {"url": "https://e.org/1"}, timeout_s=5.0))
        self.assertEqual(r_ref.status, "refused")
        r_after_ref = asyncio.run(tb_ref.call("web_search", {"query": "q"}, timeout_s=5.0))
        self.assertIsNotNone(r_after_ref.hint)
        self.assertEqual(r_after_ref.hint_names, ("open_page",))

    def test_is_old_value_and_fred_old_value_hint(self) -> None:
        from datetime import timedelta

        # T13
        self.assertTrue(is_old_value(date(2026, 12, 18), date(2026, 12, 25), "Daily"))
        self.assertTrue(is_old_value(date(2026, 12, 22), date(2026, 12, 26), "Daily"))
        self.assertFalse(is_old_value(date(2026, 12, 23), date(2026, 12, 28), "Daily"))
        self.assertFalse(is_old_value(date(2026, 12, 24), date(2026, 12, 28), "Daily"))

        # T14
        self.assertTrue(is_old_value(date(2026, 12, 18), date(2026, 12, 25), "Daily, 7-Day"))
        self.assertFalse(
            is_old_value(date(2026, 11, 25), date(2026, 12, 25), "Weekly, Ending Saturday")
        )
        self.assertFalse(is_old_value(date(2026, 9, 25), date(2026, 12, 25), "Monthly"))
        self.assertFalse(is_old_value(date(2026, 12, 25), date(2026, 12, 20), "Daily"))

        class _DailyFred(FredClient):
            def __init__(self) -> None:
                super().__init__("unused")

            def series(self, series_id: str) -> FredSeries:
                end = date(2026, 12, 18)
                days: list[date] = []
                cur = end
                while len(days) < 100:
                    if cur.weekday() < 5:
                        days.append(cur)
                    cur -= timedelta(days=1)
                days.reverse()
                values = tuple(4.0 + (i % 5) * 0.05 for i in range(len(days)))
                return FredSeries(
                    series_id=series_id,
                    title="10-Year Treasury",
                    units="Percent",
                    frequency="Daily",
                    seasonal_adjustment="NSA",
                    last_updated="2026-12-18",
                    dates=tuple(days),
                    values=values,
                )

        # T15: daily, last 2026-12-18, today 2026-12-25, target_date + threshold; then same call again
        tb_t15 = build_toolbox(
            ("fred", "web_search"),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [],
            fred=_DailyFred(),
            today=date(2026, 12, 25),
        )
        r_first = asyncio.run(
            tb_t15.call(
                "fred_series",
                {"series_id": "DGS10", "target_date": "2026-12-30", "threshold": 4.2},
                timeout_s=5.0,
            )
        )
        self.assertEqual(r_first.hint_names, ("old_value",))
        self.assertIn("2026-12-18", r_first.hint or "")
        self.assertIn("2026-12-25", r_first.hint or "")
        r_second = asyncio.run(
            tb_t15.call(
                "fred_series",
                {"series_id": "DGS10", "target_date": "2026-12-30", "threshold": 4.2},
                timeout_s=5.0,
            )
        )
        self.assertIsNone(r_second.hint)
        self.assertEqual(r_second.hint_names, ())

        # T16a: without threshold -> ("no_threshold", "old_value") on two lines
        tb_16a = build_toolbox(
            ("fred", "web_search"),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [],
            fred=_DailyFred(),
            today=date(2026, 12, 25),
        )
        r_16a = asyncio.run(
            tb_16a.call(
                "fred_series", {"series_id": "DGS10", "target_date": "2026-12-30"}, timeout_s=5.0
            )
        )
        self.assertEqual(r_16a.hint_names, ("no_threshold", "old_value"))
        lines_16a = (r_16a.hint or "").splitlines()
        self.assertEqual(len(lines_16a), 2)
        self.assertIn("threshold was left out", lines_16a[0])
        self.assertIn("2026-12-18", lines_16a[1])

        # T16b: without target_date -> ("no_target_date",)
        tb_16b = build_toolbox(
            ("fred", "web_search"),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [],
            fred=_DailyFred(),
            today=date(2026, 12, 25),
        )
        r_16b = asyncio.run(tb_16b.call("fred_series", {"series_id": "DGS10"}, timeout_s=5.0))
        self.assertEqual(r_16b.hint_names, ("no_target_date",))

        # T16c: today=None -> ()
        tb_16c = build_toolbox(
            ("fred", "web_search"),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [],
            fred=_DailyFred(),
            today=None,
        )
        r_16c = asyncio.run(
            tb_16c.call(
                "fred_series",
                {"series_id": "DGS10", "target_date": "2026-12-30", "threshold": 4.2},
                timeout_s=5.0,
            )
        )
        self.assertIsNone(r_16c.hint)
        self.assertEqual(r_16c.hint_names, ())

        # T16d: without web_search -> ()
        tb_16d = build_toolbox(
            ("fred",),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=None,
            fred=_DailyFred(),
            today=date(2026, 12, 25),
        )
        r_16d = asyncio.run(
            tb_16d.call(
                "fred_series",
                {"series_id": "DGS10", "target_date": "2026-12-30", "threshold": 4.2},
                timeout_s=5.0,
            )
        )
        self.assertIsNone(r_16d.hint)
        self.assertEqual(r_16d.hint_names, ())

        # T16e: no searches left -> ()
        tb_16e = build_toolbox(
            ("fred", "web_search"),
            self._limits(max_searches=1),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [],
            fred=_DailyFred(),
            today=date(2026, 12, 25),
        )
        asyncio.run(tb_16e.call("web_search", {"query": "use up budget"}, timeout_s=5.0))
        r_16e = asyncio.run(
            tb_16e.call(
                "fred_series",
                {"series_id": "DGS10", "target_date": "2026-12-30", "threshold": 4.2},
                timeout_s=5.0,
            )
        )
        self.assertIsNone(r_16e.hint)
        self.assertEqual(r_16e.hint_names, ())

    def test_sources_toml_blocks_forecast_agenticlearning(self) -> None:
        from agent.web import PageReader

        # T24: real agent/sources.toml blocks forecast.agenticlearning.ai
        _, rules = load_texts(Path("agent"), today=date(2026, 12, 27))
        self.assertIn("forecast.agenticlearning.ai", rules.blocked_domains)
        reader = PageReader(rules)
        with self.assertRaises(PageRefused) as ctx:
            reader.read("https://forecast.agenticlearning.ai/metaculus/12345")
        self.assertEqual(ctx.exception.reason, "blocked")

    def test_all_six_calculators_set_calc_through_toolbox_call_and_none_on_error(self) -> None:
        from agent.calc import KINDS

        tb = build_toolbox(
            TOOL_NAMES,
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [],
            fred=_FakeFred(),
            today=date(2027, 1, 11),
        )
        desc = tb.describe()
        self.assertLessEqual(len(desc), 4000)
        self.assertIn("range_from_last", desc)
        self.assertIn("count_from_totals", desc)
        for kind_name, swing in KINDS.items():
            self.assertIn(f"{kind_name} ({swing.note})", desc)

        good_calls: list[tuple[str, dict[str, Any]]] = [
            ("fred_series", {"series_id": "DGS10", "target_date": "2026-12-03"}),
            ("range_from_values", {"values": [100.0 + (i % 5) for i in range(40)], "steps": 2}),
            (
                "range_from_last",
                {
                    "value": 90000,
                    "value_date": "2027-01-11",
                    "target_date": "2027-01-21",
                    "kind": "coin_big",
                    "threshold": 100000,
                },
            ),
            ("summarize_values", {"values": [10, 20, 30, 40, 50]}),
            ("count_range", {"history": [2, 4, 3, 5], "so_far": 10, "remaining_periods": 2}),
            (
                "count_from_totals",
                {
                    "totals": [["2027-01-01", 800], ["2027-01-08", 850]],
                    "target_date": "2027-01-18",
                    "threshold": 950,
                },
            ),
        ]
        for tool_name, good_args in good_calls:
            res = asyncio.run(tb.call(tool_name, good_args, timeout_s=5.0))
            self.assertEqual(res.status, "ok", tool_name)
            self.assertIsNotNone(res.calc, tool_name)
            assert res.calc is not None
            self.assertEqual(res.calc.tool, tool_name)
            self.assertLessEqual(res.calc.p5, res.calc.p10)
            self.assertLessEqual(res.calc.p10, res.calc.p50)
            self.assertLessEqual(res.calc.p50, res.calc.p90)
            self.assertLessEqual(res.calc.p90, res.calc.p95)

        # fred_series without target_date -> status ok, calc None
        no_target = asyncio.run(tb.call("fred_series", {"series_id": "DGS10"}, timeout_s=5.0))
        self.assertEqual(no_target.status, "ok")
        self.assertIsNone(no_target.calc)

        bad_calls: list[tuple[str, dict[str, Any]]] = [
            ("fred_series", {"series_id": ""}),
            ("range_from_values", {"values": [1.0, 2.0], "steps": 1}),
            (
                "range_from_last",
                {
                    "value": 0,
                    "value_date": "2027-01-11",
                    "target_date": "2027-01-21",
                    "kind": "oil",
                },
            ),
            ("summarize_values", {"values": [10, 20]}),
            ("count_range", {"history": [1, 2], "so_far": 0, "remaining_periods": 1}),
            (
                "count_from_totals",
                {"totals": [["2027-01-01", 800]], "target_date": "2027-01-18"},
            ),
        ]
        for tool_name, bad_args in bad_calls:
            err_res = asyncio.run(tb.call(tool_name, bad_args, timeout_s=5.0))
            self.assertEqual(err_res.status, "error", tool_name)
            self.assertIsNone(err_res.calc, tool_name)

    def test_past_trend_is_kept_only_for_slow_values(self) -> None:
        """Values that drift up with small falls in between: only slow ones keep the trend."""
        tb = build_toolbox(
            ("calc",),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=None,
            fred=None,
        )
        no_reason = "Do not move the centre because of it"
        values = [100.0]
        for i in range(59):
            values.append(values[-1] * (0.99 if i % 2 else 1.03))
        last = values[-1]
        # Up 3% and down 1% in turn. 60 values, 2 steps: 58 windows, 29 independent. Every past
        # 2-step change is 1.03 * 0.99 = 1.0197, so with the trend all results are above the
        # threshold, and without it none is: (29 + 0.5) / 30 = 0.9833 and (0 + 0.5) / 30 = 0.0167.
        args = {"values": values, "steps": 2, "threshold": last * 1.01}

        for extra in (
            {},
            {"keep_trend": True},
            {"frequency": "daily", "keep_trend": True},
            {"frequency": "Weekly"},
            {"frequency": "monthly closes sampled daily"},
            {"frequency": "every now and then"},
            {"frequency": 7},
            {"frequency": "monthly", "keep_trend": False},
        ):
            res = asyncio.run(tb.call("range_from_values", {**args, **extra}, timeout_s=5.0))
            self.assertEqual(res.status, "ok")
            assert res.calc is not None
            self.assertAlmostEqual(res.calc.p50, last, places=6)
            self.assertIn("trend=removed", res.text)
            self.assertIn("prob_above=0.0167", res.text)
            self.assertIn(no_reason, res.text)
            # Only a list of unknown frequency is told how to get the other calculation.
            unknown = extra.get("frequency") in (None, 7, "every now and then")
            self.assertEqual("You did not say how often" in res.text, unknown, extra)

        for frequency in ("monthly", " Quarterly ", "yearly", "semiannual", "per month"):
            kept = asyncio.run(
                tb.call("range_from_values", {**args, "frequency": frequency}, timeout_s=5.0)
            )
            assert kept.calc is not None
            self.assertAlmostEqual(kept.calc.p50, last * 1.0197, places=6)
            self.assertIn("trend=kept", kept.text)
            self.assertIn("prob_above=0.9833", kept.text)
            self.assertIn("because you said the values are monthly or slower", kept.text)
            self.assertNotIn(no_reason, kept.text)

        # A running total of 10 more each week: after 5 weeks 590 + 50 = 640, with a level scale.
        total = {
            "values": [200.0 + 10.0 * i for i in range(40)],
            "steps": 5,
            "scale": "level",
            "frequency": "weekly",
        }
        grown = asyncio.run(tb.call("range_from_values", total, timeout_s=5.0))
        assert grown.calc is not None
        self.assertAlmostEqual(grown.calc.p50, 640.0, places=6)
        self.assertIn("read as a running total", grown.text)
        self.assertNotIn(no_reason, grown.text)
        # One fall, or values that never move, are not a running total.
        for other in ([*total["values"][:-1], 570.0], [5.0] * 40):
            res = asyncio.run(
                tb.call("range_from_values", {**total, "values": other}, timeout_s=5.0)
            )
            self.assertIn("trend=removed", res.text)
        for bad in ([], ["1"] * 40, [True] * 40):
            res = asyncio.run(tb.call("range_from_values", {**total, "values": bad}, timeout_s=5.0))
            self.assertEqual(res.status, "error")
            self.assertNotIn("tool failed", res.text)

        one = {
            "value": 1.16,
            "value_date": "2027-01-08",
            "target_date": "2027-01-22",
            "kind": "currency",
        }
        self.assertIn(no_reason, asyncio.run(tb.call("range_from_last", one, timeout_s=5.0)).text)
        # The example in the description is what models copy.
        self.assertIn('"frequency": "daily"', tb.describe())
        self.assertNotIn("keep_trend", tb.describe())

    def test_range_from_last_old_value_hint_and_once_per_run(self) -> None:
        # Friday 2027-01-08, today Monday 2027-01-11 -> no whole weekday in between -> no hint
        tb_mon = build_toolbox(
            ("web_search", "calc"),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [],
            fred=None,
            today=date(2027, 1, 11),
        )
        res_mon = asyncio.run(
            tb_mon.call(
                "range_from_last",
                {
                    "value": 150,
                    "value_date": "2027-01-08",
                    "target_date": "2027-01-21",
                    "kind": "share",
                },
                timeout_s=5.0,
            )
        )
        self.assertEqual(res_mon.status, "ok")
        self.assertIsNone(res_mon.hint)
        self.assertEqual(res_mon.hint_names, ())

        # Friday 2027-01-08, today Tuesday 2027-01-12 -> Monday lies between -> hint once only
        tb_tue = build_toolbox(
            ("web_search", "calc"),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [],
            fred=None,
            today=date(2027, 1, 12),
        )
        res_tue_first = asyncio.run(
            tb_tue.call(
                "range_from_last",
                {
                    "value": 150,
                    "value_date": "2027-01-08",
                    "target_date": "2027-01-21",
                    "kind": "share",
                },
                timeout_s=5.0,
            )
        )
        self.assertEqual(res_tue_first.hint_names, ("old_value",))
        self.assertIn(
            "This value is from 2027-01-08, and today is 2027-01-12.", res_tue_first.hint or ""
        )
        res_tue_second = asyncio.run(
            tb_tue.call(
                "range_from_last",
                {
                    "value": 151,
                    "value_date": "2027-01-07",
                    "target_date": "2027-01-21",
                    "kind": "share",
                },
                timeout_s=5.0,
            )
        )
        self.assertIsNone(res_tue_second.hint)
        self.assertEqual(res_tue_second.hint_names, ())

        # Coin two days old -> hint
        tb_coin = build_toolbox(
            ("open_page", "calc"),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=None,
            fred=None,
            today=date(2027, 1, 11),
        )
        res_coin = asyncio.run(
            tb_coin.call(
                "range_from_last",
                {
                    "value": 90000,
                    "value_date": "2027-01-09",
                    "target_date": "2027-01-21",
                    "kind": "coin_big",
                },
                timeout_s=5.0,
            )
        )
        self.assertEqual(res_coin.hint_names, ("old_value",))

        # Nothing left to search or open -> no hint
        tb_exhausted = build_toolbox(
            ("web_search", "calc"),
            self._limits(max_searches=1),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=lambda q, recent_days=None: [],
            fred=None,
            today=date(2027, 1, 12),
        )
        asyncio.run(tb_exhausted.call("web_search", {"query": "spend"}, timeout_s=5.0))
        res_exhausted = asyncio.run(
            tb_exhausted.call(
                "range_from_last",
                {
                    "value": 150,
                    "value_date": "2027-01-08",
                    "target_date": "2027-01-21",
                    "kind": "share",
                },
                timeout_s=5.0,
            )
        )
        self.assertIsNone(res_exhausted.hint)
        self.assertEqual(res_exhausted.hint_names, ())

    def test_new_calc_tools_bad_types_and_future_date_margin(self) -> None:
        tb = build_toolbox(
            ("calc",),
            self._limits(),
            read_page=lambda u: Page(url=u, text="ok", truncated=False, attempts=1),
            search=None,
            fred=None,
            today=date(2027, 1, 11),
        )
        bad_last_cases: list[dict[str, Any]] = [
            {"value": 100, "value_date": "2027-01-10", "target_date": "2027-01-20", "kind": 123},
            {
                "value": 100,
                "value_date": "2027-01-10",
                "target_date": "2027-01-20",
                "kind": "made_up_kind_" * 50,
            },
            {"value": 100, "value_date": 20270110, "target_date": "2027-01-20", "kind": "oil"},
            {
                "value": "100",
                "value_date": "2027-01-10",
                "target_date": "2027-01-20",
                "kind": "oil",
            },
            {
                "value": 100,
                "value_date": "2027-01-13",
                "target_date": "2027-01-20",
                "kind": "coin_big",
            },
        ]
        for case in bad_last_cases:
            res = asyncio.run(tb.call("range_from_last", case, timeout_s=5.0))
            self.assertEqual(res.status, "error")
            self.assertTrue(res.text)
            if not isinstance(case["kind"], str) or "made_up_kind_" in case["kind"]:
                self.assertIsNone(res.log.get("kind"))
                self.assertNotIn("made_up_kind_", res.log.get("error", ""))

        # One day after today (Asia tomorrow) is accepted
        asia_last = asyncio.run(
            tb.call(
                "range_from_last",
                {
                    "value": 90000,
                    "value_date": "2027-01-12",
                    "target_date": "2027-01-22",
                    "kind": "coin_big",
                },
                timeout_s=5.0,
            )
        )
        self.assertEqual(asia_last.status, "ok")
        self.assertTrue(asia_last.keep_text)

        bad_totals_cases: list[dict[str, Any]] = [
            {"totals": "not-a-list", "target_date": "2027-01-25"},
            {"totals": [123, 456], "target_date": "2027-01-25"},
            {"totals": [[20270101, 100], ["2027-01-10", 120]], "target_date": "2027-01-25"},
            {"totals": [["2027-01-01", "100"], ["2027-01-10", 120]], "target_date": "2027-01-25"},
            {"totals": [["2027-01-01", 100], ["2027-01-13", 120]], "target_date": "2027-01-25"},
        ]
        for case in bad_totals_cases:
            res = asyncio.run(tb.call("count_from_totals", case, timeout_s=5.0))
            self.assertEqual(res.status, "error")
            self.assertTrue(res.text)

        asia_totals = asyncio.run(
            tb.call(
                "count_from_totals",
                {
                    "totals": [["2027-01-01", 100], ["2027-01-12", 120]],
                    "target_date": "2027-01-25",
                },
                timeout_s=5.0,
            )
        )
        self.assertEqual(asia_totals.status, "ok")
        self.assertTrue(asia_totals.keep_text)
        self.assertEqual(asia_totals.log["start"], {"date": "2027-01-01", "total": 100})
        self.assertEqual(asia_totals.log["end"], {"date": "2027-01-12", "total": 120})


if __name__ == "__main__":
    unittest.main()
