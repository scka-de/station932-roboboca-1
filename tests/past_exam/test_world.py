from __future__ import annotations

import json
import re
import tempfile
import unittest
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from agent.fred import FredError
from agent.web import PageError
from past_exam.data import DATES, PublicData
from past_exam.pool import ECB_PAGE, KEV_FILE, TREASURY_PAGE
from past_exam.world import (
    _KEV_PAGE,
    ARCHIVE_SITE,
    DAILY_SITE,
    QUAKE_SITE,
    FrozenFred,
    FrozenWorld,
)
from tests.past_exam.sample import make_exam, moment

DAY = DATES[0]
SERIES = ("DGS3MO", "DGS2", "DGS10", "DGS30")
QUERIES = (
    "euro dollar exchange rate",
    "EUR USD",
    "Japanese yen per euro today",
    "pound sterling reference rate",
    "Brazilian real euro",
    "Turkish lira",
    "Korean won exchange rate",
    "Polish zloty",
    "Swiss franc ECB",
    "Indian rupee forex",
    "10-year treasury yield",
    "US Treasury 3-month par yield",
    "30 year bond yield",
    "earthquakes magnitude 6 worldwide",
    "USGS earthquake count",
    "M5 earthquakes this month",
    "CISA KEV catalog",
    "Known Exploited Vulnerabilities Microsoft",
    "new CVE entries",
    "exchange rates September 2026",
)
CATALOG = Path(__file__).resolve().parents[2] / "agent" / "sources.toml"


def addresses(day: date) -> list[str]:
    """Return addresses of every kind, also for days that are not known yet."""
    later = day + timedelta(days=20)
    rates = "https://api.frankfurter.dev/v1"
    quakes = "https://earthquake.usgs.gov/fdsnws/event/1"
    return [
        f"{rates}/latest",
        f"{rates}/latest?base=USD&symbols=EUR,GBP",
        f"{rates}/{day}",
        f"{rates}/{later}",
        f"{rates}/2026-08-01..?symbols=USD",
        f"{rates}/2026-08-01..{later}?symbols=USD,JPY",
        TREASURY_PAGE.format(year=day.year),
        f"{quakes}/count?starttime=2026-08-20&minmagnitude=5",
        f"{quakes}/count?starttime=2026-08-20&endtime={later}&minmagnitude=6&format=geojson",
        f"{quakes}/query?starttime=2026-08-20&endtime={later}&minmagnitude=5&format=csv",
        KEV_FILE,
        _KEV_PAGE,
        ECB_PAGE.format(code="usd"),
        ECB_PAGE.format(code="jpy"),
        ECB_PAGE.replace("eurofxref-graph-{code}", "index"),
        f"{QUAKE_SITE}/",
        f"{DAILY_SITE}/{day - timedelta(days=1)}",
        f"{DAILY_SITE}/{day}",
        f"{ARCHIVE_SITE}/{day - timedelta(days=22)}",
    ]


def spoiled(data: PublicData, day: date) -> PublicData:
    """Return the data with nonsense in place of everything from `day` on."""

    def cut(table: dict[str, dict[date, float]]) -> dict[str, dict[date, float]]:
        return {n: {d: v if d < day else 777.0 for d, v in s.items()} for n, s in table.items()}

    noise = [(moment(day + timedelta(days=n), 3), 9.9) for n in range(40)]
    return replace(
        data,
        ecb=cut(data.ecb),
        treasury=cut(data.treasury),
        quakes=tuple([(t, m) for t, m in data.quakes if t < moment(day)] + noise),
        kev=tuple([r for r in data.kev if r[0] < day] + [(day, "CVE-X", "Microsoft", "X")] * 9),
    )


class WorldTests(unittest.TestCase):
    """What the frozen world answers, refuses and hides."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.data, _ = make_exam(Path(cls._tmp.name))
        cls.newest = max(d for d in cls.data.ecb["USD"] if d < DAY)

    def setUp(self) -> None:
        self.world = FrozenWorld(self.data, DAY, hard=False)

    def rates(self, path: str) -> dict:
        return json.loads(self.world.read(f"https://api.frankfurter.dev/v1/{path}").text)

    @staticmethod
    def everything(data: PublicData, day: date, hard: bool) -> list[str]:
        """Return every reply of one world as text."""
        world, fred, out = FrozenWorld(data, day, hard=hard), FrozenFred(data, day), []
        for url in addresses(day):
            try:
                out.append(f"{url}\n{world.read(url)}")
            except PageError as exc:
                out.append(f"{url}\n{exc}")
        for query in QUERIES:
            out.append(f"{query}\n{world.search(query)}\n{world.search(query, recent_days=30)}")
            out.append(str(fred.search(query)))
        out += [str(fred.series(series_id)) for series_id in SERIES]
        return [*out, str(world.missed), str(world.broken)]

    def test_nothing_from_the_day_on_can_be_seen(self) -> None:
        for day, hard in ((DATES[0], False), (DATES[2], True), (DATES[7], False)):
            true = self.everything(self.data, day, hard)
            self.assertEqual(true, self.everything(spoiled(self.data, day), day, hard))
            self.assertEqual(true[-1], "[]")
            self.assertGreater(sum("2026-" in text for text in true), 20)

    def test_rates_service(self) -> None:
        usd, gbp = self.data.ecb["USD"], self.data.ecb["GBP"]
        found = self.rates("2026-08-03..2026-08-07?symbols=USD")
        self.assertEqual(list(found["rates"]), [f"2026-08-0{n}" for n in range(3, 8)])
        self.assertEqual(found["rates"]["2026-08-05"], {"USD": usd[date(2026, 8, 5)]})
        self.assertEqual(self.rates("2026-08-03..")["end_date"], self.newest.isoformat())
        weekend = self.rates("2026-08-09?symbols=USD")
        self.assertEqual(weekend["date"], "2026-08-07")
        latest = self.rates("latest?base=USD&symbols=EUR,GBP")
        self.assertEqual(latest["date"], self.newest.isoformat())
        self.assertAlmostEqual(latest["rates"]["EUR"], 1 / usd[self.newest], delta=1e-4)
        ratio = gbp[self.newest] / usd[self.newest]
        self.assertAlmostEqual(latest["rates"]["GBP"], ratio, delta=1e-4 * ratio)
        self.assertIn("calculated", latest["note"])
        with self.assertRaisesRegex(PageError, "page not found"):
            self.rates("latest?symbols=XXX")
        odd = self.world.read("https://api.frankfurter.dev/v1/latest?amount=5").text
        self.assertIn("does not support amount", odd)

    def test_earthquake_service(self) -> None:
        last = date(2026, 8, 20)
        quakes = ((moment(last, 0) - timedelta(seconds=1), 6.5), (moment(last, 0), 6.5))
        world = FrozenWorld(replace(self.data, quakes=quakes), DAY, hard=False)
        base = "https://earthquake.usgs.gov/fdsnws/event/1/count?starttime=2026-08-01"
        self.assertEqual(world.read(f"{base}&endtime={last}&minmagnitude=6").text, "1")
        self.assertEqual(
            world.read(f"{base}&minmagnitude=6").text,
            "2 (counted until 2026-08-31 23:59:59 UTC, the newest data in this copy)",
        )
        self.assertIn(
            "does not support maxmagnitude",
            world.read(f"{base}&minmagnitude=5&maxmagnitude=6").text,
        )
        for small in ("", "&minmagnitude=4.5"):
            self.assertIn("magnitude 5.0 and above only", world.read(base + small).text)
        rows = self.world.read(
            "https://earthquake.usgs.gov/fdsnws/event/1/query?starttime=2026-01-01&minmagnitude=5"
        ).text.splitlines()
        self.assertIn("counted until", rows[0])
        self.assertIn("newest 300 of", rows[1])
        self.assertEqual(len(rows), 303)

    def test_days_before_the_data_are_refused_and_never_counted_as_zero(self) -> None:
        for url in (
            "https://earthquake.usgs.gov/fdsnws/event/1/count?starttime=2024-11-11&minmagnitude=5",
            "https://api.frankfurter.dev/v1/2024-12-31?symbols=USD",
            "https://api.frankfurter.dev/v1/2024-06-01..?symbols=USD",
            TREASURY_PAGE.format(year=2024),
        ):
            self.assertIn("from 2025-01-01 on only", self.world.read(url).text)

    def test_a_time_without_data_is_never_counted_as_zero(self) -> None:
        base = "https://earthquake.usgs.gov/fdsnws/event/1/count?minmagnitude=5"
        cases = [
            ("&starttime=2026-09-02&endtime=2026-09-12", "No data yet"),
            ("&starttime=2026-09-01&endtime=2026-09-12&format=geojson", "No data yet"),
            ("&starttime=2026-08-20&endtime=2026-09-12", "counted until 2026-08-31 23:59:59"),
            ("&starttime=2026-08-20&format=geojson", "counted until 2026-08-31 23:59:59"),
        ]
        for query, words in cases:
            with self.subTest(query):
                self.assertIn(words, self.world.read(base + query).text)
        self.assertRegex(
            self.world.read(f"{base}&starttime=2026-08-20&endtime=2026-09-01").text, r"^\d+$"
        )
        listed = base.replace("count?", "query?")
        rows = self.world.read(f"{listed}&starttime=2026-08-20&endtime=2026-09-12").text
        self.assertTrue(rows.startswith("# counted until 2026-08-31"))
        self.assertIn("No data yet", self.world.read(f"{listed}&starttime=2026-09-02").text)

    def test_what_would_change_the_real_reply_is_not_ignored(self) -> None:
        quakes = "https://earthquake.usgs.gov/fdsnws/event/1/"
        for url in (
            f"{quakes}query?starttime=2026-08-01&minmagnitude=5&format=geojson",
            f"{quakes}count?starttime=2026-08-01&minmagnitude=5&format=xml",
            f"{KEV_FILE}?vendor=Microsoft",
            TREASURY_PAGE.format(year=2026).replace("daily_treasury_yield_curve", "other"),
            TREASURY_PAGE.format(year=2026) + "&limit=5",
        ):
            with self.subTest(url):
                self.assertIn("does not support", self.world.read(url).text)
        for size in ("NaN", "inf", "big"):
            with self.assertRaisesRegex(PageError, "bad request"):
                self.world.read(f"{quakes}count?starttime=2026-08-01&minmagnitude={size}")
        catalog = self.world.read(KEV_FILE).text
        self.assertNotIn("dateReleased", catalog)
        self.assertIn("newestDateAdded", catalog)

    def test_every_other_address_is_refused_and_noted(self) -> None:
        others = [
            "https://fred.stlouisfed.org/series/DGS10",
            "https://www.metaculus.com/questions/1/",
            "http://api.frankfurter.dev/v1/latest",
            "https://api.frankfurter.dev.example/v1/latest",
            f"{DAILY_SITE}/{DAY}",
        ]
        for url in others:
            with self.assertRaisesRegex(PageError, "page not found"):
                self.world.read(url)
        self.assertEqual(self.world.missed, others)
        self.assertEqual(self.world.broken, [])

    def test_our_own_errors_are_noted(self) -> None:
        with (
            patch.object(FrozenWorld, "_kev_json", side_effect=KeyError("x")),
            self.assertRaises(KeyError),
        ):
            self.world.read(KEV_FILE)
        self.assertEqual(self.world.broken, [f"KeyError: {KEV_FILE}"])

    def test_fred_is_one_weekday_behind(self) -> None:
        fred = FrozenFred(self.data, DAY)
        days = sorted(d for d in self.data.treasury["10 Yr"] if d < DAY)
        found = fred.series("dgs10")
        self.assertEqual(found.dates[-1], days[-2])
        self.assertEqual(found.last_updated, days[-2].isoformat())
        self.assertEqual(found.values[-1], self.data.treasury["10 Yr"][days[-2]])
        self.assertEqual([s["id"] for s in fred.search("DGS10")], ["DGS10"])
        with self.assertRaisesRegex(FredError, "not found"):
            fred.series("UNRATE")
        with self.assertRaises(ValueError):
            fred.search(" ")

    def test_a_hard_day_leads_only_through_the_search(self) -> None:
        page = ECB_PAGE.format(code="usd")
        urls = [hit.url for hit in self.world.search(QUERIES[0])]
        self.assertIn(page, urls)
        hard = FrozenWorld(self.data, DAY, hard=True)
        for url in (page, "https://api.frankfurter.dev/v1/latest"):
            with self.assertRaisesRegex(PageError, "connection failed"):
                hard.read(url)
        self.assertEqual(hard.missed, [])
        for name in ("dollar", "BRL", "KRW"):
            hits = {
                hit.url.rsplit("/", 1)[0]: hit for hit in hard.search(f"euro {name} exchange rate")
            }
            self.assertIn(DAILY_SITE, hits)
            self.assertIn(ARCHIVE_SITE, hits)
            self.assertFalse(any("ecb.europa" in url for url in hits))
            code = "USD" if name == "dollar" else name
            self.assertIn(f"{code} {self.data.ecb[code][self.newest]}", hits[DAILY_SITE].snippet)

    def test_the_old_copy_shows_its_day_and_true_values(self) -> None:
        old = max(d for d in self.data.ecb["USD"] if d < DAY - timedelta(days=21))
        text = self.world.read(f"{ARCHIVE_SITE}/{old}").text
        self.assertIn(f"1 euro {old}: USD {self.data.ecb['USD'][old]} ", text)
        self.assertIn(f"(USD): {self.data.ecb['USD'][old]} per euro", text)

    def test_addresses_of_the_bots_catalog_are_answered(self) -> None:
        text = CATALOG.read_text(encoding="utf-8")
        fills = {
            "{today}": "2026-09-01",
            "{month_ago}": "2026-08-02",
            "{week_ago}": "2026-08-25",
            "{year_ago}": "2025-09-01",
            "{year}": "2026",
        }
        hosts = ("frankfurter.dev", "home.treasury.gov", "earthquake.usgs.gov", "www.cisa.gov")
        found = [u for u in re.findall(r'^url = "(.+)"', text, re.M) if any(h in u for h in hosts)]
        self.assertGreaterEqual(len(found), 4)
        for url in found:
            for name, value in fills.items():
                url = url.replace(name, value)
            self.assertNotIn("{", url)
            self.assertNotIn("does not support", self.world.read(url).text)


if __name__ == "__main__":
    unittest.main()
