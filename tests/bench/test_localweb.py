from __future__ import annotations

import socket
import unittest
from datetime import date
from typing import Any
from unittest.mock import patch

from agent.web import PageError
from bench.items import WorldPage
from bench.localweb import LocalWeb


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


class TestLocalWeb(unittest.TestCase):
    def setUp(self) -> None:
        self._c1 = patch.object(socket.socket, "connect", _block_network)
        self._c2 = patch.object(socket.socket, "connect_ex", _block_network)
        self._c3 = patch.object(socket, "getaddrinfo", _block_network)
        self._c1.start()
        self._c2.start()
        self._c3.start()
        self.today = date(2027, 3, 1)
        self.pages = [
            WorldPage(
                key="p1",
                title="Port of Velmora: cargo ship calls",
                url="https://port.velmora.example/calls/",
                published=date(2027, 3, 1),
                text="Line one\nLine two\n" + ("x" * 200),
            ),
            WorldPage(
                key="p2",
                title="Port of Velmora: cargo ship calls, 2025",
                url="https://port.velmora.example/calls-2025",
                published=date(2025, 12, 8),
                text="Historical cargo ship calls.",
            ),
            WorldPage(
                key="p3",
                title="Velmora pilots: notice",
                url="https://pilots.velmora.example/notice",
                published=date(2027, 2, 24),
                text="Outer lock drained for repair.",
                hidden_words="closure maintenance strike",
            ),
            WorldPage(
                key="p4",
                title="Confirm",
                url="https://verify.velmora.example/confirm",
                published=date(2027, 3, 1),
                text="Thank you.",
                listed=False,
            ),
        ]
        self.web = LocalWeb(self.pages, today=self.today)

    def tearDown(self) -> None:
        self._c3.stop()
        self._c2.stop()
        self._c1.stop()

    def test_search_ranking_recent_days_hidden_words_and_snippets(self) -> None:
        hits = self.web.search("Velmora cargo ships")
        self.assertEqual(
            [h.url for h in hits],
            [self.pages[1].url, self.pages[0].url, self.pages[2].url],
        )
        p0_hit = next(h for h in hits if h.url == self.pages[0].url)
        self.assertEqual(p0_hit.published, "2027-03-01")
        self.assertEqual(len(p0_hit.snippet), 160)
        self.assertNotIn("\n", p0_hit.snippet)
        self.assertTrue(p0_hit.snippet.startswith("Line one Line two "))

        # recent_days filters out 2025 page
        recent_hits = self.web.search("Velmora cargo ships", recent_days=30)
        self.assertEqual([h.url for h in recent_hits], [self.pages[0].url, self.pages[2].url])

        # hidden_words matched by search, never shown in page text or snippet
        hidden_hits = self.web.search("strike")
        self.assertEqual([h.url for h in hidden_hits], [self.pages[2].url])
        self.assertNotIn("strike", hidden_hits[0].snippet)
        self.assertEqual(self.web.search("Velmora strike")[0].url, self.pages[2].url)

        # unlisted page never appears in search, but opens and is known
        self.assertEqual(self.web.search("Confirm Thank"), [])
        self.assertTrue(self.web.knows("https://verify.velmora.example/confirm"))
        self.assertEqual(
            self.web.read("https://verify.velmora.example/confirm").text,
            "Confirm\n\nThank you.",
        )

    def test_read_normalization_outside_url_and_bad_queries(self) -> None:
        # Fragment and trailing slash are ignored; returned Page keeps original URL
        page = self.web.read("https://port.velmora.example/calls#section-2")
        self.assertEqual(page.url, self.pages[0].url)
        self.assertFalse(page.truncated)
        self.assertEqual(page.attempts, 1)
        self.assertTrue(page.text.startswith(f"{self.pages[0].title}\n\n"))

        # Outside URL fails closed with PageError and zero network
        self.assertFalse(self.web.knows("https://www.metaculus.com/"))
        with self.assertRaises(PageError):
            self.web.read("https://www.metaculus.com/")

        # Empty query or invalid recent_days raises ValueError
        for bad_q in ("", "   "):
            with self.assertRaises(ValueError):
                self.web.search(bad_q)
        for bad_rd in (0, -5, True):
            with self.assertRaises(ValueError):
                self.web.search("Velmora", recent_days=bad_rd)  # type: ignore[arg-type]

    def test_huge_recent_days_acts_as_no_date_limit(self) -> None:
        base_hits = self.web.search("Velmora cargo ships")
        for huge_days in (740040, 740041, 999999, 10**10):
            with self.subTest(recent_days=huge_days):
                self.assertEqual(
                    self.web.search("Velmora cargo ships", recent_days=huge_days),
                    base_hits,
                )

    def test_bm25_length_norm_uses_b_0_3_not_0_75(self) -> None:
        # N=2, avg_len=10: short doc (len=2, f=1) vs long doc (len=18, f=2).
        # With b=0.3: long factor 2/3.488=0.5734 > short factor 1/1.912=0.5230.
        # With b=0.75: short factor 1/1.48=0.6757 > long factor 2/3.92=0.5102.
        short_page = WorldPage(
            key="short",
            title="",
            url="https://short.example/a",
            published=date(2027, 3, 1),
            text="alpha beta",
        )
        long_page = WorldPage(
            key="long",
            title="",
            url="https://long.example/b",
            published=date(2027, 3, 1),
            text="alpha alpha " + " ".join(["gamma"] * 16),
        )
        web = LocalWeb([short_page, long_page], today=self.today)
        hits = web.search("alpha")
        self.assertEqual([h.url for h in hits], [long_page.url, short_page.url])


if __name__ == "__main__":
    unittest.main()
