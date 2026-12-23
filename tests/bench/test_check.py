from __future__ import annotations

import socket
import unittest
from typing import Any
from unittest.mock import patch

from agent.search import SearchHit
from agent.web import Page
from bench.check import run_check
from bench.localweb import LocalWeb


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


class _EmptyReadWeb(LocalWeb):
    def read(self, url: str) -> Page:
        return Page(url=url, text="", truncated=False, attempts=1)


class _EmptySearchWeb(LocalWeb):
    def search(self, query: str, *, recent_days: int | None = None) -> list[SearchHit]:
        return []


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self._c1 = patch.object(socket.socket, "connect", _block_network)
        self._c2 = patch.object(socket.socket, "connect_ex", _block_network)
        self._c3 = patch.object(socket, "getaddrinfo", _block_network)
        self._c1.start()
        self._c2.start()
        self._c3.start()

    def tearDown(self) -> None:
        self._c3.stop()
        self._c2.stop()
        self._c1.stop()

    def test_check_passes_with_real_localweb(self) -> None:
        lines: list[str] = []
        ok = run_check(lines.append)
        self.assertTrue(ok, "\n".join(lines))
        self.assertEqual(len(lines), 4)
        for idx, line in enumerate(lines, start=1):
            self.assertTrue(line.startswith(f"{idx}. "))
            self.assertIn("OK", line)

    def test_broken_page_tool_and_broken_search_fail_check(self) -> None:
        for web_cls in (_EmptyReadWeb, _EmptySearchWeb):
            with self.subTest(web=web_cls.__name__):
                lines: list[str] = []
                ok = run_check(lines.append, make_web=web_cls)
                self.assertFalse(ok)
                self.assertTrue(any("FAIL" in ln for ln in lines))


if __name__ == "__main__":
    unittest.main()
