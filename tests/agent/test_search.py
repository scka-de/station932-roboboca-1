from __future__ import annotations

import json
import socket
import unittest
from datetime import date
from typing import Any
from unittest.mock import patch

import requests

from agent.search import SearchError, TavilySearch


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


def _json_resp(status: int, payload: Any) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status
    resp._content = json.dumps(payload).encode("utf-8")
    resp.encoding = "utf-8"
    return resp


class TestSearch(unittest.TestCase):
    def setUp(self) -> None:
        self._p1 = patch.object(socket.socket, "connect", _block_network)
        self._p2 = patch.object(socket.socket, "connect_ex", _block_network)
        self._p3 = patch.object(socket, "getaddrinfo", _block_network)
        self._p1.start()
        self._p2.start()
        self._p3.start()

    def tearDown(self) -> None:
        self._p3.stop()
        self._p2.stop()
        self._p1.stop()

    def test_search_sends_params_and_filters_blocked_hits(self) -> None:
        seen: dict[str, Any] = {}

        def fake_post(url: str, **kwargs: Any) -> requests.Response:
            seen["url"] = url
            seen["headers"] = kwargs.get("headers")
            seen["json"] = kwargs.get("json")
            seen["timeout"] = kwargs.get("timeout")
            return _json_resp(
                200,
                {
                    "results": [
                        {
                            "title": "Blocked",
                            "url": "https://www.metaculus.com/questions/1/",
                            "content": "skip me",
                        },
                        {
                            "title": "Good",
                            "url": "https://example.org/news",
                            "published_date": "2027-01-04",
                            "content": "relevant fact",
                        },
                    ]
                },
            )

        client = TavilySearch(
            "secret-tavily-key",
            exclude_domains=("metaculus.com",),
            http_post=fake_post,
            today=lambda: date(2027, 1, 10),
        )
        hits = client.search("oil price " + "x" * 500, recent_days=7)
        self.assertEqual(seen["url"], "https://api.tavily.com/search")
        self.assertEqual(seen["headers"]["Authorization"], "Bearer secret-tavily-key")
        self.assertEqual(len(seen["json"]["query"]), 400)
        self.assertEqual(seen["json"]["start_date"], "2027-01-03")
        self.assertEqual(seen["json"]["exclude_domains"], ["metaculus.com"])
        self.assertEqual(seen["timeout"], 20.0)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].title, "Good")
        self.assertEqual(hits[0].published, "2027-01-04")

    def test_search_error_mapping_hides_key(self) -> None:
        for status, expected in (
            (401, "search key refused"),
            (429, "search is busy"),
            (432, "monthly search quota used"),
            (433, "monthly search quota used"),
            (500, "HTTP 500"),
        ):
            client = TavilySearch(
                "tvly-secret-99999",
                exclude_domains=(),
                http_post=lambda u, _s=status, **kw: _json_resp(_s, {}),
            )
            with self.subTest(status=status), self.assertRaises(SearchError) as ctx:
                client.search("test")
            self.assertIn(expected, str(ctx.exception))
            self.assertNotIn("tvly-secret-99999", str(ctx.exception))

        def conn_err(url: str, **kwargs: Any) -> requests.Response:
            raise requests.ConnectionError("failed with Bearer tvly-secret-99999")

        client_err = TavilySearch("tvly-secret-99999", exclude_domains=(), http_post=conn_err)
        with self.assertRaises(SearchError) as ctx2:
            client_err.search("test")
        self.assertNotIn("tvly-secret-99999", str(ctx2.exception))


if __name__ == "__main__":
    unittest.main()
