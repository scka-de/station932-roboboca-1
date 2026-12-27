from __future__ import annotations

import json
import socket
import unittest
from datetime import date
from typing import Any
from unittest.mock import patch

import requests

from agent.fred import FRED_API_NOTICE, FredClient, FredError


def _block_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network access is blocked in unit tests")


def _json_resp(status: int, payload: Any) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status
    resp._content = json.dumps(payload).encode("utf-8")
    resp.encoding = "utf-8"
    return resp


class TestFred(unittest.TestCase):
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

    def test_observations_oldest_first_and_missing_removed(self) -> None:
        def fake_get(url: str, **kwargs: Any) -> requests.Response:
            if url.endswith("/fred/series"):
                return _json_resp(
                    200,
                    {
                        "seriess": [
                            {
                                "id": "DGS10",
                                "title": "10-Year Treasury",
                                "units": "Percent",
                                "frequency": "Daily",
                                "seasonal_adjustment": "Not Seasonally Adjusted",
                                "last_updated": "2027-01-05",
                            }
                        ]
                    },
                )
            return _json_resp(
                200,
                {
                    "observations": [
                        {"date": "2027-01-03", "value": "1.5"},
                        {"date": "2027-01-02", "value": "."},
                        {"date": "2027-01-01", "value": "2"},
                    ]
                },
            )

        client = FredClient("my-secret-fred-key-12345", http_get=fake_get, sleep=lambda _: None)
        s = client.series("DGS10")
        self.assertEqual(s.values, (2.0, 1.5))
        self.assertEqual(s.dates, (date(2027, 1, 1), date(2027, 1, 3)))
        self.assertEqual(s.units, "Percent")

    def test_error_never_contains_key_or_url_and_retries_once(self) -> None:
        secret = "fred-secret-key-987654321"

        # 400 with full URL containing key in response text -> FredError has no key
        client_400 = FredClient(
            secret,
            http_get=lambda u, **kw: _json_resp(
                400, {"error_message": f"bad {u}?api_key={secret}"}
            ),
            sleep=lambda _: None,
        )
        with self.assertRaises(FredError) as ctx_400:
            client_400.series("DGS10")
        self.assertNotIn(secret, str(ctx_400.exception))
        self.assertNotIn("api_key", str(ctx_400.exception))

        # ConnectionError whose message contains the full address -> retried once, no key in error
        attempts = {"n": 0}

        def fail_conn(url: str, **kwargs: Any) -> requests.Response:
            attempts["n"] += 1
            raise requests.ConnectionError(f"Failed for {url}?api_key={secret}")

        client_conn = FredClient(secret, http_get=fail_conn, sleep=lambda _: None)
        with self.assertRaises(FredError) as ctx_conn:
            client_conn.search("inflation")
        self.assertEqual(attempts["n"], 2)
        self.assertNotIn(secret, str(ctx_conn.exception))
        self.assertNotIn("stlouisfed", str(ctx_conn.exception))

        # Invalid series_id rejected before any HTTP call
        with self.assertRaises(ValueError):
            client_conn.series("bad/id?x=1")

    def test_503_then_200_retries_once_and_succeeds(self) -> None:
        calls = {"n": 0}

        def flaky_503(url: str, **kwargs: Any) -> requests.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return _json_resp(503, {"error_message": "temporarily unavailable"})
            return _json_resp(
                200,
                {
                    "seriess": [
                        {
                            "id": "CPIAUCSL",
                            "title": "Consumer Price Index",
                            "units": "Index",
                            "frequency": "Monthly",
                            "seasonal_adjustment": "SA",
                            "observation_end": "2026-11-01",
                        }
                    ]
                },
            )

        client = FredClient("test-key", http_get=flaky_503, sleep=lambda _: None)
        results = client.search("cpi")
        self.assertEqual(calls["n"], 2)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], "CPIAUCSL")

    def test_500_retries_once_and_504_does_not(self) -> None:
        import run_bot

        self.assertEqual(run_bot.FRED_API_NOTICE, FRED_API_NOTICE)

        # 500 then 200 -> succeeds after 2 calls
        calls_ok = {"n": 0}

        def flaky_500(url: str, **kwargs: Any) -> requests.Response:
            calls_ok["n"] += 1
            if calls_ok["n"] == 1:
                return _json_resp(500, {"error_message": "internal server error"})
            return _json_resp(
                200,
                {
                    "seriess": [
                        {
                            "id": "DGS10",
                            "title": "10-Year Treasury",
                            "units": "Percent",
                            "frequency": "Daily",
                            "seasonal_adjustment": "NSA",
                            "observation_end": "2026-12-25",
                        }
                    ]
                },
            )

        client_ok = FredClient("test-key", http_get=flaky_500, sleep=lambda _: None)
        results = client_ok.search("treasury")
        self.assertEqual(calls_ok["n"], 2)
        self.assertEqual(results[0]["id"], "DGS10")

        # 500 twice -> FredError("FRED HTTP 500") after 2 calls
        calls_500 = {"n": 0}

        def always_500(url: str, **kwargs: Any) -> requests.Response:
            calls_500["n"] += 1
            return _json_resp(500, {"error_message": "internal server error"})

        client_500 = FredClient("test-key", http_get=always_500, sleep=lambda _: None)
        with self.assertRaises(FredError) as ctx_500:
            client_500.search("treasury")
        self.assertEqual(calls_500["n"], 2)
        self.assertEqual(str(ctx_500.exception), "FRED HTTP 500")

        # 504 -> FredError("FRED HTTP 504") after 1 call (not retried)
        calls_504 = {"n": 0}

        def once_504(url: str, **kwargs: Any) -> requests.Response:
            calls_504["n"] += 1
            return _json_resp(504, {"error_message": "gateway timeout"})

        client_504 = FredClient("test-key", http_get=once_504, sleep=lambda _: None)
        with self.assertRaises(FredError) as ctx_504:
            client_504.search("treasury")
        self.assertEqual(calls_504["n"], 1)
        self.assertEqual(str(ctx_504.exception), "FRED HTTP 504")


if __name__ == "__main__":
    unittest.main()
