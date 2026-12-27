"""FRED (Federal Reserve Economic Data) API client for searching and reading series.

Called by `agent.tools` (`fred_search` and `fred_series`). Because the FRED API
key travels in the URL query string, every `FredError` deliberately omits URLs,
headers, and `str()` of `requests` exceptions so the key can never leak.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

import requests

_FRED_BASE = "https://api.stlouisfed.org/fred"
FRED_API_NOTICE = (
    "This product uses the FRED® API but is not endorsed or certified "
    "by the Federal Reserve Bank of St. Louis."
)
_SERIES_ID_RE = re.compile(r"[A-Za-z0-9_]{1,60}")
_TIMEOUT_S = 20.0
_RETRY_DELAY_S = 2.0
_RETRY_STATUSES = frozenset({500, 502, 503})
_MAX_OBSERVATIONS = 1300
_MAX_SEARCH_RESULTS = 8


class FredError(RuntimeError):
    """Raised on FRED API failure; never contains URLs, query strings, or raw request errors."""


@dataclass(frozen=True)
class FredSeries:
    """Metadata and chronological numeric observations for one FRED time series."""

    series_id: str
    title: str
    units: str
    frequency: str
    seasonal_adjustment: str
    last_updated: str
    dates: tuple[date, ...]
    values: tuple[float, ...]


class FredClient:
    """Client for FRED series search, metadata, and observations with one transient retry."""

    def __init__(
        self,
        api_key: str,
        *,
        http_get: Callable[..., requests.Response] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key
        self._http_get = http_get
        self._sleep = sleep

    def _get_json(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        """Request one FRED JSON endpoint with one 2 s retry on connection/500/502/503 errors."""
        url = f"{_FRED_BASE}/{endpoint}"
        full_params = {**params, "api_key": self._api_key, "file_type": "json"}
        get_fn = self._http_get if self._http_get is not None else requests.get

        for attempt in (1, 2):
            try:
                resp = get_fn(url, params=full_params, timeout=_TIMEOUT_S)
            except requests.Timeout as exc:
                raise FredError("FRED request timed out") from exc
            except (requests.ConnectionError, OSError) as exc:
                if attempt == 1:
                    self._sleep(_RETRY_DELAY_S)
                    continue
                raise FredError("FRED connection failed") from exc
            except requests.RequestException as exc:
                raise FredError(f"FRED request failed ({type(exc).__name__})") from exc

            status = resp.status_code
            if status in _RETRY_STATUSES and attempt == 1:
                self._sleep(_RETRY_DELAY_S)
                continue
            if status != 200:
                raise FredError(f"FRED HTTP {status}")

            try:
                data = resp.json()
            except ValueError as exc:
                raise FredError("FRED returned invalid JSON") from exc
            if not isinstance(data, dict):
                raise FredError("FRED returned unexpected payload")
            return data

        raise FredError("FRED request failed")

    def search(self, text: str) -> list[dict[str, str]]:
        """Search FRED for up to 8 series matching `text`.

        Returns a list of dicts with `id`, `title`, `units`, `frequency`,
        `seasonal_adjustment`, and `last_date`. Raises `ValueError` on blank
        text and `FredError` on API failure.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("search text must be a non-empty string")
        data = self._get_json(
            "series/search",
            {"search_text": text.strip(), "limit": _MAX_SEARCH_RESULTS},
        )
        raw_list = data.get("seriess")
        if not isinstance(raw_list, list):
            return []
        out: list[dict[str, str]] = []
        for item in raw_list[:_MAX_SEARCH_RESULTS]:
            if not isinstance(item, dict):
                continue
            out.append(
                {
                    "id": str(item.get("id") or ""),
                    "title": str(item.get("title") or ""),
                    "units": str(item.get("units") or ""),
                    "frequency": str(item.get("frequency") or ""),
                    "seasonal_adjustment": str(item.get("seasonal_adjustment") or ""),
                    "last_date": str(item.get("observation_end") or ""),
                }
            )
        return out

    def series(self, series_id: str) -> FredSeries:
        """Fetch metadata and up to 1,300 recent numeric observations for `series_id`.

        Drops non-numeric missing entries (such as FRED's `'.'`) and returns
        observations ordered oldest first. Raises `ValueError` for an invalid
        `series_id` format and `FredError` on API failure or missing data.
        """
        if not isinstance(series_id, str) or not _SERIES_ID_RE.fullmatch(series_id):
            raise ValueError(
                "series_id must match [A-Za-z0-9_]{1,60} (letters, digits, underscores only)"
            )

        meta_data = self._get_json("series", {"series_id": series_id})
        seriess = meta_data.get("seriess")
        if not isinstance(seriess, list) or not seriess or not isinstance(seriess[0], dict):
            raise FredError(f"FRED series {series_id} not found")
        info = seriess[0]

        obs_data = self._get_json(
            "series/observations",
            {"series_id": series_id, "sort_order": "desc", "limit": _MAX_OBSERVATIONS},
        )
        raw_obs = obs_data.get("observations")
        if not isinstance(raw_obs, list):
            raise FredError(f"FRED series {series_id} returned no observations")

        pairs: list[tuple[date, float]] = []
        for item in raw_obs:
            if not isinstance(item, dict):
                continue
            raw_date = item.get("date")
            raw_val = item.get("value")
            if not isinstance(raw_date, str) or not isinstance(raw_val, str):
                continue
            try:
                dt = date.fromisoformat(raw_date.strip())
                val = float(raw_val.strip())
            except ValueError:
                continue
            if not math.isfinite(val):
                continue
            pairs.append((dt, val))

        if not pairs:
            raise FredError(f"FRED series {series_id} has no valid numeric observations")

        # Observations were fetched newest first (sort_order=desc); reverse to oldest first.
        pairs.reverse()
        return FredSeries(
            series_id=series_id,
            title=str(info.get("title") or ""),
            units=str(info.get("units") or ""),
            frequency=str(info.get("frequency") or ""),
            seasonal_adjustment=str(info.get("seasonal_adjustment") or ""),
            last_updated=str(info.get("last_updated") or ""),
            dates=tuple(d for d, _ in pairs),
            values=tuple(v for _, v in pairs),
        )
