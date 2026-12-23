"""Tavily web search client for the forecasting agent.

Called by `agent.tools` (`web_search`). Sends basic search queries with
blocked-domain exclusion and optional `start_date`, filters blocked hosts on
the returned hits too, and wraps all failures into `SearchError` without
leaking headers, query strings, or raw `requests` exception messages.
"""

from __future__ import annotations

import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import requests

_TAVILY_URL = "https://api.tavily.com/search"
_MAX_QUERY_CHARS = 400
_TIMEOUT_S = 20.0
_MAX_RESULTS = 5


@dataclass(frozen=True)
class SearchHit:
    """One search result returned by Tavily."""

    title: str
    url: str
    published: str | None
    snippet: str


class SearchError(RuntimeError):
    """Raised when a search request fails; never contains headers or raw request errors."""


def _is_blocked_url(url: str, blocked_domains: tuple[str, ...]) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower().rstrip(".")
    if not host:
        return True
    for dom in blocked_domains:
        d = dom.strip().lower().rstrip(".")
        if host == d or host.endswith("." + d):
            return True
    return False


class TavilySearch:
    """Thin client for the Tavily search endpoint with domain filtering."""

    def __init__(
        self,
        api_key: str,
        *,
        exclude_domains: Sequence[str],
        http_post: Callable[..., requests.Response] | None = None,
        today: Callable[[], date] | None = None,
    ) -> None:
        self._api_key = api_key
        self._exclude_domains = tuple(exclude_domains)
        self._http_post = http_post
        self._today = today or (lambda: datetime.now(UTC).date())

    def search(self, query: str, *, recent_days: int | None = None) -> list[SearchHit]:
        """Run one Tavily search and return up to 5 non-blocked `SearchHit` entries.

        Truncates `query` to 400 characters and converts `recent_days` into an
        ISO `start_date`. Raises `ValueError` on empty query or invalid
        `recent_days`, and `SearchError` on network, timeout, quota, or HTTP
        errors (without retrying).
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        q = query.strip()[:_MAX_QUERY_CHARS]

        body: dict[str, Any] = {
            "query": q,
            "search_depth": "basic",
            "max_results": _MAX_RESULTS,
            "include_published_date": True,
            "exclude_domains": list(self._exclude_domains),
        }
        if recent_days is not None:
            if isinstance(recent_days, bool) or not isinstance(recent_days, int) or recent_days < 1:
                raise ValueError("recent_days must be a positive integer")
            start = self._today() - timedelta(days=recent_days)
            body["start_date"] = start.isoformat()

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        post_fn = self._http_post if self._http_post is not None else requests.post
        try:
            resp = post_fn(_TAVILY_URL, json=body, headers=headers, timeout=_TIMEOUT_S)
        except requests.Timeout as exc:
            raise SearchError("search timed out") from exc
        except (requests.RequestException, OSError) as exc:
            raise SearchError(f"search failed ({type(exc).__name__})") from exc

        status = resp.status_code
        if status == 401:
            raise SearchError("search key refused")
        if status == 429:
            raise SearchError("search is busy")
        if status in (432, 433):
            raise SearchError("monthly search quota used")
        if status != 200:
            raise SearchError(f"HTTP {status}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise SearchError("search returned invalid JSON") from exc

        raw_results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(raw_results, list):
            return []

        hits: list[SearchHit] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            if not url or _is_blocked_url(url, self._exclude_domains):
                continue
            title = str(item.get("title") or "").strip()
            snippet = str(item.get("content") or item.get("snippet") or "").strip()
            pub_raw = item.get("published_date")
            published = (
                str(pub_raw).strip() if isinstance(pub_raw, str) and pub_raw.strip() else None
            )
            hits.append(SearchHit(title=title, url=url, published=published, snippet=snippet))
        return hits[:_MAX_RESULTS]
