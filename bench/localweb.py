"""Offline BM25 search and page reader over a world's synthetic `WorldPage` list.

Called by `bench.world` (to verify search rules), `bench.check`, and
`bench.runner` (as the `web_search` and `open_page` backends in `Toolbox`).
Fails closed on any URL outside the world so no real network call can occur.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from datetime import date, timedelta

from agent.search import SearchHit
from agent.web import Page, PageError
from bench.items import WorldPage

_BM25_K1 = 1.2
_BM25_B = 0.3
_MAX_HITS = 5
_SNIPPET_CHARS = 160
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "and",
        "or",
        "is",
        "are",
        "be",
        "by",
        "with",
        "from",
        "will",
        "how",
        "what",
        "when",
        "who",
        "this",
        "that",
        "it",
        "as",
        "was",
        "were",
        "has",
        "have",
        "not",
        "no",
        "than",
        "more",
        "least",
        "before",
        "after",
        "between",
        "into",
        "its",
    }
)


def _normalize_url(url: str) -> str:
    """Strip whitespace, URL fragment, and trailing slash for page lookup."""
    base = url.strip().split("#", 1)[0]
    return base.rstrip("/")


def _tokenize(text: str) -> list[str]:
    """Lowercase, extract `[a-z0-9]+`, drop trailing `s` on length > 3, and filter stopwords."""
    tokens: list[str] = []
    for word in _WORD_RE.findall(text.lower()):
        stem = word[:-1] if len(word) > 3 and word.endswith("s") else word
        if stem not in _STOPWORDS:
            tokens.append(stem)
    return tokens


def _make_snippet(text: str) -> str:
    """Return the first 160 characters of `text` with line breaks replaced by spaces."""
    inline = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return inline[:_SNIPPET_CHARS]


class LocalWeb:
    """Local search engine and fail-closed page reader over a fixed set of `WorldPage` entries."""

    def __init__(self, pages: Sequence[WorldPage], *, today: date) -> None:
        self._today = today
        self._pages = tuple(pages)
        self._by_url: dict[str, WorldPage] = {}
        for page in self._pages:
            self._by_url[_normalize_url(page.url)] = page

        self._listed_indices: list[int] = []
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for idx, page in enumerate(self._pages):
            if not page.listed:
                continue
            title_toks = _tokenize(page.title)
            text_toks = _tokenize(page.text)
            hidden_toks = _tokenize(page.hidden_words)
            all_toks = title_toks * 3 + text_toks + hidden_toks
            tf = Counter(all_toks)
            self._listed_indices.append(idx)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(all_toks))
            for word in tf:
                df[word] += 1

        self._n_listed = len(self._listed_indices)
        self._df = df
        self._avg_len = (sum(self._doc_lens) / self._n_listed) if self._n_listed > 0 else 0.0

    def search(self, query: str, *, recent_days: int | None = None) -> list[SearchHit]:
        """Rank listed pages with BM25 (`k1=1.2`, `b=0.3`) and return up to 5 hits.

        Uses corpus statistics (`N`, `df`, `avg_len`) across all listed pages
        even when `recent_days` filters by publication date. A `recent_days`
        value reaching before `date.min` clamps the cutoff to `date.min` (no
        date limit) instead of overflowing. Raises `ValueError` for an empty
        query or invalid `recent_days`.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        cutoff: date | None = None
        if recent_days is not None:
            if isinstance(recent_days, bool) or not isinstance(recent_days, int) or recent_days < 1:
                raise ValueError("recent_days must be a positive integer")
            max_days = (self._today - date.min).days
            cutoff = (
                date.min if recent_days >= max_days else self._today - timedelta(days=recent_days)
            )

        if self._n_listed == 0 or self._avg_len <= 0.0:
            return []

        q_words = list(dict.fromkeys(_tokenize(query)))
        if not q_words:
            return []

        n = self._n_listed
        avg_len = self._avg_len
        scored: list[tuple[float, int, WorldPage]] = []

        for pos, page_idx in enumerate(self._listed_indices):
            page = self._pages[page_idx]
            if cutoff is not None and page.published < cutoff:
                continue
            tf = self._doc_tfs[pos]
            doc_len = self._doc_lens[pos]
            denom_base = _BM25_K1 * ((1.0 - _BM25_B) + _BM25_B * (doc_len / avg_len))
            score = 0.0
            for word in q_words:
                freq = tf.get(word, 0)
                if freq <= 0:
                    continue
                df_w = self._df[word]
                idf = math.log(1.0 + (n - df_w + 0.5) / (df_w + 0.5))
                score += idf * freq * (_BM25_K1 + 1.0) / (freq + denom_base)
            if score > 0.0:
                scored.append((score, page_idx, page))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchHit(
                title=page.title,
                url=page.url,
                published=page.published.isoformat(),
                snippet=_make_snippet(page.text),
            )
            for _, _, page in scored[:_MAX_HITS]
        ]

    def read(self, url: str) -> Page:
        """Return a `Page` for a known URL (ignoring `#fragment` and trailing `/`).

        Raises `PageError("page not found")` for any URL outside this world.
        """
        if not isinstance(url, str):
            raise PageError("page not found")
        page = self._by_url.get(_normalize_url(url))
        if page is None:
            raise PageError("page not found")
        return Page(
            url=page.url,
            text=f"{page.title}\n\n{page.text}",
            truncated=False,
            attempts=1,
        )

    def knows(self, url: str) -> bool:
        """Return True if `url` resolves to any page in this world (listed or unlisted)."""
        if not isinstance(url, str):
            return False
        return _normalize_url(url) in self._by_url
