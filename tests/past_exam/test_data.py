from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import requests

from past_exam.data import fetch, load
from tests.past_exam.sample import END, http, source_texts


class DataTests(unittest.TestCase):
    """Fetching, checking and loading, without network."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name) / "set" / "data"
        self.texts = source_texts()

    def _fetch(self, **kwargs: Any) -> Any:
        options = {"http_get": http(self.texts), "sleep": lambda _: None} | kwargs
        return fetch(self.folder, end=END, **options)

    def test_saved_and_loaded_data_are_equal_and_only_earthquakes_count(self) -> None:
        saved = self._fetch()
        self.assertEqual(saved, load(self.folder))
        self.assertTrue(all(size != 5.5 for _, size in saved.quakes))
        self.assertEqual(list(saved.quakes), sorted(saved.quakes))
        first = next(iter(saved.treasury["10 Yr"]))
        self.assertEqual(first, date(2025, 1, 1))

    def test_an_existing_set_is_never_replaced(self) -> None:
        self._fetch()
        with self.assertRaises(FileExistsError):
            self._fetch()

    def test_a_changed_file_is_refused(self) -> None:
        self._fetch()
        path = self.folder / "ecb.json"
        path.write_text(path.read_text().replace("1.", "2.", 1))
        with self.assertRaisesRegex(ValueError, "ecb.json"):
            load(self.folder)

    def test_missing_values_are_named_and_nothing_is_left_behind(self) -> None:
        rows = self.texts["data-api.ecb"].splitlines()
        self.texts["data-api.ecb"] = "\n".join(
            r for r in rows if not r.startswith("GBP,2026-09-11")
        )
        with self.assertRaisesRegex(ValueError, "GBP: no value on 2026-09-11"):
            self._fetch()
        self.assertFalse(self.folder.parent.exists())

    def test_one_more_try_after_a_server_error_and_no_third(self) -> None:
        good, calls = http(self.texts), []

        def flaky(url: str, **kwargs: Any) -> Any:
            calls.append(url)
            if len(calls) == 1:
                raise requests.ConnectionError("down")
            if len(calls) == 3:
                return SimpleNamespace(status_code=503)
            return good(url, **kwargs)

        self._fetch(http_get=flaky)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(calls[2], calls[3])

        def down(url: str, **_: Any) -> Any:
            calls.append(url)
            raise requests.ConnectionError("down")

        calls.clear()
        self.folder = self.folder.with_name("other")
        with self.assertRaises(requests.ConnectionError):
            self._fetch(http_get=down)
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
