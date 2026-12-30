"""Result dates and the rerank-failure warning (synthetic data)."""

import os
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from memory_store import server
from memory_store.result_dates import file_date, mail_date

STAMP = datetime(2020, 3, 4, 12, tzinfo=UTC).timestamp()


class ResultDateTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "root"
        self.root.mkdir()
        for path in (self.root / "note.md", self.root.parent / "outside.md"):
            path.write_text("x")
            os.utime(path, (STAMP, STAMP))

    def test_stored_document_date_wins(self):
        item = {"path": "2024-01-02.md", "doc_date": "2023-05-06"}
        self.assertEqual(
            file_date(item, self.root), {"date": "2023-05-06", "date_kind": "document"}
        )

    def test_last_valid_path_date(self):
        for path, expected in (
            ("2024-01-01/minutes-2024-02-03.md", "2024-02-03"),
            ("2024-01-01/version-2024-13-99.md", "2024-01-01"),
        ):
            self.assertEqual(file_date({"path": path}, None)["date"], expected)

    def test_modification_time_is_labelled(self):
        self.assertEqual(
            file_date({"path": "note.md"}, self.root),
            {"date": "2020-03-04", "date_kind": "modified"},
        )

    def test_unknown_date_is_omitted(self):
        for path, root in (
            ("missing.md", self.root),
            ("../outside.md", self.root),
            ("note.md", None),
            ("", self.root),
            ("bad\0name", self.root),
            ("ref-12024-01-019.md", None),
        ):
            self.assertEqual(file_date({"path": path, "doc_date": "soon"}, root), {}, path)

    def test_mail_dates(self):
        for value in ("2024-02-03T10:00:00Z", "Sat, 3 Feb 2024 10:00:00 +0100"):
            self.assertEqual(mail_date(value), {"date": "2024-02-03", "date_kind": "sent"})
        for value in (None, "", "yesterday", "2024-02-31"):
            self.assertEqual(mail_date(value), {})

    def test_search_adds_the_date_to_provenance(self):
        row = {"id": "a", "path": "note.md", "text": "topic", "heading": "H", "line": 1, "score": 1}
        with (
            patch.object(server, "ROOT", str(self.root)),
            patch.object(server, "hybrid_search", return_value=[row]),
        ):
            results, *_ = server.unified_search_with_coverage("topic", 5, "main")
        self.assertEqual(results[0]["provenance"]["date"], "2020-03-04")
        self.assertEqual(results[0]["provenance"]["date_kind"], "modified")


class RerankWarningTests(unittest.TestCase):
    def search(self, status):
        row = {"id": "a", "path": "a.md", "text": "topic", "heading": "H", "line": 1, "score": 1}
        with (
            patch.object(server, "hybrid_search", return_value=[row]),
            patch.object(server, "nimble_rerank", side_effect=lambda q, rows: rows),
            patch.object(server, "nimble_last_status", return_value=status),
        ):
            _, warnings, *_ = server.unified_search_with_coverage("topic", 5, "main")
        return [w for w in warnings if w.startswith("rerank:")]

    def test_failures_and_cooldown_warn(self):
        for status, cause in (
            ({"status": "failed", "reason": "deadline"}, "timed out"),
            ({"status": "failed", "reason": "error"}, "failed"),
            ({"status": "cooldown"}, "skipped after a recent failure"),
        ):
            self.assertEqual(
                self.search(status),
                [f"rerank: {cause}; results are in search order (not reranked)"],
            )

    def test_healthy_states_are_silent(self):
        for status in (None, {"status": "applied"}, {"status": "skipped"}, {"status": "disabled"}):
            self.assertEqual(self.search(status), [])
