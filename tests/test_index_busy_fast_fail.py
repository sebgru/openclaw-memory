"""Regression tests for v1.40.1 post-deploy findings.

1. ``Indexer.__init__`` must not query the shared sqlite connection: while a long
   index transaction holds it, a second trigger waited there instead of failing
   fast with ``IndexBusyError`` (HTTP 409).
2. Removing a file must delete its FTS/trigram rows in batched statements, not
   one full-table FTS scan per chunk.
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from memory_store import sqlite_store
from memory_store.indexer import Indexer
from memory_store.sqlite_store import SQLiteStore


class _ExplodingDb:
    """Stand-in for a shared connection that is busy and must not be touched."""

    def execute(self, *args, **kwargs):
        raise AssertionError(f"Indexer touched the shared connection: {args[:1]!r}")


class IndexerConstructorTests(unittest.TestCase):
    def test_constructor_uses_cached_database_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteStore(str(Path(tmp) / "archive.db"))
            real_db = store.db
            store.db = _ExplodingDb()
            try:
                indexer = Indexer(tmp, store)
            finally:
                store.db = real_db
            self.assertEqual(indexer.lock_path, store.database_path + ".lock")

    def test_constructor_falls_back_for_store_doubles(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteStore(str(Path(tmp) / "archive.db"))

            class Double:
                db = store.db
                dimensions = store.dimensions

            indexer = Indexer(tmp, Double())
            self.assertEqual(indexer.lock_path, store.database_path + ".lock")


class BatchedFtsDeleteTests(unittest.TestCase):
    def _store(self, tmp, fuzzy):
        return SQLiteStore(str(Path(tmp) / "a.db"), enable_fuzzy=fuzzy)

    def _seed(self, store, path, n):
        chunks = [(f"{path}#{i}", "H", f"body {path} token{i}", i + 1) for i in range(n)]
        store.upsert_file(path, "d", chunks)

    def test_delete_file_batches_fts_deletes_and_removes_all_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp, fuzzy=True)
            n = sqlite_store.FTS_DELETE_BATCH * 2 + 7
            self._seed(store, "big.md", n)
            self._seed(store, "keep.md", 3)

            statements = []
            store.db.set_trace_callback(statements.append)
            try:
                store.delete_file("big.md")
            finally:
                store.db.set_trace_callback(None)

            fts_deletes = [
                s for s in statements if s.lstrip().upper().startswith("DELETE FROM CHUNKS_FTS")
            ]
            self.assertEqual(len(fts_deletes), 3)  # ceil(n / batch), not n

            db = store.db
            self.assertEqual(
                db.execute("SELECT count(*) FROM chunks WHERE path='big.md'").fetchone()[0], 0
            )
            self.assertEqual(
                db.execute("SELECT count(*) FROM chunks_fts WHERE path='big.md'").fetchone()[0], 0
            )
            self.assertEqual(
                db.execute("SELECT count(*) FROM chunks_fts WHERE path='keep.md'").fetchone()[0], 3
            )
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM chunks_trigram WHERE path='big.md'"
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM chunks_trigram WHERE path='keep.md'"
                ).fetchone()[0],
                3,
            )

    def test_reupsert_replaces_fts_rows_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp, fuzzy=False)
            self._seed(store, "a.md", 5)
            self._seed(store, "a.md", 2)
            self.assertEqual(store.db.execute("SELECT count(*) FROM chunks_fts").fetchone()[0], 2)


if __name__ == "__main__":
    unittest.main()
