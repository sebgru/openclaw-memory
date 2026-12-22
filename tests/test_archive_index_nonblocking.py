"""Archive/main index runs: single embedding pass, short write transactions,
fail-fast concurrent triggers and a JSON 503 instead of a dropped status
connection while the database is locked."""

import fcntl
import json
import sqlite3
import sys
import tempfile
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from memory_store import server
from memory_store.document_indexer import IndexBusyError as DocumentIndexBusyError
from memory_store.embeddings import hash_embedding
from memory_store.indexer import IndexBusyError, Indexer
from memory_store.sqlite_store import SQLiteStore


class RecordingVectorStore:
    def __init__(self):
        self.points = {}
        self.deleted = []

    def upsert(self, records, embed):
        for cid, path, heading, body, _line in records:
            self.points[cid] = (path, embed(f"{heading} {body}"))

    def delete_file(self, path):
        self.deleted.append(path)
        self.points = {k: v for k, v in self.points.items() if v[0] != path}


class IndexerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "corpus"
        self.root.mkdir()
        self.store = SQLiteStore(Path(self.tmp.name) / "index.db", 32)
        self.calls = []

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def embed(self, text, dimensions=None):
        # Embedding is a remote call in production; it must never run while
        # the shared connection holds an open write transaction.
        self.calls.append(text)
        self.assertFalse(self.store.db.in_transaction)
        return hash_embedding(text, 32)

    def indexer(self, vector_store=None):
        return Indexer(self.root, self.store, vector_store=vector_store, embed=self.embed)

    def test_each_chunk_embedded_once_outside_transaction(self):
        (self.root / "a.md").write_text("# One\nalpha\n\n# Two\nbeta")
        vectors = RecordingVectorStore()
        stats = self.indexer(vectors).scan()
        self.assertEqual(stats.added, 1)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(len(vectors.points), 2)
        # SQLite and the vector store hold the identical vector per chunk.
        for cid, (_path, vector) in vectors.points.items():
            self.assertEqual(self.store.vector(cid), vector)

    def test_unchanged_files_are_not_reembedded(self):
        (self.root / "a.md").write_text("# One\nalpha")
        (self.root / "b.md").write_text("# Two\nbeta")
        vectors = RecordingVectorStore()
        self.indexer(vectors).scan()
        self.calls.clear()
        (self.root / "b.md").write_text("# Two\nbeta changed")
        (self.root / "c.md").write_text("# Three\ngamma")
        stats = self.indexer(vectors).scan()
        self.assertEqual(stats.as_dict(), {"added": 1, "changed": 1, "removed": 0, "unchanged": 1})
        self.assertEqual(len(self.calls), 2)
        (self.root / "a.md").unlink()
        self.calls.clear()
        stats = self.indexer(vectors).scan()
        self.assertEqual(stats.removed, 1)
        self.assertEqual(self.calls, [])
        self.assertNotIn("a.md", {path for path, _ in vectors.points.values()})

    def test_concurrent_scan_fails_fast_and_keeps_started_timestamp(self):
        (self.root / "a.md").write_text("# One\nalpha")
        indexer = self.indexer()
        self.store.set_index_metadata("last_index_started_at", "running-pass")
        with open(indexer.lock_path, "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            with self.assertRaises(IndexBusyError):
                indexer.scan()
        meta = self.store.index_metadata()
        self.assertEqual(meta["last_index_started_at"], "running-pass")
        self.assertEqual(self.calls, [])
        self.assertEqual(indexer.scan().added, 1)

    def test_document_indexer_shares_busy_error(self):
        self.assertIs(DocumentIndexBusyError, IndexBusyError)


class ArchiveEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        Thread(target=cls.http.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.archive_dir = Path(self.tmp.name) / "archive"
        self.archive_dir.mkdir()
        (self.archive_dir / "old.md").write_text("# Old\nhistorical evidence")
        self.archive_db = SQLiteStore(Path(self.tmp.name) / "archive.db", server.DIM)
        self.previous = (server.ARCHIVE_ROOT, server.archive_store, server.archive_vector_store)
        server.ARCHIVE_ROOT = str(self.archive_dir)
        server.archive_store = self.archive_db
        server.archive_vector_store = None

    def tearDown(self):
        server.ARCHIVE_ROOT, server.archive_store, server.archive_vector_store = self.previous
        self.archive_db.close()
        self.tmp.cleanup()

    def request(self, method, path):
        c = HTTPConnection(*self.http.server_address)
        c.request(method, path)
        r = c.getresponse()
        data = r.read()
        return r.status, json.loads(data) if data else None

    def test_archive_index_returns_409_while_running(self):
        lock_path = self.archive_db.database_path + ".lock"
        with open(lock_path, "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            status, body = self.request("POST", "/archive/index")
        self.assertEqual(status, 409)
        self.assertIn("already running", body["error"])
        status, body = self.request("POST", "/archive/index")
        self.assertEqual(status, 202)
        job = server.archive_jobs.wait()
        self.assertEqual((job["status"], job["counts"]["added"]), ("succeeded", 1))

    def test_archive_status_and_search_readable_with_open_reader(self):
        self.assertEqual(self.request("POST", "/archive/index")[0], 202)
        server.archive_jobs.wait()
        status, body = self.request("GET", "/archive/status")
        self.assertEqual((status, body["files"]), (200, 1))
        status, body = self.request("GET", "/archive/search?q=historical")
        self.assertEqual(status, 200)
        self.assertEqual(body["results"][0]["path"], "old.md")

    def test_archive_status_busy_database_returns_json_503(self):
        busy = sqlite3.OperationalError("database is locked")
        with patch.object(self.archive_db, "_read_connection", side_effect=busy):
            status, body = self.request("GET", "/archive/status")
        self.assertEqual(status, 503)
        self.assertEqual(body["error"], "archive database busy")


if __name__ == "__main__":
    unittest.main()
