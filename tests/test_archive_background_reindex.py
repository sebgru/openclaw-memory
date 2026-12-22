"""POST /archive/index runs in the background (202), GET /archive/status exposes
the job, and locked/busy SQLite databases yield 503 + Retry-After."""

import fcntl
import json
import sqlite3
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from memory_store import server
from memory_store.indexer import IndexBusyError, Indexer, ScanStats
from memory_store.reindex_jobs import ReindexJobs, sanitize_error
from memory_store.sqlite_store import SQLiteStore


class BlockingIndexer:
    """Stand-in indexer whose scan waits for the test to release it."""

    def __init__(self, outcome=None):
        self.started = threading.Event()
        self.release = threading.Event()
        self.outcome = outcome

    def busy(self):
        return False

    def scan(self):
        self.started.set()
        self.release.wait(10)
        if self.outcome is not None:
            raise self.outcome
        return ScanStats(added=2, changed=1, removed=0, unchanged=3)


class BackgroundReindexTests(unittest.TestCase):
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
        self.previous = (
            server.ARCHIVE_ROOT,
            server.archive_store,
            server.archive_vector_store,
            server.archive_jobs,
        )
        server.ARCHIVE_ROOT = str(self.archive_dir)
        server.archive_store = self.archive_db
        server.archive_vector_store = None
        server.archive_jobs = ReindexJobs()

    def tearDown(self):
        server.archive_jobs.wait()
        (
            server.ARCHIVE_ROOT,
            server.archive_store,
            server.archive_vector_store,
            server.archive_jobs,
        ) = self.previous
        self.archive_db.close()
        self.tmp.cleanup()

    def request(self, method, path):
        c = HTTPConnection(*self.http.server_address)
        c.request(method, path)
        r = c.getresponse()
        data = r.read()
        headers = dict(r.getheaders())
        c.close()
        return r.status, (json.loads(data) if data else None), headers

    def test_post_returns_202_and_job_succeeds(self):
        status, body, _ = self.request("POST", "/archive/index")
        self.assertEqual(status, 202)
        self.assertEqual(set(body), {"job_id", "status", "started_at"})
        self.assertEqual(body["status"], "running")
        job = server.archive_jobs.wait()
        self.assertEqual(job["job_id"], body["job_id"])
        self.assertEqual(job["status"], "succeeded")
        self.assertEqual(job["counts"], {"added": 1, "changed": 0, "removed": 0, "unchanged": 0})
        self.assertIsNone(job["error"])
        self.assertIsNotNone(job["finished_at"])
        status, payload, _ = self.request("GET", "/archive/status")
        self.assertEqual(status, 200)
        self.assertEqual(payload["reindex"]["job_id"], body["job_id"])
        self.assertEqual(payload["reindex"]["status"], "succeeded")
        self.assertEqual(payload["reindex"]["counts"]["added"], 1)
        self.assertEqual(payload["files"], 1)

    def test_status_has_no_job_before_first_run(self):
        status, payload, _ = self.request("GET", "/archive/status")
        self.assertEqual(status, 200)
        self.assertIsNone(payload["reindex"])

    def test_second_post_returns_409_with_running_job_id(self):
        fake = BlockingIndexer()
        with patch.object(server, "indexer", return_value=fake):
            status, first, _ = self.request("POST", "/archive/index")
            self.assertEqual(status, 202)
            self.assertTrue(fake.started.wait(5))
            status, second, _ = self.request("POST", "/archive/index")
            self.assertEqual(status, 409)
            self.assertEqual(second["job_id"], first["job_id"])
            self.assertIn("already running", second["error"])
            status, payload, _ = self.request("GET", "/archive/status")
            self.assertEqual(payload["reindex"]["status"], "running")
            self.assertIsNone(payload["reindex"]["finished_at"])
            fake.release.set()
            job = server.archive_jobs.wait()
        self.assertEqual(job["status"], "succeeded")
        self.assertEqual(job["counts"], {"added": 2, "changed": 1, "removed": 0, "unchanged": 3})

    def test_new_job_can_start_after_previous_finished(self):
        first = self.request("POST", "/archive/index")[1]
        server.archive_jobs.wait()
        second = self.request("POST", "/archive/index")
        self.assertEqual(second[0], 202)
        self.assertNotEqual(second[1]["job_id"], first["job_id"])
        job = server.archive_jobs.wait()
        self.assertEqual(job["counts"]["unchanged"], 1)

    def test_post_returns_409_when_other_process_holds_scan_lock(self):
        with open(self.archive_db.database_path + ".lock", "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            status, body, _ = self.request("POST", "/archive/index")
        self.assertEqual(status, 409)
        self.assertNotIn("job_id", body)
        self.assertIsNone(server.archive_jobs.snapshot())

    def test_failed_job_reports_sanitized_error(self):
        fake = BlockingIndexer(RuntimeError("secret /srv/archive/private.md token=abc"))
        fake.release.set()
        with patch.object(server, "indexer", return_value=fake):
            self.assertEqual(self.request("POST", "/archive/index")[0], 202)
            job = server.archive_jobs.wait()
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["error"], "reindex failed (RuntimeError)")
        self.assertIsNone(job["counts"])
        self.assertIsNotNone(job["finished_at"])
        status, payload, _ = self.request("GET", "/archive/status")
        self.assertEqual(payload["reindex"]["status"], "failed")
        self.assertNotIn("secret", json.dumps(payload["reindex"]))

    def test_missing_archive_root_returns_400_synchronously(self):
        server.ARCHIVE_ROOT = str(Path(self.tmp.name) / "missing")
        status, payload, _ = self.request("POST", "/archive/index")
        self.assertEqual((status, payload), (400, {"error": "archive root does not exist"}))
        self.assertNotIn(self.tmp.name, json.dumps(payload))
        self.assertIsNone(server.archive_jobs.snapshot())
        self.assertEqual(
            self.archive_db.index_metadata()["last_index_error"], "archive root does not exist"
        )

    def test_unset_archive_root_returns_400(self):
        server.ARCHIVE_ROOT = None
        status, payload, _ = self.request("POST", "/archive/index")
        self.assertEqual((status, payload["error"]), (400, "archive root does not exist"))
        self.assertIsNone(server.archive_jobs.snapshot())

    def test_missing_archive_root_with_locked_db_returns_503(self):
        server.ARCHIVE_ROOT = str(Path(self.tmp.name) / "missing")
        error = sqlite3.OperationalError("database is locked: /secret/db")
        with patch.object(self.archive_db, "set_index_metadata", side_effect=error):
            status, payload, headers = self.request("POST", "/archive/index")
        self.assertEqual((status, payload["error"]), (503, "archive database busy"))
        self.assertEqual(headers["Retry-After"], "5")
        self.assertNotIn("secret", json.dumps(payload))

    def test_job_failing_after_start_is_reported_by_status(self):
        blocker = BlockingIndexer(FileNotFoundError("/secret/p"))
        blocker.release.set()
        with patch.object(server, "indexer", return_value=blocker):
            self.assertEqual(self.request("POST", "/archive/index")[0], 202)
        job = server.archive_jobs.wait()
        self.assertEqual((job["status"], job["error"]), ("failed", "archive root does not exist"))

    def test_failed_job_does_not_block_a_retry(self):
        blocker = BlockingIndexer(RuntimeError("boom"))
        blocker.release.set()
        with patch.object(server, "indexer", return_value=blocker):
            self.request("POST", "/archive/index")
        self.assertEqual(server.archive_jobs.wait()["status"], "failed")
        self.assertEqual(self.request("POST", "/archive/index")[0], 202)
        self.assertEqual(server.archive_jobs.wait()["status"], "succeeded")

    def test_sanitize_error_classes(self):
        self.assertEqual(sanitize_error(IndexBusyError("x")), "index already running")
        self.assertEqual(sanitize_error(FileNotFoundError("/p")), "archive root does not exist")
        self.assertEqual(
            sanitize_error(sqlite3.OperationalError("database is locked: /db")),
            "database busy or unavailable",
        )
        self.assertEqual(sanitize_error(KeyError("k")), "reindex failed (KeyError)")

    def test_wait_without_job_returns_none(self):
        self.assertIsNone(ReindexJobs().wait())

    def test_indexer_busy_probe(self):
        indexer = Indexer(self.archive_dir, self.archive_db)
        self.assertFalse(indexer.busy())
        with open(indexer.lock_path, "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            self.assertTrue(indexer.busy())
        self.assertFalse(indexer.busy())

    def test_archive_not_configured_still_404(self):
        server.archive_store = None
        self.assertEqual(self.request("POST", "/archive/index")[0], 404)

    def assert_retry_after(self, status, body, headers):
        self.assertEqual(status, 503)
        self.assertEqual(headers["Retry-After"], str(server.DB_RETRY_AFTER_SECONDS))
        self.assertEqual(body["retry_after"], server.DB_RETRY_AFTER_SECONDS)
        self.assertNotIn("locked", json.dumps(body))
        self.assertNotIn(self.tmp.name, json.dumps(body))

    def test_archive_status_busy_returns_503_with_retry_after(self):
        busy = sqlite3.OperationalError(f"database is locked: {self.tmp.name}/archive.db")
        with patch.object(self.archive_db, "_read_connection", side_effect=busy):
            self.assert_retry_after(*self.request("GET", "/archive/status"))
        self.assertEqual(
            self.request("GET", "/archive/status")[0], 200, "recovers once the lock clears"
        )

    def test_archive_status_database_error_returns_503(self):
        broken = sqlite3.DatabaseError("database disk image is malformed")
        with patch.object(server, "database_availability", side_effect=broken):
            status, body, headers = self.request("GET", "/archive/status")
        self.assert_retry_after(status, body, headers)
        self.assertEqual(body["error"], "archive database busy")

    def test_archive_index_busy_database_returns_503_with_retry_after(self):
        busy = sqlite3.OperationalError("database is locked")
        with patch.object(Indexer, "busy", side_effect=busy):
            self.assert_retry_after(*self.request("POST", "/archive/index"))
        self.assertIsNone(server.archive_jobs.snapshot())

    def test_main_index_busy_database_returns_503_with_retry_after(self):
        busy = sqlite3.OperationalError("database is locked")
        with patch.object(Indexer, "scan", side_effect=busy):
            self.assert_retry_after(*self.request("POST", "/index"))

    def test_main_index_stays_synchronous_with_409_and_400(self):
        with patch.object(Indexer, "scan", side_effect=IndexBusyError("index already running")):
            status, body, _ = self.request("POST", "/index")
        self.assertEqual((status, body["error"]), (409, "index already running"))
        with patch.object(Indexer, "scan", side_effect=ValueError("bad input")):
            status, body, _ = self.request("POST", "/index")
        self.assertEqual((status, body["error"]), (400, "bad input"))

    def test_unified_search_database_error_returns_503_with_retry_after(self):
        for error in (
            sqlite3.OperationalError("database is locked"),
            sqlite3.DatabaseError("database disk image is malformed"),
        ):
            with patch.object(server, "unified_search_with_coverage", side_effect=error):
                self.assert_retry_after(*self.request("GET", "/unified/search?q=anything"))


if __name__ == "__main__":
    unittest.main()
