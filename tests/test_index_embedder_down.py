"""Indexing with a configured-but-down embedder must never store hash vectors.

Failed chunks keep their FTS rows, get a NULL vector plus a ``pending_embeddings`` row,
and are embedded by the next index run once the embedder is back.
"""

import json
import sys
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.error import URLError

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from memory_store import pending, server
from memory_store.document_indexer import DocumentIndexer
from memory_store.embeddings import EmbedderUnavailable, EmbeddingClient, hash_embedding
from memory_store.indexer import Indexer
from memory_store.sqlite_store import SQLiteStore

SECRET = "secret-host.internal/token-123"
DIM = 8
REAL = [1.0] + [0.0] * (DIM - 1)


class Endpoint:
    """Stand-in for the remote embedder: toggle ``up``; records calls and texts."""

    def __init__(self):
        self.up = False
        self.fail_first = 0
        self.calls = 0
        self.texts = []

    def __call__(self, text):
        self.calls += 1
        if self.fail_first:
            self.fail_first -= 1
            raise URLError(f"connection refused to {SECRET}")
        if not self.up:
            raise URLError(f"connection refused to {SECRET}")
        self.texts.append(text)
        return list(REAL)


@pytest.fixture
def endpoint():
    return Endpoint()


@pytest.fixture
def client(endpoint, monkeypatch):
    """Real EmbeddingClient with a URL, wired to the fake endpoint (no sleeping)."""
    embedder = EmbeddingClient(f"http://{SECRET}", dimensions=DIM, timeout=1)
    embedder.RETRY_BACKOFF = 0
    monkeypatch.setattr(embedder, "_fetch", endpoint)
    return embedder


class Vectors:
    """Vector store recording every upsert; supports both upsert flavours."""

    def __init__(self):
        self.points = {}
        self.fail = False

    def upsert(self, records, embed):
        if self.fail:
            raise OSError(f"qdrant down at {SECRET}")
        for cid, _path, heading, body, _line in records:
            self.points[cid] = embed(f"{heading} {body}")

    def upsert_precomputed(self, records):
        if self.fail:
            raise OSError(f"qdrant down at {SECRET}")
        for row in records:
            self.points[row[0]] = row[5]

    def delete_file(self, path):
        pass

    def delete_ids(self, ids):
        pass


@pytest.fixture
def root(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# Alpha\nthe zebra crossing\n\n# Beta\nsecond zebra section")
    (docs / "b.md").write_text("# Gamma\nanother zebra file")
    return docs


@pytest.fixture
def store(tmp_path):
    selected = SQLiteStore(str(tmp_path / "memory.db"), DIM)
    yield selected
    selected.close()


def null_vectors(store):
    return store.db.execute("SELECT count(*) FROM chunks WHERE vector IS NULL").fetchone()[0]


def hash_vectors(store):
    """Number of stored vectors that equal the hash embedding of their text."""
    found = 0
    for cid, heading, body in store.db.execute("SELECT id, heading, body FROM chunks"):
        vec = store.vector(cid)
        if vec is not None and vec == pytest.approx(hash_embedding(f"{heading} {body}", DIM)):
            found += 1
    return found


# --- ScanEmbedder ----------------------------------------------------------------------


def test_scan_embedder_stays_down_after_first_failure():
    calls = []

    def embed(text):
        calls.append(text)
        raise EmbedderUnavailable("down")

    wrapped = pending.ScanEmbedder(embed)
    assert wrapped("a") is None and wrapped.down
    assert wrapped("b") is None
    assert calls == ["a"]


def test_scan_embedder_passes_vectors_and_other_errors_through():
    wrapped = pending.ScanEmbedder(lambda text: [1.0])
    assert wrapped("a") == [1.0] and not wrapped.down

    def broken(text):
        raise RuntimeError("bug")

    with pytest.raises(RuntimeError):
        pending.ScanEmbedder(broken)("a")


# --- retry success ---------------------------------------------------------------------


def test_transient_failure_is_retried_and_nothing_is_pending(root, store, client, endpoint):
    endpoint.up = True
    endpoint.fail_first = 2  # first chunk fails twice, third bounded attempt succeeds
    vectors = Vectors()
    stats = Indexer(root, store, vector_store=vectors, embed=client.embed).scan()
    assert stats.as_dict() == {"added": 2, "changed": 0, "removed": 0, "unchanged": 0}
    assert null_vectors(store) == 0 and store.pending_count() == 0
    assert len(vectors.points) == 3 and all(v == REAL for v in vectors.points.values())
    assert store.status()["embedding"] == {"pending": 0}
    assert store.index_metadata()["embedder_state"] == "ok"


# --- retry exhaustion ------------------------------------------------------------------


def test_exhaustion_writes_no_hash_vectors_and_records_pending(root, store, client, endpoint):
    vectors = Vectors()
    stats = Indexer(root, store, vector_store=vectors, embed=client.embed).scan()
    chunks = store.db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    assert chunks == 3
    # nothing hash-derived anywhere: SQLite vectors are NULL, the vector store is empty
    assert null_vectors(store) == chunks and hash_vectors(store) == 0
    assert vectors.points == {}
    assert store.pending_count() == chunks
    # one bounded retry cycle (3 attempts), then the rest of the run skips the endpoint
    assert endpoint.calls == client.MAX_RETRIES
    # lexical search still works over the un-embedded chunks
    assert {r["path"] for r in store.search("zebra", 10)} == {"a.md", "b.md"}
    # fixed tokens only, never exception text
    assert stats.as_dict() == {
        "added": 2,
        "changed": 0,
        "removed": 0,
        "unchanged": 0,
        "embedder": "embedder_unavailable",
        "pending_embeddings": 3,
        "backfilled": 0,
    }
    assert SECRET not in json.dumps(stats.as_dict())
    status = store.status()
    assert status["embedding"] == {"pending": 3}
    assert status["index"]["embedder_state"] == "embedder_unavailable"
    assert SECRET not in json.dumps(status)
    assert store.vector(store.chunk_ids("b.md")[0]) is None
    assert store.vector("missing") is None


def test_partial_failure_keeps_embedded_chunks(root, store, client, endpoint):
    endpoint.up = True
    original = endpoint.__call__
    state = {"n": 0}

    def flaky(text):
        state["n"] += 1
        if state["n"] > 1:
            endpoint.up = False
        return original(text)

    client._fetch = flaky
    vectors = Vectors()
    Indexer(root, store, vector_store=vectors, embed=client.embed).scan()
    assert store.pending_count() == 2 and null_vectors(store) == 2
    assert list(vectors.points.values()) == [REAL]


def test_rewriting_or_deleting_a_file_clears_its_pending_rows(root, store, client, endpoint):
    indexer = Indexer(root, store, embed=client.embed)
    indexer.scan()
    assert store.pending_count() == 3
    (root / "b.md").unlink()
    stats = indexer.scan()
    assert stats.removed == 1 and store.pending_count() == 2
    (root / "a.md").write_text("# Alpha\nchanged zebra")
    indexer.scan()
    assert store.pending_count() == 1  # a.md is now a single chunk


# --- next run with the embedder back ---------------------------------------------------


def test_next_run_embeds_pending_chunks(root, store, client, endpoint):
    vectors = Vectors()
    indexer = Indexer(root, store, vector_store=vectors, embed=client.embed)
    indexer.scan()
    assert store.pending_count() == 3
    endpoint.up = True
    stats = indexer.scan()  # files are unchanged; only the backfill runs
    assert stats.unchanged == 2 and stats.added == 0
    assert stats.as_dict()["embedder"] == "ok"
    assert stats.as_dict()["pending_embeddings"] == 0
    assert stats.as_dict()["backfilled"] == 3
    assert store.pending_count() == 0 and null_vectors(store) == 0
    assert store.vector(store.chunk_ids("a.md")[0]) == REAL
    assert len(vectors.points) == 3 and all(v == REAL for v in vectors.points.values())
    assert store.index_metadata()["embedder_state"] == "ok"
    # a further run is quiet again
    assert "embedder" not in indexer.scan().as_dict()


def test_backfill_is_bounded_per_run(root, store, client, endpoint, monkeypatch):
    indexer = Indexer(root, store, embed=client.embed)
    indexer.scan()
    endpoint.up = True
    monkeypatch.setattr(pending, "BACKFILL_BATCH", 2)
    first = indexer.scan().as_dict()
    assert (first["backfilled"], first["pending_embeddings"]) == (2, 1)
    assert indexer.scan().as_dict()["backfilled"] == 1
    assert store.pending_count() == 0


def test_backfill_while_embedder_still_down_stays_pending(root, store, client, endpoint):
    indexer = Indexer(root, store, embed=client.embed)
    indexer.scan()
    calls = endpoint.calls
    stats = indexer.scan().as_dict()
    assert stats["embedder"] == "embedder_unavailable" and stats["pending_embeddings"] == 3
    assert endpoint.calls == calls + client.MAX_RETRIES  # one cycle, not one per chunk


def test_vector_store_failure_during_backfill_keeps_chunks_pending(root, store, client, endpoint):
    vectors = Vectors()
    indexer = Indexer(root, store, vector_store=vectors, embed=client.embed)
    indexer.scan()
    endpoint.up = True
    vectors.fail = True
    with pytest.raises(OSError):
        indexer.scan()
    assert store.pending_count() == 3 and null_vectors(store) == 3
    vectors.fail = False
    assert indexer.scan().as_dict()["backfilled"] == 3


def test_backfill_without_vector_store(root, store, client, endpoint):
    indexer = Indexer(root, store, embed=client.embed)
    indexer.scan()
    endpoint.up = True
    assert indexer.scan().as_dict()["backfilled"] == 3


# --- offline mode is unchanged ---------------------------------------------------------


def test_offline_mode_still_uses_hash_vectors(root, store):
    stats = Indexer(root, store, embed=EmbeddingClient(None, dimensions=DIM).embed).scan()
    assert stats.as_dict() == {"added": 2, "changed": 0, "removed": 0, "unchanged": 0}
    assert store.pending_count() == 0 and null_vectors(store) == 0
    assert hash_vectors(store) == 3
    assert store.status()["embedding"] == {"pending": 0}
    assert store.index_metadata()["embedder_state"] == "ok"


def test_default_indexer_embedder_is_offline_hash(root, store):
    Indexer(root, store).scan()
    assert hash_vectors(store) == 3 and store.pending_count() == 0


# --- documents -------------------------------------------------------------------------


@pytest.fixture
def doc_store(tmp_path):
    selected = SQLiteStore(str(tmp_path / "documents.db"), DIM, doc_metadata=True)
    yield selected
    selected.close()


def test_documents_exhaustion_then_recovery(root, doc_store, client, endpoint):
    vectors = Vectors()
    indexer = DocumentIndexer(root, doc_store, vectors, client.embed, context_header=True)
    stats = indexer.scan().as_dict()
    assert stats["added"] == 2 and stats["errors"] == 0
    assert stats["embedder"] == "embedder_unavailable" and stats["pending_embeddings"] == 3
    assert null_vectors(doc_store) == 3 and vectors.points == {}
    assert hash_vectors(doc_store) == 0
    assert doc_store.search("zebra", 10)  # lexical lane keeps working
    status = indexer.status()
    assert status["embedding"] == {"pending": 3} and status["files_with_errors"] == 0
    stored = {row["text"] for row in doc_store.pending_embeddings(10)}
    endpoint.up = True
    again = indexer.scan().as_dict()
    assert again["backfilled"] == 3 and again["pending_embeddings"] == 0
    assert again["embedder"] == "ok"
    # the deferred text is exactly what a healthy run embeds (context header included)
    assert set(endpoint.texts) == stored
    assert len(vectors.points) == 3 and all(v == REAL for v in vectors.points.values())
    assert doc_store.pending_count() == 0 and null_vectors(doc_store) == 0


def test_documents_without_vector_store(root, doc_store, client, endpoint):
    indexer = DocumentIndexer(root, doc_store, None, client.embed)
    indexer.scan()
    endpoint.up = True
    assert indexer.scan().as_dict()["backfilled"] == 3


def test_documents_offline_mode_unchanged(root, doc_store):
    embed = EmbeddingClient(None, dimensions=DIM).embed
    stats = DocumentIndexer(root, doc_store, None, embed).scan()
    assert set(stats.as_dict()) == {
        "added",
        "changed",
        "removed",
        "unchanged",
        "errors",
        "pending",
    }
    assert doc_store.pending_count() == 0 and hash_vectors(doc_store) == 3


# --- HTTP surface ----------------------------------------------------------------------


@pytest.fixture
def http(root, store, client, monkeypatch):
    monkeypatch.setattr(server, "ROOT", root)
    monkeypatch.setattr(server, "store", store)
    monkeypatch.setattr(server, "vector_store", None)
    monkeypatch.setattr(server, "embedder", client)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def call(httpd, method, path, payload=None):
    conn = HTTPConnection(*httpd.server_address)
    conn.request(method, path, body=None if payload is None else json.dumps(payload))
    response = conn.getresponse()
    raw = response.read().decode()
    return response.status, json.loads(raw), raw


def test_index_endpoint_reports_degraded_state_with_fixed_tokens(http, endpoint):
    status, body, raw = call(http, "POST", "/index")
    assert status == 200
    assert body["embedder"] == "embedder_unavailable" and body["pending_embeddings"] == 3
    assert SECRET not in raw
    status, body, raw = call(http, "GET", "/status")
    assert body["embedding"] == {"pending": 3} and SECRET not in raw
    endpoint.up = True
    status, body, _ = call(http, "POST", "/index")
    assert (body["embedder"], body["pending_embeddings"], body["backfilled"]) == ("ok", 0, 3)


def test_reconcile_with_embedder_down_is_503_without_exception_text(http, monkeypatch):
    class Reconciling:
        def reconcile_missing(self, selected, embed, limit):
            embed("x")

    monkeypatch.setattr(server, "vector_store", Reconciling())
    status, body, raw = call(http, "POST", "/reconcile", {"confirm": True})
    assert status == 503 and body == {"error": "embedder_unavailable"}
    assert SECRET not in raw


def test_background_archive_reindex_with_embedder_down_stays_pending(
    http, root, tmp_path, endpoint, monkeypatch
):
    """The 202 background path runs the same Indexer: no hash vectors, chunks pending."""
    archive = SQLiteStore(str(tmp_path / "archive.db"), DIM)
    vectors = Vectors()
    monkeypatch.setattr(server, "ARCHIVE_ROOT", str(root))
    monkeypatch.setattr(server, "archive_store", archive)
    monkeypatch.setattr(server, "archive_vector_store", vectors)
    monkeypatch.setattr(server, "archive_jobs", server.ReindexJobs())
    try:
        status, body, raw = call(http, "POST", "/archive/index")
        assert status == 202 and body["status"] == "running"
        job = server.archive_jobs.wait()
        assert job["status"] == "succeeded"
        counts = job["counts"]
        assert counts["added"] == 2
        assert counts["embedder"] == "embedder_unavailable"
        assert counts["pending_embeddings"] == 3 and counts["backfilled"] == 0
        # nothing hash-derived in SQLite or the vector store
        assert null_vectors(archive) == 3 and hash_vectors(archive) == 0
        assert vectors.points == {}
        assert archive.pending_count() == 3
        # status reports the degraded state and the finished job without leaking text
        status, body, raw = call(http, "GET", "/archive/status")
        assert status == 200 and SECRET not in raw
        assert body["embedding"] == {"pending": 3}
        assert body["reindex"]["status"] == "succeeded"
        assert body["reindex"]["counts"]["embedder"] == "embedder_unavailable"
        # once the embedder is back, the next background run backfills the pending chunks
        endpoint.up = True
        status, _, _ = call(http, "POST", "/archive/index")
        assert status == 202
        job = server.archive_jobs.wait()
        assert job["status"] == "succeeded"
        assert (job["counts"]["embedder"], job["counts"]["backfilled"]) == ("ok", 3)
        assert archive.pending_count() == 0 and null_vectors(archive) == 0
        assert len(vectors.points) == 3
    finally:
        archive.close()


# --- mail vector publication -----------------------------------------------------------


def test_mail_publish_with_embedder_down_leaves_qdrant_and_queue_untouched(tmp_path, client, store):
    from memory_store import mail_index

    mail_index._prepare_vector_queue(store)
    store.upsert_file_precomputed("m.md", "d", [("c1", "H", "body", 1, None)])
    calls = []

    class MailVectors:
        def ensure_collection(self):
            calls.append("ensure")

        def delete_file(self, path):
            calls.append("delete")

        def upsert(self, records, embed):
            calls.append(("upsert", embed("H body")))

    with pytest.raises(EmbedderUnavailable):
        mail_index._publish_vectors(store, MailVectors(), client.embed)
    assert calls == []  # old points were not deleted
    assert store.db.execute("SELECT count(*) FROM mail_vector_pending").fetchone()[0] == 1
    client._fetch = lambda text: list(REAL)
    mail_index._publish_vectors(store, MailVectors(), client.embed)
    assert calls == ["ensure", "delete", ("upsert", REAL)]
    assert store.db.execute("SELECT count(*) FROM mail_vector_pending").fetchone()[0] == 0
