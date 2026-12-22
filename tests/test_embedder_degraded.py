"""Embedder failures must degrade search to lexical-only and say so.

Before this, a configured-but-unreachable embedder silently fell back to hash vectors
that were then ranked against real embeddings, and no ``degraded`` flag was set.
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

from memory_store import server
from memory_store.embeddings import EmbedderUnavailable, EmbeddingClient, hash_embedding
from memory_store.indexer import Indexer
from memory_store.sqlite_store import SQLiteStore

SECRET = "secret-host.internal/token-123"


class FakeStore:
    def __init__(self, name):
        self.name = name

    def search(self, query, limit):
        return [{"id": self.name, "text": "fact", "path": f"{self.name}.md", "score": 1.0}]


class RecordingVectors:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def search(self, vector, limit):
        self.calls.append(vector)
        if self.fail:
            raise RuntimeError(f"qdrant down at {SECRET}")
        return []


@pytest.fixture
def http_server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def get(httpd, path):
    conn = HTTPConnection(*httpd.server_address)
    conn.request("GET", path)
    response = conn.getresponse()
    body = response.read()
    return response.status, json.loads(body), body.decode()


@pytest.fixture
def dead_embedder(monkeypatch):
    """The real EmbeddingClient pointed at an endpoint that always fails."""
    client = EmbeddingClient(f"http://{SECRET}", dimensions=server.DIM, timeout=1)
    client.RETRY_BACKOFF = 0

    def refuse(request, timeout):
        raise URLError(f"connection refused to {SECRET}")

    monkeypatch.setattr("memory_store.embeddings.urlopen", refuse)
    monkeypatch.setattr(server, "embedder", client)
    return client


@pytest.fixture
def stores(monkeypatch):
    fakes = {n: FakeStore(n) for n in ("main", "archive", "documents")}
    vectors = {n: RecordingVectors() for n in fakes}
    monkeypatch.setattr(server, "store", fakes["main"])
    monkeypatch.setattr(server, "archive_store", fakes["archive"])
    monkeypatch.setattr(server, "documents_store", fakes["documents"])
    monkeypatch.setattr(server, "vector_store", vectors["main"])
    monkeypatch.setattr(server, "archive_vector_store", vectors["archive"])
    monkeypatch.setattr(server, "documents_vector_store", vectors["documents"])
    return vectors


# --- EmbeddingClient -------------------------------------------------------------


def test_embed_query_without_url_is_the_configured_hash_embedder():
    client = EmbeddingClient(None, dimensions=16)
    assert client.embed_query("hello") == hash_embedding("hello", 16)


def test_embed_query_raises_instead_of_returning_hash_vectors(dead_embedder):
    with pytest.raises(EmbedderUnavailable) as info:
        dead_embedder.embed_query("hello")
    assert SECRET not in str(info.value)


def test_embed_query_returns_the_remote_vector(monkeypatch):
    client = EmbeddingClient("http://embed", dimensions=4)
    monkeypatch.setattr(client, "_fetch", lambda text: [1, 0, 0, 0])
    assert client.embed_query("x") == [1, 0, 0, 0]


def test_embed_for_indexing_still_falls_back_to_hash(dead_embedder):
    assert dead_embedder.embed("hello") == hash_embedding("hello", server.DIM)


def test_embed_for_indexing_small_dimensions_use_simple_fallback(monkeypatch):
    client = EmbeddingClient("http://embed", dimensions=4)
    client.RETRY_BACKOFF = 0
    monkeypatch.setattr(client, "_fetch", lambda text: (_ for _ in ()).throw(OSError("down")))
    assert len(client.embed("hello")) == 4


# --- hybrid_search ---------------------------------------------------------------


def test_hybrid_search_drops_dense_lane_when_embedder_is_down(dead_embedder):
    vectors = RecordingVectors()
    rows = server.hybrid_search("fact", 3, FakeStore("main"), vectors)
    assert vectors.calls == []  # hash vectors never reach the vector backend
    assert [row["id"] for row in rows] == ["main"]
    assert rows[0]["semantic_similarity"] == 0
    assert server._search_state.lexical_fallback is True
    assert server._search_state.fallback_reason == "embedder_unavailable"


def test_hybrid_search_vector_backend_down_keeps_its_reason(monkeypatch):
    monkeypatch.setattr(server.embedder, "embed_query", lambda q: [0.0] * 8)
    server.hybrid_search("fact", 3, FakeStore("main"), RecordingVectors(fail=True))
    assert server._search_state.lexical_fallback is True
    assert server._search_state.fallback_reason == "vector_backend_unavailable"


def test_hybrid_search_healthy_embedder_is_not_degraded(monkeypatch):
    monkeypatch.setattr(server.embedder, "embed_query", lambda q: [0.0] * 8)
    vectors = RecordingVectors()
    server.hybrid_search("fact", 3, FakeStore("main"), vectors)
    assert vectors.calls == [[0.0] * 8]
    assert server._search_state.lexical_fallback is False
    assert server._search_state.fallback_reason is None


def test_hybrid_search_without_vector_store_is_not_an_embedder_problem(dead_embedder):
    server.hybrid_search("fact", 3, FakeStore("main"), None)
    assert server._search_state.lexical_fallback is False
    assert server._search_state.fallback_reason is None


# --- /unified/search -------------------------------------------------------------


def test_unified_search_reports_embedder_unavailable(http_server, dead_embedder, stores):
    status, payload, raw = get(http_server, "/unified/search?q=fact&scope=all")
    assert status == 200
    assert payload["results"]
    assert payload["degraded"] == {
        "main": "lexical_fallback",
        "archive": "lexical_fallback",
        "documents": "lexical_fallback",
    }
    assert payload["degraded_reasons"] == dict.fromkeys(payload["degraded"], "embedder_unavailable")
    assert payload["warnings"] == [
        f"{name}: semantic search unavailable (embedder unavailable), lexical (FTS) fallback used"
        for name in ("main", "archive", "documents")
    ]
    assert payload["coverage"] == dict.fromkeys(("main", "archive", "documents"), "searched")
    assert all(not v.calls for v in stores.values())
    assert SECRET not in raw and "refused" not in raw


def test_unified_search_vector_backend_down_reports_its_reason(http_server, monkeypatch, stores):
    monkeypatch.setattr(server.embedder, "embed_query", lambda q: [0.0] * 8)
    monkeypatch.setattr(server, "vector_store", RecordingVectors(fail=True))
    status, payload, raw = get(http_server, "/unified/search?q=fact&scope=all")
    assert status == 200
    assert payload["degraded"] == {"main": "lexical_fallback"}
    assert payload["degraded_reasons"] == {"main": "vector_backend_unavailable"}
    assert payload["warnings"] == ["main: semantic search unavailable, lexical (FTS) fallback used"]
    assert SECRET not in raw


def test_unified_search_healthy_has_no_degraded_fields(http_server, monkeypatch, stores):
    monkeypatch.setattr(server.embedder, "embed_query", lambda q: [0.0] * 8)
    status, payload, _ = get(http_server, "/unified/search?q=fact&scope=all")
    assert status == 200
    assert "degraded" not in payload and "degraded_reasons" not in payload
    assert "warnings" not in payload


def test_unified_search_stubbed_fallback_without_reason_is_vector_backend(
    http_server, monkeypatch, stores
):
    def stub(query, limit, selected_store=None, selected_vector_store=None):
        server._search_state.lexical_fallback = True
        return []

    monkeypatch.setattr(server, "hybrid_search", stub)
    _, payload, _ = get(http_server, "/unified/search?q=fact&scope=main")
    assert payload["degraded_reasons"] == {"main": "vector_backend_unavailable"}


def test_degraded_reasons_do_not_leak_between_requests(http_server, monkeypatch, stores):
    monkeypatch.setattr(server.embedder, "embed_query", lambda q: (_ for _ in ()).throw(OSError()))
    _, first, _ = get(http_server, "/unified/search?q=fact&scope=main")
    assert first["degraded_reasons"] == {"main": "embedder_unavailable"}
    monkeypatch.setattr(server.embedder, "embed_query", lambda q: [0.0] * 8)
    _, second, _ = get(http_server, "/unified/search?q=fact&scope=main")
    assert "degraded_reasons" not in second


# --- /search, /archive/search, /documents/search ---------------------------------


@pytest.mark.parametrize(
    ("path", "source"),
    [
        ("/search", "main"),
        ("/archive/search", "archive"),
        ("/documents/search", "documents"),
    ],
)
def test_plain_search_endpoints_report_embedder_unavailable(
    http_server, dead_embedder, stores, path, source
):
    status, payload, raw = get(http_server, f"{path}?q=fact")
    assert status == 200
    assert payload["results"]
    assert payload["degraded"] == {source: "lexical_fallback"}
    assert payload["degraded_reasons"] == {source: "embedder_unavailable"}
    assert payload["warnings"] == [
        f"{source}: semantic search unavailable (embedder unavailable), lexical (FTS) fallback used"
    ]
    assert stores[source].calls == []
    assert SECRET not in raw


def test_plain_search_vector_backend_down_reports_its_reason(http_server, monkeypatch, stores):
    monkeypatch.setattr(server.embedder, "embed_query", lambda q: [0.0] * 8)
    monkeypatch.setattr(server, "vector_store", RecordingVectors(fail=True))
    _, payload, raw = get(http_server, "/search?q=fact")
    assert payload["degraded"] == {"main": "lexical_fallback"}
    assert payload["degraded_reasons"] == {"main": "vector_backend_unavailable"}
    assert SECRET not in raw


def test_plain_search_healthy_payload_is_unchanged(http_server, monkeypatch, stores):
    monkeypatch.setattr(server.embedder, "embed_query", lambda q: [0.0] * 8)
    _, payload, _ = get(http_server, "/search?q=fact")
    assert list(payload) == ["results"]


# --- mail scope ------------------------------------------------------------------


@pytest.fixture
def mail(tmp_path, monkeypatch):
    root = tmp_path / "mail"
    root.mkdir()
    (root / "message.md").write_text("# Invoice\nSynthetic fact text")
    selected = SQLiteStore(str(tmp_path / "mail.sqlite"))
    Indexer(root, selected).scan()
    monkeypatch.setattr(server, "mail_store", selected)
    monkeypatch.setattr(server, "translate_mail_query", lambda q: None)
    return selected


def test_mail_scope_reports_embedder_unavailable(mail, dead_embedder, monkeypatch):
    monkeypatch.setattr(server, "mail_vector_store", RecordingVectors())
    _, warnings, coverage, degraded = server.unified_search_with_coverage("fact", 3, "mail")
    assert coverage["mail"] == "searched"
    assert degraded == {"mail": "lexical_fallback"}
    assert warnings == [
        "mail: semantic search unavailable (embedder unavailable), lexical (FTS) fallback used"
    ]
    assert server._search_state.degraded_reasons == {"mail": "embedder_unavailable"}


def test_mail_scope_without_vector_store_is_vector_backend_reason(mail, monkeypatch):
    monkeypatch.setattr(server, "mail_vector_store", None)
    _, warnings, _, degraded = server.unified_search_with_coverage("fact", 3, "mail")
    assert degraded == {"mail": "lexical_fallback"}
    assert warnings == ["mail: semantic search unavailable, lexical (FTS) fallback used"]
    assert server._search_state.degraded_reasons == {"mail": "vector_backend_unavailable"}


def test_mail_scope_healthy_has_no_reasons(mail, monkeypatch):
    monkeypatch.setattr(server, "mail_vector_store", RecordingVectors())
    monkeypatch.setattr(server.embedder, "embed_query", lambda q: [0.0] * 8)
    _, warnings, _, degraded = server.unified_search_with_coverage("fact", 3, "mail")
    assert degraded == {} and warnings == []
    assert server._search_state.degraded_reasons == {}


def test_mail_translated_pass_does_not_override_original_reason(mail, dead_embedder, monkeypatch):
    monkeypatch.setattr(server, "mail_vector_store", RecordingVectors())
    monkeypatch.setattr(server, "translate_mail_query", lambda q: "translated fact")
    _, _, _, degraded = server.unified_search_with_coverage("fact", 3, "mail")
    assert degraded == {"mail": "lexical_fallback"}
    assert server._search_state.degraded_reasons == {"mail": "embedder_unavailable"}
