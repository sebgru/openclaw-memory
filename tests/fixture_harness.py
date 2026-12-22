"""Scratch-service fixture harness for benchmark cases that need seeded state or injected faults.

Generic, data-free building blocks for retrieval benchmarks that cannot run against a live
deployment (destructive or runtime-only cases):

* ``ScratchService`` boots the real HTTP handler in-process on a private scratch directory.
  Every database path must live inside that directory; network backends (Qdrant, embedder,
  reranker) may only point at loopback hosts or the documented local rerank host, so a fixture
  run can never write to, or call a mutating endpoint of, a live service.
* ``seed_*`` helpers write synthetic files into a scratch store through the same chunker the
  indexers use. Fixtures only add data; they never alter ranking or scoring.
* ``ColdRerankStub``, ``FakeVectorStore`` and ``fail_source`` inject faults on the scratch
  service only.

Benchmark case definitions, answer keys and scoring stay outside this repository.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
LOCAL_RERANK_HOSTS = LOOPBACK | {"ollama-rerank"}
# Environment that would reach a live backend if inherited; always cleared first.
_CLEARED = (
    "QDRANT_URL",
    "EMBEDDING_URL",
    "MAIL_SQLITE_PATH",
    "MAIL_ACCESS_TOKEN",
    "NIMBLE_RERANK_URL",
    "ARCHIVE_ROOT",
    "DOCUMENTS_ROOT",
    "MEMORY_FACTS_ENABLED",
    "MEMORY_FACTS_SQLITE_PATH",
    "PERSONAL_FACT_NAMES",
    "PERSONAL_FACT_NAMES_FILE",
)


class ScratchViolation(RuntimeError):
    """A fixture tried to reach outside its scratch directory or onto a non-local host."""


def _inside(root: Path, path: str | Path) -> Path:
    resolved = Path(path).resolve()
    if root.resolve() not in resolved.parents:
        raise ScratchViolation(f"{path} is outside the scratch directory")
    return resolved


def _local_url(url: str, hosts) -> str:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host not in hosts:
        raise ScratchViolation(f"non-local host refused: {host}")
    return url


class ScratchService:
    """The real ``memory_store.server`` handler on scratch databases (one instance per process)."""

    def __init__(
        self,
        src: str | Path,
        scratch: str | Path,
        *,
        main_db: str,
        archive_db: str | None = None,
        documents_db: str | None = None,
        mail_db: str | None = None,
        mail_token: str = "scratch-mail-token",
        dimensions: int = 8,
        embedding_url: str | None = None,
        rerank_url: str | None = None,
        env: dict[str, str] | None = None,
    ):
        self.scratch = Path(scratch)
        self.scratch.mkdir(parents=True, exist_ok=True)
        # Restored by close(): the service module reads its configuration at import time.
        self._env_backup = dict(os.environ)
        self._modules_backup = {
            name: module
            for name, module in sys.modules.items()
            if name == "memory_store" or name.startswith("memory_store.")
        }
        for name in _CLEARED:
            os.environ.pop(name, None)
        values = {
            "SQLITE_PATH": str(_inside(self.scratch, main_db)),
            "DOCUMENT_ROOT": str(self.scratch / "root"),
            "EMBEDDING_DIMENSIONS": str(dimensions),
            "UNIFIED_FUSION_MODE": "rrf",
        }
        if archive_db:
            values |= {
                "ARCHIVE_ROOT": str(self.scratch / "archive-root"),
                "ARCHIVE_SQLITE_PATH": str(_inside(self.scratch, archive_db)),
            }
        if documents_db:
            values |= {
                "DOCUMENTS_ROOT": str(self.scratch / "documents-root"),
                "DOCUMENTS_SQLITE_PATH": str(_inside(self.scratch, documents_db)),
            }
        if mail_db:
            values |= {
                "MAIL_SQLITE_PATH": str(_inside(self.scratch, mail_db)),
                "MAIL_ACCESS_TOKEN": mail_token,
            }
        self.mail_token = mail_token
        if embedding_url:
            values["EMBEDDING_URL"] = _local_url(embedding_url, LOOPBACK)
        if rerank_url:
            values["NIMBLE_RERANK_URL"] = _local_url(rerank_url, LOCAL_RERANK_HOSTS)
        for key, value in (env or {}).items():
            if key in {"QDRANT_URL"}:
                _local_url(value, LOOPBACK)
            values[key] = value
        os.environ.update(values)
        src_path = str(Path(src))
        if src_path not in sys.path:
            sys.path.insert(0, src_path)
        for name in [
            m for m in sys.modules if m == "memory_store" or m.startswith("memory_store.")
        ]:
            del sys.modules[name]
        self.server = importlib.import_module("memory_store.server")
        self.nimble = importlib.import_module("memory_store.nimble")
        self.nimble._reset_state()
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), self.server.Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    @property
    def base(self) -> str:
        host, port = self.http.server_address
        return f"http://{host}:{port}"

    def stores(self) -> dict:
        s = self.server
        return {
            "main": s.store,
            "archive": s.archive_store,
            "documents": s.documents_store,
            "mail": s.mail_store,
        }

    def search(
        self,
        query,
        *,
        scope="all",
        limit=100,
        profile="tool",
        debug=True,
        timeout=30,
        audience=None,
    ):
        """GET /unified/search; returns ``(payload, latency_seconds)`` (payload has ``error``)."""
        params = {"q": query, "limit": limit, "scope": scope, "profile": profile}
        if audience is not None:
            params["audience"] = audience
        if debug:
            params["debug"] = "1"
        request = urllib.request.Request(
            self.base + "/unified/search?" + urllib.parse.urlencode(params),
            headers={"X-Mail-Access": self.mail_token} if scope == "mail" else {},
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response), time.monotonic() - started
        except Exception as exc:  # noqa: BLE001 - reported to the caller
            return {"error": repr(exc)}, time.monotonic() - started

    def close(self):
        self.http.shutdown()
        self.http.server_close()
        os.environ.clear()
        os.environ.update(self._env_backup)
        for name in [
            m for m in sys.modules if m == "memory_store" or m.startswith("memory_store.")
        ]:
            del sys.modules[name]
        sys.modules.update(self._modules_backup)


# ---------------------------------------------------------------- seeding (data only)


def _chunks(store, rel: str, content: str):
    from memory_store.chunker import chunk_markdown
    from memory_store.embeddings import hash_embedding

    out = []
    for number, chunk in enumerate(chunk_markdown(content, 1600)):
        chunk_id = hashlib.sha256(f"{rel}\0{number}\0{chunk.text}".encode()).hexdigest()
        vector = hash_embedding(f"{chunk.heading} {chunk.text}", store.dimensions)
        out.append((chunk_id, chunk.heading, chunk.text, chunk.start_line, vector))
    return out


def seed_markdown(store, rel: str, content: str) -> int:
    """Index one synthetic Markdown file into a main/archive/mail scratch store."""
    from memory_store.indexer import file_digest

    chunks = _chunks(store, rel, content)
    store.upsert_file_precomputed(rel, file_digest(content), chunks)
    return len(chunks)


def seed_document(store, rel: str, content: str) -> int:
    """Index one synthetic converted document (with ranking metadata) into a documents store."""
    from memory_store.doc_metadata import extract_document_metadata, ocr_quality

    meta = extract_document_metadata(content, rel, ("date",))
    chunks = _chunks(store, rel, content)
    metadata = {
        cid: {
            "doc_date": meta.doc_date,
            "category": meta.category,
            "ocr_quality": ocr_quality(text),
            "language": meta.language,
            "header": "",
        }
        for cid, _heading, text, _line, _vector in chunks
    }
    store.upsert_file_precomputed(
        rel, hashlib.sha256(content.encode()).hexdigest(), chunks, metadata
    )
    return len(chunks)


def seed_mail(store, rel: str, content: str, *, subject: str, sender: str, date: str) -> int:
    count = seed_markdown(store, rel, content)
    with store.db:
        store.db.execute(
            "CREATE TABLE IF NOT EXISTS mail_metadata("
            "path TEXT PRIMARY KEY, subject TEXT, sender TEXT, date TEXT)"
        )
        store.db.execute(
            "INSERT OR REPLACE INTO mail_metadata VALUES (?,?,?,?)", (rel, subject, sender, date)
        )
    return count


def session_markdown(key: str, turns: list[tuple[str, str, str]]) -> str:
    """Archive-format session transcript; ``turns`` = (role, 'YYYY-MM-DD HH:MM', text)."""
    body = "\n\n".join(f"### {role} — {stamp} UTC\n\n{text}" for role, stamp, text in turns)
    return (
        "# Archived OpenClaw session\n\n"
        f"- **Session key:** `{key}`\n- **Source:** `scratch-fixture`\n\n## Conversation\n\n{body}\n"
    )


# ---------------------------------------------------------------- fault injection


class FakeVectorStore:
    """A reachable but empty dense lane, so embedder faults can be tested in isolation."""

    def search(self, vector, limit=20):
        return []

    def delete_file(self, path):
        return None


class RaisingVectorStore(FakeVectorStore):
    def search(self, vector, limit=20):
        raise ConnectionError("vector backend unreachable")


def fail_source(store, exc: Exception | None = None):
    """Make one scratch store's searches fail (e.g. a source timeout); returns an undo callable."""
    originals = {name: getattr(store, name) for name in ("search", "search_exact", "search_fuzzy")}
    error = exc or TimeoutError("injected source timeout")

    def boom(*_args, **_kwargs):
        raise error

    for name in originals:
        setattr(store, name, boom)

    def undo():
        for name, original in originals.items():
            setattr(store, name, original)

    return undo


class ColdRerankStub:
    """Loopback stand-in for a rerank model that is unloaded: the first request blocks."""

    def __init__(self, cold_seconds: float = 20.0):
        self.cold_seconds = cold_seconds
        self.requests = 0
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                stub.requests += 1
                if stub.requests == 1:
                    time.sleep(stub.cold_seconds)
                body = json.dumps(
                    {
                        "answers": {
                            "relevance": {
                                "type": "choice",
                                "choice": "relevant",
                                "probabilities": {"relevant": 0.6, "not_relevant": 0.4},
                            }
                        }
                    }
                ).encode()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass

            def log_message(self, *_args):
                return

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.http.server_address[1]}"

    def close(self):
        self.http.shutdown()
        self.http.server_close()


def dead_loopback_url() -> str:
    """A loopback URL nothing listens on (connection refused)."""
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}"
