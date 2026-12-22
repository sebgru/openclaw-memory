import fcntl
import fnmatch
import hashlib
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from .chunker import CHUNKER_VERSION, chunk_markdown
from .embeddings import hash_embedding
from .pending import (
    EMBEDDER_OK,
    ScanEmbedder,
    backfill_pending,
    embedding_fields,
    finish_stats,
)

logger = logging.getLogger("memory_store.indexer")


class IndexBusyError(RuntimeError):
    """Another index run already holds the scan lock."""


@dataclass
class ScanStats:
    added: int = 0
    changed: int = 0
    removed: int = 0
    unchanged: int = 0
    # Embedding outcome; only reported when degraded or backfilling (see pending.py).
    embedder: str = EMBEDDER_OK
    pending_embeddings: int = 0
    backfilled: int = 0

    def as_dict(self):
        data = asdict(self)
        for key in ("embedder", "pending_embeddings", "backfilled"):
            del data[key]
        return {**data, **embedding_fields(self)}


def file_digest(content: str) -> str:
    """Stored digest of a file: its content plus the chunker version.

    A chunker change therefore re-chunks every file exactly once on the next scan.
    """
    return hashlib.sha256(f"chunker{CHUNKER_VERSION}\0{content}".encode()).hexdigest()


class Indexer:
    def __init__(
        self,
        root,
        store,
        chunk_size=1600,
        vector_store=None,
        embed=None,
        include_patterns=("**/*.md",),
        exclude_patterns=(),
    ):
        self.root, self.store, self.chunk_size, self.vector_store = (
            Path(root),
            store,
            chunk_size,
            vector_store,
        )
        self.include_patterns = tuple(include_patterns)
        self.exclude_patterns = tuple(exclude_patterns)
        self.embed = embed or (lambda text, dimensions=None: hash_embedding(text, store.dimensions))
        # Use the path cached by SQLiteStore: querying the shared connection here
        # would wait behind a running index transaction, so a second trigger
        # blocked for the whole write instead of failing fast with 409.
        db_path = getattr(store, "database_path", None)
        if db_path is None:  # compatibility with store-like test doubles
            db_path = store.db.execute("PRAGMA database_list").fetchone()[2]
        self.lock_path = db_path + ".lock" if db_path else str(self.root / ".index.lock")

    def busy(self):
        """True while another process or thread holds the scan lock."""
        with open(self.lock_path, "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False

    def scan(self):
        if not self.root.is_dir():
            error = f"document root does not exist: {self.root}"
            self.store.set_index_metadata("last_index_started_at", datetime.now(UTC).isoformat())
            self.store.set_index_metadata("last_index_error", error)
            raise FileNotFoundError(error)
        with open(self.lock_path, "w") as lock:
            # Fail fast instead of queueing: a periodic trigger arriving while a
            # long run is in progress must not stack another full pass behind it.
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise IndexBusyError("index already running") from None
            # Record the start only once the lock is held, so the timestamp
            # describes the running pass rather than the latest trigger.
            self.store.set_index_metadata("last_index_started_at", datetime.now(UTC).isoformat())
            self.store.set_index_metadata("last_index_error", "")
            try:
                result = self._scan()
                self.store.set_index_metadata(
                    "last_index_completed_at", datetime.now(UTC).isoformat()
                )
                return result
            except Exception as exc:
                self.store.set_index_metadata("last_index_error", str(exc))
                raise

    def _scan(self):
        stats, seen = ScanStats(), set()
        embedder = ScanEmbedder(self.embed)
        candidates = {
            path
            for pattern in self.include_patterns
            for path in self.root.glob(pattern)
            if path.suffix.lower() == ".md"
        }
        for path in sorted(candidates):
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(self.root).as_posix()
            if any(fnmatch.fnmatch(rel, pattern) for pattern in self.exclude_patterns):
                continue
            content = path.read_text(encoding="utf-8")
            seen.add(rel)
            digest, old = file_digest(content), self.store.file_digest(rel)
            if old == digest:
                stats.unchanged += 1
                logger.debug("unchanged: %s", rel)
                continue
            chunks = [
                (
                    hashlib.sha256(f"{rel}\0{n}\0{c.text}".encode()).hexdigest(),
                    c.heading,
                    c.text,
                    c.start_line,
                )
                for n, c in enumerate(chunk_markdown(content, self.chunk_size))
            ]
            # Embed once, outside any SQLite transaction: the write below then
            # only inserts precomputed rows, so readers (status/search) are not
            # locked out for the duration of remote embedding calls, and the
            # vector store reuses the same vectors instead of re-embedding.
            # A ``None`` vector (embedder unavailable after its bounded retries) is stored
            # as a pending chunk: FTS rows exist, no vector is written anywhere.
            vectors = {}
            for _cid, heading, body, _line in chunks:
                text = f"{heading} {body}"
                if text not in vectors:
                    vectors[text] = embedder(text)
            self.store.upsert_file_precomputed(
                rel,
                digest,
                [
                    (cid, heading, body, line, vectors[f"{heading} {body}"])
                    for cid, heading, body, line in chunks
                ],
            )
            if self.vector_store:
                if old:
                    self.vector_store.delete_file(rel)
                self.vector_store.upsert(
                    [
                        (cid, rel, heading, body, line)
                        for cid, heading, body, line in chunks
                        if vectors[f"{heading} {body}"] is not None
                    ],
                    lambda text, *_args, _vectors=vectors, **_kwargs: _vectors[text],
                )
            if old is None:
                stats.added += 1
                logger.info("added: %s (%d chunks)", rel, len(chunks))
            else:
                stats.changed += 1
                logger.info("changed: %s (%d chunks)", rel, len(chunks))
        for rel in [r[0] for r in self.store.db.execute("SELECT path FROM files")]:
            if rel not in seen:
                self.store.delete_file(rel)
                if self.vector_store:
                    self.vector_store.delete_file(rel)
                stats.removed += 1
                logger.info("removed: %s", rel)
        backfilled = backfill_pending(self.store, embedder, self._publish_backfill)
        finish_stats(stats, self.store, embedder, backfilled)
        return stats

    def _publish_backfill(self, rows):
        if self.vector_store:
            by_text = {f"{r[2]} {r[3]}": r[5] for r in rows}
            self.vector_store.upsert(
                [r[:5] for r in rows], lambda text, *_args, **_kwargs: by_text[text]
            )
