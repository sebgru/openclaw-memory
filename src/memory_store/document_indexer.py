import fcntl
import fnmatch
import hashlib
import logging
import os
import sqlite3
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from .chunker import CHUNKER_VERSION, chunk_markdown
from .doc_metadata import (
    DEFAULT_FRONTMATTER_DATE_KEYS,
    METADATA_VERSION,
    context_header,
    extract_document_metadata,
    ocr_quality,
)
from .indexer import IndexBusyError
from .pending import (
    EMBEDDER_OK,
    ScanEmbedder,
    backfill_pending,
    embedding_fields,
    finish_stats,
)

logger = logging.getLogger("memory_store.documents")


def _lock_wait_seconds():
    try:
        return max(0.0, float(os.getenv("DOCUMENTS_INDEX_LOCK_TIMEOUT_SECONDS", "0")))
    except ValueError:
        return 0.0


@dataclass
class DocumentScanStats:
    added: int = 0
    changed: int = 0
    removed: int = 0
    unchanged: int = 0
    errors: int = 0
    pending: int = 0
    # Embedding outcome; ``pending`` above counts files, these count chunks. Only reported
    # when degraded or backfilling (see pending.py).
    embedder: str = EMBEDDER_OK
    pending_embeddings: int = 0
    backfilled: int = 0

    def as_dict(self):
        data = asdict(self)
        for key in ("embedder", "pending_embeddings", "backfilled"):
            del data[key]
        return {**data, **embedding_fields(self)}


class DocumentIndexer:
    """Incremental, failure-isolated indexer for converted Markdown documents."""

    def __init__(
        self,
        root,
        store,
        vector_store=None,
        embed=None,
        chunk_size=1600,
        include_patterns=("**/*.md",),
        exclude_patterns=(),
        read_only=False,
        context_header=False,
        frontmatter_date_keys=DEFAULT_FRONTMATTER_DATE_KEYS,
    ):
        """``read_only`` skips schema creation so status/errors perform no DDL or writes.

        ``context_header`` (default off) prepends ``title | date | category`` to the text
        that is embedded and full-text indexed; stored chunk text and chunk ids are never
        changed by it, so enabling it only changes ranking inputs after a re-index.
        """
        self.root = Path(root)
        self.store = store
        self.vector_store = vector_store
        self.embed = embed
        self.chunk_size = chunk_size
        self.include_patterns = tuple(include_patterns)
        self.exclude_patterns = tuple(exclude_patterns)
        db_path = getattr(store, "database_path", None)
        if db_path is None:  # compatibility with store-like test doubles
            db_path = store.db.execute("PRAGMA database_list").fetchone()[2]
        self.lock_path = db_path + ".lock" if db_path else str(self.root / ".documents.lock")
        self.read_only = read_only
        self.context_header = bool(context_header)
        self.frontmatter_date_keys = tuple(
            key.strip().lower() for key in frontmatter_date_keys if key.strip()
        )
        if not read_only:
            self._init_state()

    def _init_state(self):
        with self.store.write_lock:
            self.store.db.execute("""
            CREATE TABLE IF NOT EXISTS document_file_state(
              path TEXT PRIMARY KEY,
              digest TEXT,
              size INTEGER,
              mtime_ns INTEGER,
              status TEXT NOT NULL,
              error TEXT,
              last_attempt_at TEXT NOT NULL,
              last_success_at TEXT
            )
            """)
            self.store.db.execute(
                "CREATE TABLE IF NOT EXISTS document_index_profile("
                "path TEXT PRIMARY KEY, profile TEXT NOT NULL)"
            )
            self.store.db.commit()

    @property
    def profile(self):
        """How files are indexed (metadata and chunker versions, header flag, ordered date keys).

        ``reindex`` redoes files recorded under another profile.
        """
        keys = hashlib.sha256("\0".join(self.frontmatter_date_keys).encode()).hexdigest()[:12]
        return (
            f"meta{METADATA_VERSION}|chunker{CHUNKER_VERSION}"
            f"|header={int(self.context_header)}|datekeys={keys}"
        )

    def _profiles(self):
        return dict(self.store.db.execute("SELECT path, profile FROM document_index_profile"))

    def _record_profile(self, path):
        with self.store.write_lock:
            self.store.db.execute(
                "INSERT OR REPLACE INTO document_index_profile VALUES (?,?)", (path, self.profile)
            )
            self.store.db.commit()

    def _state(
        self,
        path,
        *,
        digest=None,
        size=None,
        mtime_ns=None,
        status,
        error=None,
        success=False,
    ):
        now = datetime.now(UTC).isoformat()
        with self.store.write_lock:
            previous = self.store.db.execute(
                "SELECT last_success_at FROM document_file_state WHERE path=?", (path,)
            ).fetchone()
            last_success = now if success else (previous[0] if previous else None)
            self.store.db.execute(
                "INSERT OR REPLACE INTO document_file_state VALUES (?,?,?,?,?,?,?,?)",
                (path, digest, size, mtime_ns, status, error, now, last_success),
            )
            self.store.db.commit()

    def _successful_state(self, path):
        return self.store.db.execute(
            "SELECT digest, size, mtime_ns FROM document_file_state WHERE path=? AND status='ok'",
            (path,),
        ).fetchone()

    def _stable_read(self, path):
        for _ in range(3):
            before = path.stat()
            content = path.read_text(encoding="utf-8")
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
                return content, after
        raise OSError("file changed while being read")

    def _paths(self):
        return sorted(
            {
                path
                for pattern in self.include_patterns
                for path in self.root.glob(pattern)
                if path.suffix.lower() == ".md"
                and path.is_file()
                and not path.is_symlink()
                and not any(
                    fnmatch.fnmatch(path.relative_to(self.root).as_posix(), excluded)
                    for excluded in self.exclude_patterns
                )
            }
        )

    def scan(self, max_files=250, reindex=False):
        """Index new/changed files; ``reindex`` also redoes files indexed under another profile.

        Without ``reindex`` the behaviour is unchanged: files whose content digest is
        unchanged are skipped, so deploying a newer version never forces a re-index.
        """
        if not 1 <= max_files <= 10000:
            raise ValueError("max_files must be between 1 and 10000")
        with open(self.lock_path, "w") as lock:
            # Reject instead of queueing: a second request must not pile up
            # behind a long scan (bounded wait, default none).
            self._acquire_lock(lock)
            self.store.set_index_metadata("last_index_started_at", datetime.now(UTC).isoformat())
            self.store.set_index_metadata("last_index_error", "")
            if not self.root.is_dir():
                error = f"documents root does not exist: {self.root}"
                self.store.set_index_metadata("last_index_error", error)
                raise FileNotFoundError(error)
            result = self._scan(max_files, reindex)
        self.store.set_index_metadata("last_index_completed_at", datetime.now(UTC).isoformat())
        self.store.set_index_metadata(
            "last_index_error", "" if not result.errors else f"{result.errors} file errors"
        )
        return result

    @staticmethod
    def _acquire_lock(lock):
        deadline = time.monotonic() + _lock_wait_seconds()
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise IndexBusyError("document index already running") from None
                time.sleep(0.05)

    def _scan(self, max_files, reindex=False):
        stats = DocumentScanStats()
        embedder = ScanEmbedder(self.embed)
        discovered = {}
        failures = {}
        profiles = self._profiles() if reindex else {}
        for path in self._paths():
            rel = path.relative_to(self.root).as_posix()
            try:
                current = path.stat()
                previous = self._successful_state(rel)
                if (
                    previous
                    and previous[1] == current.st_size
                    and previous[2] == current.st_mtime_ns
                    and self.store.file_digest(rel) == previous[0]
                    and (not reindex or profiles.get(rel) == self.profile)
                ):
                    discovered[rel] = (None, previous[0], current)
                    continue
                content, stat = self._stable_read(path)
                digest = hashlib.sha256(content.encode()).hexdigest()
                discovered[rel] = (content, digest, stat)
            except (OSError, UnicodeError) as exc:
                failures[rel] = str(exc)

        existing = {row[0] for row in self.store.db.execute("SELECT path FROM files")}
        # Files whose last recorded attempt failed must be retried even when the
        # stored content digest is unchanged: a successful earlier index leaves
        # the path in ``files``, so a later transient failure would otherwise
        # pin ``document_file_state`` at ``status='error'`` forever and be
        # reported by ``/documents/status`` indefinitely.
        retry = {
            row[0]
            for row in self.store.db.execute(
                "SELECT path FROM document_file_state WHERE status != 'ok'"
            )
        }
        changes = [
            rel
            for rel, (_, digest, _) in discovered.items()
            if rel in retry
            or self.store.file_digest(rel) != digest
            or (reindex and profiles.get(rel) != self.profile)
        ]
        removals = sorted(existing - set(discovered) - set(failures))
        # Unreachable state rows: a path that is neither on disk (present in
        # ``discovered`` or ``failures``) nor tracked in the content index. This
        # happens when a file fails before it is ever indexed and is later
        # deleted or renamed. The removal branch only walks ``files``, so such a
        # row would survive every successful scan and keep
        # ``/documents/status`` reporting ``files_with_errors > 0`` forever.
        stale_state = [
            row[0]
            for row in self.store.db.execute("SELECT path FROM document_file_state")
            if row[0] not in discovered and row[0] not in failures and row[0] not in existing
        ]
        if stale_state:
            with self.store.write_lock, self.store.db:
                for rel in stale_state:
                    self.store.db.execute("DELETE FROM document_file_state WHERE path=?", (rel,))
        stats.unchanged = len(discovered) - len(changes)
        actions = [("upsert", rel) for rel in sorted(changes)] + [
            ("remove", rel) for rel in removals
        ]
        stats.pending = max(0, len(actions) - max_files)

        for rel, error in failures.items():
            self._state(rel, status="error", error=error)
            stats.errors += 1

        for action, rel in actions[:max_files]:
            try:
                if action == "remove":
                    if self.vector_store:
                        self.vector_store.delete_file(rel)
                    self.store.delete_file(rel)
                    with self.store.write_lock:
                        self.store.db.execute(
                            "DELETE FROM document_file_state WHERE path=?", (rel,)
                        )
                        self.store.db.execute(
                            "DELETE FROM document_index_profile WHERE path=?", (rel,)
                        )
                        self.store.db.commit()
                    stats.removed += 1
                    continue
                content, digest, stat = discovered[rel]
                if content is None:  # pragma: no cover - unchanged rows are not actions
                    continue
                old_digest = self.store.file_digest(rel)
                old_ids = self.store.chunk_ids(rel)
                chunks = []
                chunk_metadata = {}
                meta = extract_document_metadata(content, rel, self.frontmatter_date_keys)
                header = context_header(meta) if self.context_header else ""
                for number, chunk in enumerate(chunk_markdown(content, self.chunk_size)):
                    chunk_id = hashlib.sha256(f"{rel}\0{number}\0{chunk.text}".encode()).hexdigest()
                    embed_text = f"{chunk.heading} {chunk.text}"
                    # ``None`` when the embedder is unavailable: stored as a pending chunk.
                    vector = embedder(f"{header}\n{embed_text}" if header else embed_text)
                    chunks.append((chunk_id, chunk.heading, chunk.text, chunk.start_line, vector))
                    chunk_metadata[chunk_id] = {
                        "doc_date": meta.doc_date,
                        "category": meta.category,
                        "ocr_quality": ocr_quality(chunk.text),
                        "language": meta.language,
                        "header": header,
                    }
                if self.vector_store:
                    records = [
                        (cid, rel, heading, body, line, vector)
                        for cid, heading, body, line, vector in chunks
                        if vector is not None
                    ]
                    self.vector_store.upsert_precomputed(records)
                try:
                    self.store.upsert_file_precomputed(rel, digest, chunks, chunk_metadata)
                except Exception:
                    if self.vector_store:
                        self.vector_store.delete_ids(
                            [row[0] for row in chunks if row[0] not in set(old_ids)]
                        )
                    raise
                if self.vector_store:
                    new_ids = {row[0] for row in chunks}
                    self.vector_store.delete_ids([item for item in old_ids if item not in new_ids])
                self._state(
                    rel,
                    digest=digest,
                    size=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                    status="ok",
                    success=True,
                )
                self._record_profile(rel)
                if old_digest is None:
                    stats.added += 1
                else:
                    stats.changed += 1
            except Exception as exc:
                logger.warning("document indexing failed for %s: %s", rel, exc)
                content_info = discovered.get(rel)
                self._state(
                    rel,
                    digest=content_info[1] if content_info else None,
                    size=content_info[2].st_size if content_info else None,
                    mtime_ns=content_info[2].st_mtime_ns if content_info else None,
                    status="error",
                    error=str(exc),
                )
                stats.errors += 1
        backfilled = backfill_pending(self.store, embedder, self._publish_backfill)
        finish_stats(stats, self.store, embedder, backfilled)
        return stats

    def _publish_backfill(self, rows):
        if self.vector_store:
            self.vector_store.upsert_precomputed(rows)

    def errors(self, limit=100):
        """Return structured details for files that failed indexing.

        Exposes the exact relative paths, sanitized error class and message,
        attempt timestamps, and current status.  Error text is truncated and
        stripped of absolute path prefixes to avoid leaking filesystem layout.
        """
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        if self.read_only:
            with self.store._read_connection() as db:
                rows = self._error_rows(db, limit)
        else:
            rows = self._error_rows(self.store.db, limit)
        return [self._sanitize_error_row(row) for row in rows]

    @staticmethod
    def _error_rows(db, limit):
        try:
            return db.execute(
                "SELECT path, error, last_attempt_at, last_success_at, status "
                "FROM document_file_state WHERE status='error' "
                "ORDER BY last_attempt_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):
                return []  # state table is created lazily by the first index run
            raise

    @staticmethod
    def _sanitize_error_row(row):
        path, error, last_attempt_at, last_success_at, status = row
        error_class = "UnknownError"
        error_message = error or ""
        # Extract exception class name when the stored error looks like
        # "ClassName: message" (the format used by str(exc) for most stdlib
        # and built-in exceptions).
        if error and ": " in error:
            head, _, tail = error.partition(": ")
            if head.isidentifier():
                error_class = head
                error_message = tail
        elif error:
            error_message = error
        # Strip any residual absolute paths from the message to avoid
        # leaking host filesystem layout.
        error_message = DocumentIndexer._strip_absolute_paths(error_message)
        # Truncate to a safe bound so a pathological message cannot bloat
        # the diagnostic payload.
        error_message = error_message[:1000]
        return {
            "path": path,
            "status": status,
            "error_class": error_class,
            "error_message": error_message,
            "last_attempt_at": last_attempt_at,
            "last_success_at": last_success_at,
        }

    @staticmethod
    def _strip_absolute_paths(text):
        import re

        return re.sub(r"/[A-Za-z0-9_./ -]+", "<path>", text)

    def status(self, quick=False):
        if self.read_only:
            with self.store._read_connection() as db:
                result = self.store.status(db, include_fts_diagnostics=not quick, quick=quick)
        else:
            result = self.store.status(include_fts_diagnostics=not quick, quick=quick)
        error_rows = self.errors()
        result["files_with_errors"] = len(error_rows)
        result["errors"] = error_rows
        result["pending_hint"] = "run another bounded index batch until pending is zero"
        return result
