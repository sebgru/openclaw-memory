import json
import os
import re
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .crosslingual import STOPWORDS_DE, STOPWORDS_EN, fold
from .embeddings import hash_embedding

# Max ids per FTS ``DELETE ... WHERE id IN (...)``; stays below SQLite's
# host-parameter limit (999 on older builds).
FTS_DELETE_BATCH = 500


def _default_read_timeout() -> float:
    try:
        return max(0.0, float(os.getenv("SQLITE_READ_TIMEOUT_SECONDS", "2")))
    except ValueError:
        return 2.0


FUZZY_MAX_CANDIDATES = 20
FUZZY_MAX_TOKENS = 4
FUZZY_SCAN_LIMIT = 200

# Nullable per-chunk columns added to ``chunks`` for document ranking metadata.
DOC_METADATA_COLUMNS = (
    ("doc_date", "TEXT"),
    ("category", "TEXT"),
    ("ocr_quality", "REAL"),
    ("language", "TEXT"),
)


# Deliberately small, exact-word vocabulary: no stemming or recursive expansion.
_BILINGUAL_PAIRS = (
    ("rechnung", "invoice"),
    ("quittung", "receipt"),
    ("vertrag", "contract"),
    ("bestellung", "order"),
    ("erstattung", "refund"),
    ("termin", "appointment"),
    ("versicherung", "insurance"),
    ("garantie", "warranty"),
)
_BILINGUAL_TERMS = {word: other for a, b in _BILINGUAL_PAIRS for word, other in ((a, b), (b, a))}


def _hyphen_split_enabled():
    return os.getenv("LEXICAL_HYPHEN_SPLIT", "").strip().lower() in {"1", "true", "yes", "on"}


# Upper bound of terms in one OR full-text query; cost grows with every term.
LEXICAL_MAX_TERMS = 64
_LEXICAL_STOPWORDS = frozenset(fold(word) for word in STOPWORDS_DE | STOPWORDS_EN)
_EDGE_PUNCTUATION = re.compile(r"^\W+|\W+$")


def _bounded_terms(terms):
    """Drop repeated terms; trim further only for unusually long queries.

    Terms are compared casefolded without surrounding punctuation. Up to
    ``LEXICAL_MAX_TERMS`` distinct terms are all kept, stop words included, so
    ordinary questions keep their wording. Only above that are stop words
    dropped and the rest capped: terms with a digit win, then longer terms
    (usually the rarer ones), then earlier ones, in their original order.
    """
    unique: dict[str, str] = {}
    for term in terms:
        key = _EDGE_PUNCTUATION.sub("", term.casefold())
        if key:
            unique.setdefault(key, term)
    if len(unique) <= LEXICAL_MAX_TERMS:
        return list(unique.values())
    content = [(key, term) for key, term in unique.items() if fold(key) not in _LEXICAL_STOPWORDS]
    content = content or list(unique.items())
    ranked = sorted(
        range(len(content)),
        key=lambda i: (not any(c.isdigit() for c in content[i][0]), -len(content[i][0]), i),
    )
    return [content[i][1] for i in sorted(ranked[:LEXICAL_MAX_TERMS])]


def _lexical_terms(query, expand=False):
    """Build the bounded OR-query terms, with exact curated translations appended once.

    With ``LEXICAL_HYPHEN_SPLIT`` the parts (3+ characters) of hyphenated terms are
    appended as extra OR terms, so ``credit-data`` also matches ``credit`` or ``data``
    on their own instead of only the strict phrase. Query side only.
    """
    terms = [term.replace('"', "") for term in query.split() if term]
    if expand:
        seen = {term.casefold() for term in terms}
        for term in tuple(terms):
            translation = _BILINGUAL_TERMS.get(term.casefold())
            if translation and translation not in seen:
                terms.append(translation)
                seen.add(translation)
    if _hyphen_split_enabled():
        seen = {term.casefold() for term in terms}
        for term in tuple(terms):
            if "-" not in term:
                continue
            for part in re.split(r"-+", term.strip("?!.,;:")):
                if len(part) >= 3 and part.casefold() not in seen:
                    terms.append(part)
                    seen.add(part.casefold())
    return _bounded_terms(terms)


def _path_clause(paths):
    """SQL restriction to *paths*, bound as one JSON parameter (no variable limit)."""
    return " AND c.path IN (SELECT value FROM json_each(?))", json.dumps(list(paths))


def _fold(text):
    """Casefold and strip diacritics (ß -> ss) for typo comparison."""
    import unicodedata

    text = text.casefold().replace("ß", "ss")
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _is_typo_variant(token, word):
    """True when *word* is a one-edit typo of the already folded *token*.

    A word that only differs by folding (ß/ss, umlauts) also counts. The edit
    must be interior: one leading character and two trailing characters have to
    match, which rejects German inflections (Rechnung/Rechnungen, Projekt/
    Projekte, Termin/Termine, Strom/Stroms, kauft/kaufe) while accepting
    fussmatte/fyssmatte. Exact (raw) matches are lexical evidence, not typos.
    """
    if word.lower() == token:
        return False
    word = _fold(word)
    if word == token:
        return True
    if abs(len(word) - len(token)) > 1:
        return False
    prefix = 0
    limit = min(len(word), len(token))
    while prefix < limit and word[prefix] == token[prefix]:
        prefix += 1
    suffix = 0
    while suffix < limit - prefix and word[-1 - suffix] == token[-1 - suffix]:
        suffix += 1
    if prefix < 1 or suffix < 2:
        return False
    mid_w = word[prefix : len(word) - suffix]
    mid_t = token[prefix : len(token) - suffix]
    if len(mid_w) <= 1 and len(mid_t) <= 1:
        return True  # substitution, insertion or deletion
    return len(mid_w) == len(mid_t) == 2 and mid_w == mid_t[::-1]  # transposition


class SQLiteStore:
    def __init__(
        self,
        path: str | Path = ":memory:",
        dimensions: int = 128,
        read_timeout: float | None = None,
        enable_fuzzy: bool = True,
        doc_metadata: bool = False,
        bilingual_expansion: bool | None = None,
    ):
        """``doc_metadata`` adds the ranking-metadata columns to ``chunks`` (documents DB only)."""
        self.path = str(path)
        self.enable_fuzzy = enable_fuzzy
        self.doc_metadata = doc_metadata
        self.bilingual_expansion = (
            os.getenv("LEXICAL_BILINGUAL_EXPANSION", "").strip().lower()
            in {"1", "true", "yes", "on"}
            if bilingual_expansion is None
            else bilingual_expansion
        )
        # Upper bound on how long a search waits for a file lock held by a
        # long-running writer before failing fast with ``OperationalError``.
        self.read_timeout = _default_read_timeout() if read_timeout is None else read_timeout
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        # Cache the database filename while the store is being initialized.
        # Read-only document handlers must not query the shared connection just
        # to discover the lock-file path: that connection may be occupied by
        # a long-running index transaction.
        self.database_path = self.db.execute("PRAGMA database_list").fetchone()[2]
        self.dimensions = dimensions
        # Re-entrant lock guarding every write on this shared connection.
        # A multi-statement transaction (``upsert_file_precomputed``) must not
        # be overtaken by another writer committing the same connection, which
        # surfaced as ``cannot commit - no transaction is active``.
        self._write_lock = threading.RLock()
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, digest TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, path TEXT NOT NULL, heading TEXT, body TEXT NOT NULL, line INTEGER, vector BLOB);
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(id UNINDEXED, path, heading, body);
        CREATE TABLE IF NOT EXISTS index_metadata(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS pending_embeddings(id TEXT PRIMARY KEY, text TEXT NOT NULL);
        """)
        if self.enable_fuzzy:
            self._ensure_trigram_index()
        if self.doc_metadata:
            self._migrate_document_metadata()
        self.db.commit()

    def _migrate_document_metadata(self):
        """Add the metadata columns and a path index; idempotent and data-preserving.

        ``ALTER TABLE ... ADD COLUMN`` leaves every existing row and value intact (new
        columns read as NULL until the file is re-indexed), so no data is rewritten.
        """
        with self._write_lock, self.db:
            existing = {row[1] for row in self.db.execute("PRAGMA table_info(chunks)")}
            for name, kind in DOC_METADATA_COLUMNS:
                if name not in existing:
                    self.db.execute(f"ALTER TABLE chunks ADD COLUMN {name} {kind}")
            self.db.execute("CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path)")

    def _ensure_trigram_index(self):
        """Create and one-time backfill the trigram index.

        ``chunks_trigram.id`` is UNINDEXED, so a per-row ``NOT EXISTS`` probe
        would scan the whole FTS table for every chunk (O(n^2)). Instead a
        marker row, written in the same transaction as the bulk copy, makes the
        migration atomic and idempotent: startup after the first one is O(1).
        """
        with self._write_lock, self.db:
            self.db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_trigram USING fts5("
                "id UNINDEXED, path, heading, body, tokenize='trigram')"
            )
            self.db.execute("CREATE TABLE IF NOT EXISTS trigram_state(key TEXT PRIMARY KEY)")
            if self.db.execute("SELECT 1 FROM trigram_state WHERE key='backfilled'").fetchone():
                return
            self.db.execute("DELETE FROM chunks_trigram")
            self.db.execute(
                "INSERT INTO chunks_trigram (id, path, heading, body) "
                "SELECT id, path, heading, body FROM chunks"
            )
            self.db.execute("INSERT INTO trigram_state VALUES ('backfilled')")

    @property
    def write_lock(self):
        """Lock that serialises every write to this store's shared connection.

        Callers performing their own multi-statement update (for example the
        document indexer's file-state table) hold this lock so their writes
        cannot interleave with an in-flight store transaction.
        """
        return self._write_lock

    def file_digest(self, path):
        row = self.db.execute("SELECT digest FROM files WHERE path=?", (path,)).fetchone()
        return row[0] if row else None

    def set_index_metadata(self, key, value):
        with self._write_lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO index_metadata VALUES (?, ?)", (key, value))

    def index_metadata(self, db=None):
        return {
            row[0]: row[1]
            for row in (db or self.db).execute("SELECT key, value FROM index_metadata")
        }

    def upsert_file(self, path, digest, chunks, embed=None):
        with self._write_lock, self.db:
            self._delete_file_no_commit(path)
            self.db.execute("INSERT INTO files VALUES (?,?)", (path, digest))
            for chunk_id, heading, body, line in chunks:
                vector = (embed or (lambda text: hash_embedding(text, self.dimensions)))(
                    f"{heading} {body}"
                )
                self._insert_chunk(chunk_id, path, heading, body, line, vector)

    def upsert_file_precomputed(self, path, digest, chunks, metadata=None):
        """Atomically replace a file using already-computed vectors.

        The whole replacement runs under ``self._write_lock`` and commits via
        the sqlite3 connection context manager, so no other writer can commit
        this connection mid-transaction.  The earlier explicit
        ``BEGIN``/``COMMIT`` form could surface ``cannot commit - no
        transaction is active`` when a concurrent request committed the shared
        connection between the last insert and the commit.

        ``metadata`` optionally maps chunk id to ``doc_date``/``category``/
        ``ocr_quality``/``language`` (stored when ``doc_metadata`` is enabled) and an
        optional ``header`` that is indexed in the FTS ``heading`` column only; the
        stored ``chunks`` row (what search returns) is never altered by it.

        A chunk whose vector is ``None`` (the embedder was unavailable) is stored with a
        NULL vector, its full FTS rows, and a ``pending_embeddings`` row holding the exact
        text to embed later; see ``pending_embeddings``/``complete_embeddings``.
        """
        metadata = metadata or {}
        with self._write_lock, self.db:
            self._delete_file_no_commit(path)
            self.db.execute("INSERT INTO files VALUES (?,?)", (path, digest))
            for chunk_id, heading, body, line, vector in chunks:
                meta = metadata.get(chunk_id)
                self._insert_chunk(chunk_id, path, heading, body, line, vector, meta)
                if vector is None:
                    header = (meta or {}).get("header")
                    text = f"{heading} {body}"
                    self.db.execute(
                        "INSERT OR REPLACE INTO pending_embeddings VALUES (?,?)",
                        (chunk_id, f"{header}\n{text}" if header else text),
                    )

    def _insert_chunk(self, chunk_id, path, heading, body, line, vector, meta=None):
        """Insert one chunk row plus its FTS rows; the caller owns the transaction."""
        vec = None if vector is None else ",".join(map(str, vector))
        meta = meta or {}
        if self.doc_metadata:
            self.db.execute(
                "INSERT INTO chunks (id, path, heading, body, line, vector, "
                "doc_date, category, ocr_quality, language) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    chunk_id,
                    path,
                    heading,
                    body,
                    line,
                    vec,
                    meta.get("doc_date"),
                    meta.get("category"),
                    meta.get("ocr_quality"),
                    meta.get("language"),
                ),
            )
        else:
            self.db.execute(
                "INSERT INTO chunks (id, path, heading, body, line, vector) VALUES (?,?,?,?,?,?)",
                (chunk_id, path, heading, body, line, vec),
            )
        header = meta.get("header")
        fts_heading = f"{header} {heading}" if header else heading
        self.db.execute(
            "INSERT INTO chunks_fts VALUES (?,?,?,?)", (chunk_id, path, fts_heading, body)
        )
        if self.enable_fuzzy:
            self.db.execute(
                "INSERT INTO chunks_trigram VALUES (?,?,?,?)",
                (chunk_id, path, fts_heading, body),
            )

    def _delete_file_no_commit(self, path):
        """Delete *path*'s rows; the caller owns the surrounding transaction."""
        ids = [r[0] for r in self.db.execute("SELECT id FROM chunks WHERE path=?", (path,))]
        self.db.execute("DELETE FROM files WHERE path=?", (path,))
        self.db.execute("DELETE FROM chunks WHERE path=?", (path,))
        # ``id`` is UNINDEXED in both FTS tables, so every ``WHERE id=?`` is a
        # full-table scan.  Deleting per chunk made removing a large file cost
        # O(chunks_in_file * total_chunks) inside one write transaction; batch
        # the ids so each FTS table is scanned once per batch instead.
        for start in range(0, len(ids), FTS_DELETE_BATCH):
            batch = ids[start : start + FTS_DELETE_BATCH]
            marks = ",".join("?" * len(batch))
            self.db.execute(f"DELETE FROM pending_embeddings WHERE id IN ({marks})", batch)
            self.db.execute(f"DELETE FROM chunks_fts WHERE id IN ({marks})", batch)
            if self.enable_fuzzy:
                self.db.execute(f"DELETE FROM chunks_trigram WHERE id IN ({marks})", batch)

    def pending_embeddings(self, limit):
        """Up to ``limit`` chunks still waiting for a real embedding, oldest ids first."""
        rows = self.db.execute(
            "SELECT c.id, c.path, c.heading, c.body, c.line, p.text FROM pending_embeddings p "
            "JOIN chunks c ON c.id=p.id ORDER BY c.id LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {"id": r[0], "path": r[1], "heading": r[2], "body": r[3], "line": r[4], "text": r[5]}
            for r in rows
        ]

    def pending_count(self, db=None):
        return (db or self.db).execute("SELECT count(*) FROM pending_embeddings").fetchone()[0]

    def complete_embeddings(self, items):
        """Store ``(chunk_id, vector)`` results and clear their pending markers atomically."""
        with self._write_lock, self.db:
            for chunk_id, vector in items:
                self.db.execute(
                    "UPDATE chunks SET vector=? WHERE id=?", (",".join(map(str, vector)), chunk_id)
                )
                self.db.execute("DELETE FROM pending_embeddings WHERE id=?", (chunk_id,))

    def chunk_ids(self, path):
        return [row[0] for row in self.db.execute("SELECT id FROM chunks WHERE path=?", (path,))]

    def delete_file(self, path, commit=True):
        """Delete *path* under the write lock.

        ``commit=False`` is used by callers that already hold the lock and own
        the surrounding transaction; committing here would break their
        atomicity.
        """
        with self._write_lock:
            self._delete_file_no_commit(path)
            if commit:
                self.db.commit()

    @contextmanager
    def _read_connection(self):
        """Yield a connection for read-only queries.

        File-backed stores get a short-lived read-only connection with a
        bounded busy timeout, so a search neither queues behind the shared
        connection's mutex while a long index transaction runs nor waits
        indefinitely for a file lock.  ``:memory:`` databases exist only on
        the shared connection, which is reused unchanged.  Writes keep going
        through the single shared connection and ``write_lock``.
        """
        if self.path == ":memory:" or self.path.startswith("file:"):
            yield self.db
            return
        uri = Path(self.path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=self.read_timeout)) as db:
            db.row_factory = sqlite3.Row
            yield db

    def paths(self):
        """Return every indexed file path."""
        with self._read_connection() as db:
            return [row[0] for row in db.execute("SELECT path FROM files")]

    def search(self, query, limit=10, prefix_terms=(), paths=None):
        """FTS5 OR search; ``prefix_terms`` match as ``"term"*``, ``paths`` restricts files."""
        if not query.strip():
            return []
        prefixes = {term.casefold() for term in prefix_terms}
        safe = " OR ".join(
            '"' + x + '"' + ("*" if x.casefold() in prefixes else "")
            for x in _lexical_terms(query, self.bilingual_expansion)
        )
        if not safe:  # punctuation only: nothing to match
            return []
        sql = (
            "SELECT c.*, bm25(chunks_fts) AS rank FROM chunks_fts f JOIN chunks c ON c.id=f.id "
            "WHERE chunks_fts MATCH ?"
        )
        args: list = [safe]
        if paths is not None:
            paths = list(paths)
            if not paths:
                return []
            clause, value = _path_clause(paths)
            sql += clause
            args.append(value)
        with self._read_connection() as db:
            rows = db.execute(sql + " ORDER BY rank LIMIT ?", (*args, limit)).fetchall()
        return [
            {
                "id": r["id"],
                "path": r["path"],
                "heading": r["heading"],
                "text": r["body"],
                "line": r["line"],
                "score": float(-r["rank"]),
            }
            for r in rows
        ]

    def term_document_counts(self, groups, paths=None):
        """Return the chunk count and, per group, the chunks containing any of its words.

        With ``paths`` both numbers cover only the chunks of those files.
        """
        counts = []
        if paths is not None:
            if not paths:
                return 0, [0] * len(groups)
            clause, allowed = _path_clause(paths)
        with self._read_connection() as db:
            if paths is None:
                total = db.execute("SELECT max(rowid) FROM chunks").fetchone()[0] or 0
                sql = "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?"
                scope: tuple[str, ...] = ()
            else:
                total = db.execute(
                    "SELECT count(*) FROM chunks c WHERE 1" + clause, (allowed,)
                ).fetchone()[0]
                sql = (
                    "SELECT count(*) FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.id"
                    " WHERE chunks_fts MATCH ?" + clause
                )
                scope = (allowed,)
            for group in groups:
                match = " OR ".join('"' + word.replace('"', "") + '"' for word in group)
                counts.append(db.execute(sql, (match, *scope)).fetchone()[0])
        return total, counts

    def search_exact(self, query, limit=32, paths=None):
        """Fetch a small FTS candidate set containing every significant query term.

        This supplements the broad OR search so a distinctive model/name match
        cannot be crowded out by common-term hits before ranking. FTS5 performs
        indexed token lookups; result count is capped to keep work bounded.
        """
        terms = [term.strip('"') for term in query.split() if len(term.strip('"')) >= 3]
        if not terms or (paths is not None and not paths):
            return []
        clause: str = ""
        values: tuple[str, ...] = ()
        if paths is not None:
            clause, value = _path_clause(paths)
            values = (value,)
        match = " AND ".join('"' + term.replace('"', "") + '"' for term in terms)
        limit = max(1, min(int(limit), 100))
        with self._read_connection() as db:
            rows = db.execute(
                "SELECT c.*, bm25(chunks_fts) AS rank FROM chunks_fts f "
                f"JOIN chunks c ON c.id=f.id WHERE chunks_fts MATCH ?{clause} ORDER BY rank LIMIT ?",
                (match, *values, limit),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "path": row["path"],
                "heading": row["heading"],
                "text": row["body"],
                "line": row["line"],
                "score": float(-row["rank"]),
            }
            for row in rows
        ]

    def attach_metadata(self, results):
        """Return *results* with stored document metadata added to rows that have it.

        Lexical and semantic hits are matched on ``(path, text)``; rows indexed before
        the metadata columns existed carry NULLs and are returned unchanged.
        """
        if not self.doc_metadata or not results:
            return results
        paths = sorted({str(item.get("path", "")) for item in results})
        with self._read_connection() as db:
            rows = db.execute(
                "SELECT path, body, doc_date, category, ocr_quality, language FROM chunks "
                f"WHERE category IS NOT NULL AND path IN ({','.join('?' * len(paths))})",
                paths,
            ).fetchall()
        found = {
            (row["path"], row["body"]): {
                "doc_date": row["doc_date"],
                "category": row["category"],
                "ocr_quality": row["ocr_quality"],
                "language": row["language"],
            }
            for row in rows
        }
        return [{**item, **found.get((item.get("path"), item.get("text")), {})} for item in results]

    def close(self):
        self.db.close()

    def search_fuzzy(self, query, limit=20, paths=None):
        """Return typo-tolerant candidates for distinctive query tokens.

        FTS5's trigram index narrows the corpus; each candidate word is then
        checked with ``_is_typo_variant`` (single edit, not an inflection).
        Candidates are bounded by ``FUZZY_MAX_CANDIDATES`` regardless of the
        caller's limit and returned best-first; ``score`` is only a stable
        ordering key, not lexical evidence.
        """
        if not self.enable_fuzzy or (paths is not None and not paths):
            return []
        import re

        limit = min(limit, FUZZY_MAX_CANDIDATES)
        tokens = sorted(
            {_fold(t) for t in re.findall(r"[\w-]+", query) if 5 <= len(t) <= 64},
            key=len,
            reverse=True,
        )[:FUZZY_MAX_TOKENS]
        if not tokens:
            return []
        trigrams = sorted({token[i : i + 3] for token in tokens for i in range(len(token) - 2)})
        match = " OR ".join('"' + tri.replace('"', '""') + '"' for tri in trigrams)
        clause: str = ""
        values: tuple[str, ...] = ()
        if paths is not None:
            clause, value = _path_clause(paths)
            values = (value,)
        with self._read_connection() as db:
            rows = db.execute(
                "SELECT c.* FROM chunks_trigram t JOIN chunks c ON c.id=t.id "
                f"WHERE chunks_trigram MATCH ?{clause} ORDER BY bm25(chunks_trigram) LIMIT ?",
                (match, *values, FUZZY_SCAN_LIMIT),
            ).fetchall()
        results: list[dict] = []
        for row in rows:
            words = re.findall(r"[\w-]+", f"{row['heading'] or ''} {row['body']} {row['path']}")
            matched_tokens = sorted(
                {
                    token
                    for token in tokens
                    for word in words
                    if len(word) >= 5 and _is_typo_variant(token, word)
                }
            )
            if matched_tokens:
                results.append(
                    {
                        "id": row["id"],
                        "path": row["path"],
                        "heading": row["heading"],
                        "text": row["body"],
                        "line": row["line"],
                        "score": 1.0 - len(results) / (FUZZY_SCAN_LIMIT + 1),
                        "fuzzy_match": True,
                        "fuzzy_terms": matched_tokens,
                    }
                )
                if len(results) >= limit:
                    break
        return results

    def vector(self, chunk_id):
        row = self.db.execute("SELECT vector FROM chunks WHERE id=?", (chunk_id,)).fetchone()
        return [float(x) for x in row[0].split(",")] if row and row[0] else None

    def status(self, db=None, include_fts_diagnostics=True, quick=False):
        """Return index counts; pass a ``_read_connection()`` handle to avoid the shared one."""
        db = db or self.db
        metadata = self.index_metadata(db)
        chunk_count = None if quick else db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        if include_fts_diagnostics and not quick:
            fts_count = db.execute("SELECT count(*) FROM chunks_fts").fetchone()[0]
            missing_fts = db.execute(
                "SELECT count(*) FROM chunks c LEFT JOIN chunks_fts f ON f.id=c.id WHERE f.id IS NULL"
            ).fetchone()[0]
            orphaned_fts = db.execute(
                "SELECT count(*) FROM chunks_fts f LEFT JOIN chunks c ON c.id=f.id WHERE c.id IS NULL"
            ).fetchone()[0]
            lexical_index = {
                "chunks": fts_count,
                "missing": missing_fts,
                "orphaned": orphaned_fts,
                "inSync": (fts_count == chunk_count and missing_fts == 0 and orphaned_fts == 0),
            }
        else:
            # Avoid full-table FTS parity joins on every health/status poll.
            lexical_index = {
                "chunks": None,
                "missing": None,
                "orphaned": None,
                "inSync": None,
                "check": "not_run",
            }
        age = None
        if metadata.get("last_index_completed_at"):
            try:
                age = max(
                    0.0,
                    (
                        datetime.now(UTC)
                        - datetime.fromisoformat(metadata["last_index_completed_at"])
                    ).total_seconds(),
                )
            except ValueError:
                pass
        return {
            # File count stays exact: it is a much smaller metadata table than
            # chunks and useful for backward-compatible status reporting.
            "files": db.execute("SELECT count(*) FROM files").fetchone()[0],
            "chunks": chunk_count,
            # Chunks stored without a vector because the embedder was down; they are
            # lexically searchable and embedded by the next index run.
            "embedding": {"pending": self.pending_count(db)},
            "lexicalIndex": lexical_index,
            "index": {**metadata, "age_seconds": age},
        }
