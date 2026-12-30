import fcntl
import hashlib
import json
import logging
import os
import posixpath
import re
import secrets
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from . import authority, confidence, crosslingual, titlematch
from .doc_metadata import DEFAULT_FRONTMATTER_DATE_KEYS
from .document_indexer import DocumentIndexer, IndexBusyError
from .embeddings import EmbedderUnavailable, EmbeddingClient
from .facts import FactError, FactStore, authorized, token_from_env
from .fusion import RRF_K, _identities, fuse_scopes
from .indexer import Indexer
from .mail_dual import merge as merge_mail_queries
from .mail_dual import translate as translate_mail_query
from .maintenance import database_availability, verify_database
from .nimble import last_status as nimble_last_status
from .nimble import rerank as nimble_rerank
from .nimble import reset_status as nimble_reset_status
from .nimble import settings as nimble_settings
from .promotion import PromotionError, candidates, promote
from .qdrant import QdrantStore, point_id
from .reindex_jobs import ReindexJobs
from .result_dates import file_date, mail_date
from .sqlite_store import SQLiteStore

logger = logging.getLogger("memory_store")

ROOT = os.getenv("DOCUMENT_ROOT", "./documents")
DIM = int(os.getenv("EMBEDDING_DIMENSIONS", "128"))


def patterns(name, default):
    return tuple(item.strip() for item in os.getenv(name, default).split(",") if item.strip())


INCLUDE_PATTERNS = patterns("INCLUDE_PATTERNS", "**/*.md")
DEFAULT_EXCLUDE_PATTERNS = ",".join(
    (
        "memory/dreaming/**",
        "**/memory/dreaming/**",
        "memory/.dreams/**",
        "**/memory/.dreams/**",
        "digests/**",
        "**/digests/**",
        "handoffs/**",
        "**/handoffs/**",
        "system-health/**",
        "**/system-health/**",
        "system-health*.md",
        "**/system-health*.md",
        "review-candidates/**",
        "**/review-candidates/**",
        "archive/**",
        "**/archive/**",
        "exchange/**",
        "**/exchange/**",
    )
)
EXCLUDE_PATTERNS = patterns("EXCLUDE_PATTERNS", DEFAULT_EXCLUDE_PATTERNS)
ARCHIVE_ROOT = os.getenv("ARCHIVE_ROOT")
DOCUMENTS_ROOT = os.getenv("DOCUMENTS_ROOT")
embedder = EmbeddingClient(os.getenv("EMBEDDING_URL"), os.getenv("EMBEDDING_MODEL", "default"), DIM)
store = SQLiteStore(os.getenv("SQLITE_PATH", "memory.db"), DIM)
vector_store = (
    QdrantStore(os.getenv("QDRANT_URL"), os.getenv("QDRANT_COLLECTION", "memory"), DIM)
    if os.getenv("QDRANT_URL")
    else None
)
archive_store = (
    SQLiteStore(os.getenv("ARCHIVE_SQLITE_PATH", "archive.db"), DIM) if ARCHIVE_ROOT else None
)
archive_vector_store = (
    QdrantStore(
        os.getenv("QDRANT_URL"),
        os.getenv("ARCHIVE_QDRANT_COLLECTION", "memory-archive"),
        DIM,
    )
    if ARCHIVE_ROOT and os.getenv("QDRANT_URL")
    else None
)
documents_store = (
    SQLiteStore(
        os.getenv("DOCUMENTS_SQLITE_PATH", "documents.db"),
        DIM,
        enable_fuzzy=False,
        doc_metadata=True,
    )
    if DOCUMENTS_ROOT
    else None
)
documents_vector_store = (
    QdrantStore(
        os.getenv("QDRANT_URL"),
        os.getenv("DOCUMENTS_QDRANT_COLLECTION", "documents"),
        DIM,
    )
    if DOCUMENTS_ROOT and os.getenv("QDRANT_URL")
    else None
)
# Mail is never searched by ordinary all-scope calls. The private-chat adapter must
# explicitly select it and supply a distinct capability token after checking owner identity.
MAIL_PATH = os.getenv("MAIL_SQLITE_PATH")
MAIL_TOKEN = os.getenv("MAIL_ACCESS_TOKEN", "")
if MAIL_PATH and not os.path.isabs(MAIL_PATH):
    raise ValueError("mail database path must be absolute")
if MAIL_PATH and os.path.realpath(MAIL_PATH) in {
    os.path.realpath(os.getenv(name, default))
    for name, default in (
        ("SQLITE_PATH", "memory.db"),
        ("ARCHIVE_SQLITE_PATH", "archive.db"),
        ("DOCUMENTS_SQLITE_PATH", "documents.db"),
    )
}:
    raise ValueError("mail database must be separate from other scopes")
mail_store = SQLiteStore(MAIL_PATH, DIM) if MAIL_PATH and MAIL_TOKEN else None
MAIL_COLLECTION = os.getenv("MAIL_QDRANT_COLLECTION", "mail-private")
if mail_store and (
    not (MAIL_COLLECTION == "mail-private" or MAIL_COLLECTION.startswith("mail-private-"))
    or MAIL_COLLECTION
    in {
        os.getenv("QDRANT_COLLECTION", "memory"),
        os.getenv("ARCHIVE_QDRANT_COLLECTION", "memory-archive"),
        os.getenv("DOCUMENTS_QDRANT_COLLECTION", "documents"),
    }
):
    raise ValueError("mail collection must use a separate mail-private namespace")
mail_vector_store = (
    QdrantStore(os.getenv("QDRANT_URL"), MAIL_COLLECTION, DIM)
    if mail_store and os.getenv("QDRANT_URL")
    else None
)

DOCUMENTS_INCLUDE_PATTERNS = patterns("DOCUMENTS_INCLUDE_PATTERNS", "**/*.md")
DOCUMENTS_EXCLUDE_PATTERNS = patterns("DOCUMENTS_EXCLUDE_PATTERNS", "")
# Default OFF: prepend "title | date | category" to document text before embedding/FTS.
# Only affects files indexed afterwards; see README "Document metadata" for the re-index.
DOCUMENTS_CONTEXT_HEADER = os.getenv("DOCUMENTS_CONTEXT_HEADER", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
DOCUMENTS_DATE_FRONTMATTER_KEYS = (
    tuple(
        k.strip().casefold()
        for k in os.getenv("DOCUMENTS_DATE_FRONTMATTER_KEYS", "").split(",")
        if k.strip()
    )
    or DEFAULT_FRONTMATTER_DATE_KEYS
)

FACTS_ENABLED = os.getenv("MEMORY_FACTS_ENABLED", "false").lower() in {"1", "true", "yes"}
FACTS_TOKEN = token_from_env(os.environ) if FACTS_ENABLED else ""
FACTS_PATH = os.getenv("MEMORY_FACTS_SQLITE_PATH", "/data/facts.db")
if FACTS_ENABLED and not os.path.isabs(FACTS_PATH):
    raise ValueError("fact database path must be absolute")
if FACTS_ENABLED and os.path.realpath(FACTS_PATH) in {
    os.path.realpath(os.getenv(name, default))
    for name, default in (
        ("SQLITE_PATH", "memory.db"),
        ("ARCHIVE_SQLITE_PATH", "archive.db"),
        ("DOCUMENTS_SQLITE_PATH", "documents.db"),
    )
}:
    raise ValueError("fact database must be separate from index databases")


def _document_index_lookup(index):
    """``ref -> bool``: is ``ref`` (root relative) a file in ``index``."""

    def indexed(ref):
        with index._read_connection() as db:
            row = db.execute("SELECT 1 FROM files WHERE path=? LIMIT 1", (ref,)).fetchone()
        return row is not None

    return indexed


fact_store = FactStore(
    FACTS_PATH,
    enabled=FACTS_ENABLED,
    document_exists=(
        _document_index_lookup(documents_store) if documents_store is not None else None
    ),
    curated_file_exists=_document_index_lookup(store),
    recency_days=int(os.getenv("MEMORY_FACTS_RECENCY_DAYS", "60")) if FACTS_ENABLED else 60,
    timezone=os.getenv("MEMORY_FACTS_TIMEZONE", "UTC") if FACTS_ENABLED else "UTC",
)


def _current_fact(store, subject, predicate, item_key=None, exclude_restricted=False):
    """The resolved current fact of one slot, or ``None`` (read-only).

    ``exclude_restricted`` drops facts whose own or derived privacy is ``restricted``.
    """
    result = store.read(subject, predicate, item_key=item_key)
    fact = result.get("current")
    if (
        result["state"] in {"resolved", "resolved_stale"}
        and fact
        and fact["status"] == "current"
        and not (
            exclude_restricted
            and "restricted" in {fact["privacy_class"], result.get("derived_privacy_class")}
        )
    ):
        return fact
    return None


def _fact_slots(store, subject, predicates=None):
    """Distinct ``(predicate, item_key)`` slots stored for ``subject`` (read-only)."""
    from pathlib import Path

    query = "SELECT DISTINCT predicate, item_key FROM facts WHERE subject=?"
    args: tuple = (subject,)
    if predicates:
        query += f" AND predicate IN ({','.join('?' * len(predicates))}) AND item_key IS NOT NULL"
        args += tuple(predicates)
    db = sqlite3.connect(Path(store.path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return db.execute(query, args).fetchall()
    finally:
        db.close()


def _linked_subjects(store):
    """``person:owner`` plus current spouse/child entity links (read-only)."""
    subjects = ["person:owner"]
    for predicate, key in _fact_slots(store, "person:owner", ("family.spouse", "family.child")):
        fact = _current_fact(store, "person:owner", predicate, key)
        if fact and fact["value_type"] == "entity_ref" and isinstance(fact["value"], str):
            subjects.append(fact["value"])
    return list(dict.fromkeys(subjects))


def _personal_fact_names():
    """Resolve owner and current family names without modifying the fact store."""
    store = fact_store
    if not store.enabled or not os.path.exists(store.path):
        return []
    names = []
    for subject in _linked_subjects(store):
        fact = _current_fact(store, subject, "identity.full_name")
        if fact:
            names.append(fact["value"])
    return names


def _document_ref(provenance):
    """Documents-lane path of a ``document`` provenance ref, or ``None``."""
    if not isinstance(provenance, dict) or provenance.get("kind") != "document":
        return None
    ref = str(provenance.get("ref", "")).strip()
    root = os.getenv("DOCUMENTS_ROOT", "").rstrip("/")
    if root and ref.startswith(root + "/"):
        ref = ref[len(root) + 1 :]
    if not ref or ref.startswith("/") or ".." in ref.split("/"):
        return None
    return ref


def _curated_file_ref(provenance):
    """Workspace-relative path of a ``curated_file`` provenance ref, or ``None``.

    The ref must already be a strict relative POSIX path (``facts.document_ref``
    shape); anything else is ignored, never rewritten.
    """
    from .facts import FactError, document_ref

    if not isinstance(provenance, dict) or provenance.get("kind") != "curated_file":
        return None
    try:
        return document_ref(provenance.get("ref"))
    except FactError:
        return None


def _fact_authority_sources():
    """Per linked person: names, curated-file and document refs of current facts.

    Only ``owner_stated`` facts with status ``current`` count, and ``restricted``
    facts (explicit-request-only) are skipped. The caller receives curated-file
    and document refs as ranking hints plus names for subject matching; no other
    fact value leaves here. Read-only.
    """
    from .facts import REGISTRY

    store = fact_store
    if not store.enabled or not os.path.exists(store.path):
        return []
    sources = []
    for subject in _linked_subjects(store):
        names, documents, curated = [], [], []
        for predicate, key in _fact_slots(store, subject):
            if predicate not in REGISTRY:
                continue
            fact = _current_fact(store, subject, predicate, key, exclude_restricted=True)
            if not fact or fact["source_class"] != "owner_stated":
                continue
            if predicate == "identity.full_name" and isinstance(fact["value"], str):
                names.append(fact["value"])
            for provenance in [fact.get("provenance"), *fact.get("evidence", [])]:
                ref = _document_ref(provenance)
                if ref and ref not in documents:
                    documents.append(ref)
                ref = _curated_file_ref(provenance)
                if ref and ref not in curated:
                    curated.append(ref)
        sources.append(
            {"subject": subject, "names": names, "documents": documents, "curated": curated}
        )
    return sources


crosslingual.set_personal_names_provider(_personal_fact_names)
authority.set_sources_provider(_fact_authority_sources)
if FACTS_ENABLED and not FACTS_TOKEN:
    logger.warning("facts enabled without a token; all fact endpoints fail closed")


_DEFAULT_VECTOR = object()


def env_float(name, default):
    return float(os.getenv(name, str(default)))


def env_int(name, default):
    return int(os.getenv(name, str(default)))


def env_flag(name):
    """True when *name* is set to 1/true/yes/on; read per call so flags can be toggled."""
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


PROMPT_MIN_RELEVANCE = env_float("PROMPT_MIN_RELEVANCE", 0.2)
EXACT_MATCH_BOOST = env_float("EXACT_MATCH_BOOST", 1.0)
TERM_COVERAGE_WEIGHT = env_float("TERM_COVERAGE_WEIGHT", 0.3)
MIN_TERM_LENGTH = 3
# Full coverage of every query term (>= 2 distinctive terms) is treated as a
# strong lexical signal. It must outweigh a semantic-only hit, whose legacy
# score starts at raw cosine similarity (~0.5-0.7), or lexical matches for
# multi-identifier queries are crowded out of the ranking entirely.
FULL_COVERAGE_BOOST = env_float("FULL_COVERAGE_BOOST", 1.0)
# A result set with no lexical evidence and no semantic similarity at or above
# this floor is reported as low confidence (probably nothing relevant exists).
# Typo-tolerant candidates contribute a bounded rank score (<= one lexical rank).
FUZZY_RANK_WEIGHT = min(1.0, env_float("FUZZY_RANK_WEIGHT", 0.5))
FUZZY_MAX_CANDIDATES = env_int("FUZZY_MAX_CANDIDATES", 20)
LOW_CONFIDENCE_SEMANTIC_FLOOR = env_float("LOW_CONFIDENCE_SEMANTIC_FLOOR", 0.6)
PROMPT_SOURCE_QUOTAS = {
    "memory": env_int("PROMPT_MEMORY_QUOTA", 3),
    "artifact": env_int("PROMPT_ARTIFACT_QUOTA", 1),
    "session": env_int("PROMPT_SESSION_QUOTA", 2),
    "archive": env_int("PROMPT_ARCHIVE_QUOTA", 1),
    "document": env_int("PROMPT_DOCUMENT_QUOTA", 2),
}


# Per-thread flags retain hybrid_search's public call/return shape while unified
# search selects rank-only scoring and reports lexical-only fallback.
_search_state = threading.local()

# Sanitized reasons reported next to ``lexical_fallback`` (fixed tokens only).
REASON_EMBEDDER = "embedder_unavailable"
REASON_VECTOR_BACKEND = "vector_backend_unavailable"


def _rerank_warning(status):
    """Tell the caller when results are not reranked although reranking is on."""
    status = status or {}
    if status.get("status") == "failed":
        cause = "timed out" if status.get("reason") == "deadline" else "failed"
    elif status.get("status") == "cooldown":
        cause = "skipped after a recent failure"
    else:
        return None
    return f"rerank: {cause}; results are in search order (not reranked)"


def _fallback_warning(name, reason):
    if reason == REASON_EMBEDDER:
        return f"{name}: semantic search unavailable (embedder unavailable), lexical (FTS) fallback used"
    return f"{name}: semantic search unavailable, lexical (FTS) fallback used"


def _current_mail_vectors(selected_store, hits):
    """Reject removed/replaced chunks, even while remote deletion is failing.

    Qdrant payloads are not authoritative. Require the current SQLite chunk's
    point identity and payload, and return SQLite content rather than remote text.
    """
    current = []
    with selected_store._read_connection() as db:
        for hit in hits:
            rows = db.execute(
                "SELECT c.* FROM chunks c JOIN files f ON f.path=c.path WHERE c.path=?",
                (hit.get("path"),),
            )
            for row in rows:
                if hit.get("id") == point_id(row["id"]) and all(
                    hit.get(key) == row[column]
                    for key, column in (("heading", "heading"), ("text", "body"), ("line", "line"))
                ):
                    current.append(
                        {
                            **hit,
                            "path": row["path"],
                            "heading": row["heading"],
                            "text": row["body"],
                            "line": row["line"],
                        }
                    )
                    break
    return current


def fusion_mode():
    mode = os.getenv("UNIFIED_FUSION_MODE", "legacy").strip().lower()
    if mode not in {"legacy", "rrf"}:
        raise ValueError("UNIFIED_FUSION_MODE must be legacy or rrf")
    return mode


AUDIENCES = ("private", "group")
# Hard ceiling on how many candidates one lane may over-fetch to compensate for
# rows removed by the audience filter (filter-before-limit, never silent starvation).
AUDIENCE_MAX_FETCH = env_int("AUDIENCE_MAX_FETCH", 5000)
_GROUP_SESSION_SEGMENT = re.compile(r"(?:^|[/:])(?:group|channel)(?:[/:]|$)")


def default_audience():
    """Audience used when a request omits ``audience``.

    ``AUDIENCE_DEFAULT`` keeps pre-audience adapters working (``private``). Any
    unrecognised value fails closed to ``group``. Switch the deployment to
    ``group`` once every caller sends an explicit audience.
    """
    value = os.getenv("AUDIENCE_DEFAULT", "private").strip().casefold()
    return value if value in AUDIENCES else "group"


def resolve_audience(raw):
    """Return a validated audience; ``None``/blank falls back to the default."""
    if raw is None or not str(raw).strip():
        return default_audience()
    value = str(raw).strip().casefold()
    if value not in AUDIENCES:
        raise ValueError("audience must be one of private, group")
    return value


def is_group_session_path(path):
    """True when an archive path names a group/channel session transcript.

    Archive files are named after their session key, for example
    ``sessions/<yyyy>/<yyyy-mm>/agent:main:<channel>:group:<id>-1.md``. A
    ``group`` or ``channel`` segment marks the transcript as non-private.
    """
    return bool(_GROUP_SESSION_SEGMENT.search(str(path or "").casefold()))


def audience_row_filter(audience, backend="archive"):
    """Return a row predicate for *audience*/*backend*, or ``None`` if nothing is excluded.

    private: everything except group/channel session transcripts.
    group:   only archive rows from group/channel sessions; every other row
             (private transcripts, unknown path shapes, main memory, documents,
             mail) is excluded. Unknown shapes therefore fail closed.

    The group predicates are marked ``push_down``: they depend on the path only,
    so ``_allowed_paths`` can apply them inside the queries.
    """
    if audience == "private":
        return lambda row: not is_group_session_path(row.get("path"))
    if backend == "archive":

        def keep(row):
            return is_group_session_path(row.get("path"))

    else:

        def keep(row):
            return False

    keep.push_down = True  # type: ignore[attr-defined]
    return keep


def _allowed_paths(selected_store, row_filter):
    """Paths a query may touch, or ``None`` when the queries stay unrestricted.

    Only group filters are pushed down. Callers still apply ``row_filter`` to the
    returned rows as a second line of defence.
    """
    if not getattr(row_filter, "push_down", False) or not hasattr(selected_store, "paths"):
        return None
    return [path for path in selected_store.paths() if row_filter({"path": path})]


class _ScopedStatistics:
    """Word statistics of one store, limited to what *row_filter* lets the caller see."""

    def __init__(self, selected_store, row_filter):
        self._store = selected_store
        self._row_filter = row_filter

    def term_document_counts(self, groups):
        paths = _allowed_paths(self._store, self._row_filter)
        if paths is None:  # The store cannot list its paths: count nothing.
            return 0, [0] * len(groups)
        return self._store.term_document_counts(groups, paths=paths)


def _statistics_store(selected_store, row_filter):
    """The store to take word statistics from, for the caller's audience.

    Restricted audiences (those with a pushed-down filter) must not be influenced
    by content they cannot see. ``private`` keeps the whole store.
    """
    if not getattr(row_filter, "push_down", False):
        return selected_store
    return _ScopedStatistics(selected_store, row_filter)


def _fetch_filtered(fetch, want, row_filter):
    """Fetch up to *want* rows passing *row_filter*, over-fetching when rows are removed.

    The filter runs on candidates before any ranking or limit truncation. A lane
    that returned a full page is re-queried with a larger window (bounded by
    ``AUDIENCE_MAX_FETCH``) until enough rows survive or the lane is exhausted.
    """
    rows = fetch(want)
    if row_filter is None:
        return rows
    size = want
    while True:
        kept = [row for row in rows if row_filter(row)]
        if len(kept) >= want or len(rows) < size or size >= AUDIENCE_MAX_FETCH:
            return kept[:want]
        size = min(size * 4, AUDIENCE_MAX_FETCH)
        rows = fetch(size)


def hybrid_search(query, limit, selected_store=None, selected_vector_store=_DEFAULT_VECTOR):
    _search_state.lexical_fallback = False
    _search_state.fallback_reason = None
    # Audience filter set by the caller on this thread; lanes run on pool threads.
    row_filter = getattr(_search_state, "row_filter", None)
    rank_fusion = getattr(_search_state, "rank_fusion", None)
    if rank_fusion is None:
        rank_fusion = fusion_mode() == "rrf"
    selected_store = selected_store or store
    selected_vector_store = (
        vector_store if selected_vector_store is _DEFAULT_VECTOR else selected_vector_store
    )
    allowed = _allowed_paths(selected_store, row_filter)
    if allowed is not None and not allowed:
        return []  # nothing may be returned: skip embedding and every query
    scope = {} if allowed is None else {"paths": allowed}

    def semantic_lane():
        """Return ``(rows, reason)``; ``reason`` is a fixed token, never exception text."""
        if not selected_vector_store:
            return [], None
        try:
            vector = embedder.embed_query(query)
        except Exception as exc:
            # Never rank against hash vectors substituted for a real embedder: treat the
            # dense lane as unavailable, exactly like a down vector backend.
            logger.warning(
                "query embedding unavailable, falling back to FTS (%s)", type(exc).__name__
            )
            return [], REASON_EMBEDDER
        try:
            return (
                _fetch_filtered(
                    lambda n: selected_vector_store.search(vector, n, **scope),
                    limit * 3,
                    row_filter,
                ),
                None,
            )
        except Exception as exc:
            logger.warning(
                "semantic search unavailable, falling back to FTS (%s)", type(exc).__name__
            )
            return [], REASON_VECTOR_BACKEND

    def lexical_lane():
        return _fetch_filtered(
            lambda n: selected_store.search(query, n, **scope), limit * 3, row_filter
        )

    def fuzzy_lane():
        if not hasattr(selected_store, "search_fuzzy"):
            return []
        return _fetch_filtered(
            lambda n: selected_store.search_fuzzy(query, n, **scope),
            min(limit * 3, FUZZY_MAX_CANDIDATES),
            row_filter,
        )

    def exact_lane():
        if not hasattr(selected_store, "search_exact"):
            return []
        return _fetch_filtered(
            lambda n: selected_store.search_exact(query, min(n, 100), **scope),
            min(limit * 2, 100),
            row_filter,
        )

    # SQLite in-memory/URI databases can share a thread-affine connection.
    shared_connection = getattr(selected_store, "path", None) == ":memory:" or str(
        getattr(selected_store, "path", "")
    ).startswith("file:")
    with ThreadPoolExecutor(max_workers=4) as executor:
        semantic_future = executor.submit(semantic_lane)
        if shared_connection:
            lexical, fuzzy, exact_candidates = lexical_lane(), fuzzy_lane(), exact_lane()
        else:
            lexical_future = executor.submit(lexical_lane)
            fuzzy_future = executor.submit(fuzzy_lane)
            exact_future = executor.submit(exact_lane)
            lexical, fuzzy, exact_candidates = (
                lexical_future.result(),
                fuzzy_future.result(),
                exact_future.result(),
            )
        semantic, fallback_reason = semantic_future.result()
    _search_state.lexical_fallback = fallback_reason is not None
    _search_state.fallback_reason = fallback_reason
    if hasattr(selected_store, "search_exact"):
        by_id = {row["id"]: row for row in lexical}
        for row in exact_candidates:
            by_id.setdefault(row["id"], row)
        lexical = list(by_id.values())
    if selected_store is mail_store:
        semantic = _current_mail_vectors(selected_store, semantic)
    merged: dict = {}
    max_lexical_evidence = max((max(0.0, row.get("score", 0.0)) for row in lexical), default=0)
    # SQLite rows carry raw chunk IDs while Qdrant hits carry UUID5 point IDs;
    # key lexical rows by their point ID so both backends fuse on one identity.
    seen_lexical = set()
    for rank, row in enumerate(lexical):
        identity = point_id(row["id"])
        if rank_fusion and identity in seen_lexical:
            continue
        seen_lexical.add(identity)
        score = 1 / (RRF_K + rank + 1)
        item = merged.setdefault(
            point_id(row["id"]),
            {
                **row,
                "score": 0,
                "lexical_score": 0,
                "semantic_score": 0,
                "lexical_evidence": 0,
                "semantic_similarity": 0,
            },
        )
        item["score"] += score
        if rank_fusion:
            item.setdefault("engine_ranks", {})["lexical"] = rank + 1
        item["lexical_score"] += score
        item["lexical_evidence"] = max(item["lexical_evidence"], row.get("score", 0))
    # Typo-tolerant candidates are kept distinct from true lexical evidence:
    # they can improve recall/ranking but must not silently turn a weak match
    # into a confident one.
    seen_fuzzy = set()
    for rank, row in enumerate(fuzzy):
        identity = point_id(row["id"])
        if rank_fusion and identity in seen_fuzzy:
            continue
        seen_fuzzy.add(identity)
        # Rank-based, same scale as the lexical/semantic contributions, so a
        # typo candidate can never outweigh an exact or lexical match.
        fuzzy_rank_score = FUZZY_RANK_WEIGHT / (RRF_K + rank + 1)
        item = merged.setdefault(
            point_id(row["id"]),
            {
                **row,
                "score": 0,
                "lexical_score": 0,
                "semantic_score": 0,
                "lexical_evidence": 0,
                "semantic_similarity": 0,
                "fuzzy_match": True,
                "fuzzy_score": fuzzy_rank_score,
            },
        )
        if not item.get("fuzzy_match"):
            item["fuzzy_match"] = True
            item["fuzzy_score"] = fuzzy_rank_score
        item["fuzzy_terms"] = sorted(
            set(item.get("fuzzy_terms", [])) | set(row.get("fuzzy_terms", []))
        )
        if rank_fusion:
            item.setdefault("engine_ranks", {})["fuzzy"] = rank + 1
        item["score"] += fuzzy_rank_score
    seen_semantic = set()
    for rank, row in enumerate(semantic):
        if rank_fusion and row["id"] in seen_semantic:
            continue
        seen_semantic.add(row["id"])
        score = 1 / (RRF_K + rank + 1)
        item = merged.setdefault(
            row["id"],
            {
                **row,
                # Other scopes retain their legacy semantic-only base. Mail
                # adds cosine once after merging, regardless of lexical overlap.
                "score": 0 if rank_fusion or selected_store is mail_store else row.get("score", 0),
                "lexical_score": 0,
                "semantic_score": 0,
                "lexical_evidence": 0,
                "semantic_similarity": 0,
            },
        )
        item["score"] += score
        if rank_fusion:
            item.setdefault("engine_ranks", {})["vector"] = rank + 1
        item["semantic_score"] += score
        item["semantic_similarity"] = max(item["semantic_similarity"], row.get("score", 0))
    for item in merged.values():
        if selected_store is mail_store and not rank_fusion:
            item["score"] += item["semantic_similarity"]
        lexical_relevance = (
            max(0.0, item["lexical_evidence"]) / max_lexical_evidence
            if max_lexical_evidence
            else 0.0
        )
        semantic_relevance = max(0.0, min(1.0, item["semantic_similarity"]))
        item["relevance_score"] = max(lexical_relevance, semantic_relevance)
        bonus, exact = exact_match_bonus(query, item, item.get("fuzzy_terms", []))
        item["exact_match"] = exact
        item["score"] += bonus / (RRF_K + 1) if rank_fusion else bonus
        if rank_fusion:
            item["legacy_candidate_score"] = (
                item["lexical_score"]
                + item["semantic_score"]
                + item.get("fuzzy_score", 0)
                + bonus
                + (
                    item["semantic_similarity"]
                    if selected_store is mail_store
                    or (not item["lexical_score"] and not item.get("fuzzy_match"))
                    else 0
                )
            )
    results = [
        annotate_result(item)
        for item in sorted(
            merged.values(),
            key=(lambda x: (-x["score"], str(x.get("path", "")), str(x["id"])))
            if rank_fusion
            else (lambda x: (-x["score"],)),
        )[:limit]
    ]
    # Stores without document metadata (main/archive, test doubles) return results unchanged.
    if hasattr(selected_store, "attach_metadata"):
        results = selected_store.attach_metadata(results)
    return results


archive_jobs = ReindexJobs()
DB_RETRY_AFTER_SECONDS = 5


def indexer(root, selected_store, selected_vector_store, includes=("**/*.md",), excludes=()):
    return Indexer(
        root,
        selected_store,
        vector_store=selected_vector_store,
        embed=embedder.embed,
        include_patterns=includes,
        exclude_patterns=excludes,
    )


def vector_status(selected_store, selected_vector_store, bounded=False):
    if not selected_vector_store:
        return None
    if bounded and hasattr(selected_vector_store, "bounded_diagnostics"):
        return selected_vector_store.bounded_diagnostics(selected_store)
    return selected_vector_store.diagnostics(selected_store)


def _lexical_pass(query, limit, selected_store, *, weight=1.0, engine="translated", **search):
    """Lexical-only candidates shaped like ``hybrid_search`` rows.

    Used for the auxiliary translated pass and personal-fact candidates: no
    embedding round trip, so the added latency stays at one FTS query.
    """
    row_filter = getattr(_search_state, "row_filter", None)
    allowed = _allowed_paths(selected_store, row_filter)
    if allowed is not None:
        wanted = search.get("paths")
        if wanted is not None:
            allowed = [path for path in wanted if path in set(allowed)]
        if not allowed:
            return []
        search["paths"] = allowed

    def fetch(n):
        try:
            return selected_store.search(query, n, **search)
        except TypeError:
            # Stores without prefix/path support (test doubles) get the plain query.
            if search.get("paths") is not None:
                return []
            return selected_store.search(query, n)

    rows = _fetch_filtered(fetch, limit, row_filter)
    max_evidence = max((max(0.0, row.get("score", 0.0)) for row in rows), default=0)
    results = []
    seen = set()
    for rank, row in enumerate(rows, 1):
        identity = point_id(row["id"])
        if identity in seen:
            continue
        seen.add(identity)
        score = weight / (RRF_K + rank)
        evidence = max(0.0, row.get("score", 0.0))
        results.append(
            annotate_result(
                {
                    **row,
                    "score": score,
                    "lexical_score": score,
                    "semantic_score": 0,
                    "lexical_evidence": row.get("score", 0),
                    "semantic_similarity": 0,
                    "relevance_score": evidence / max_evidence if max_evidence else 0.0,
                    "exact_match": False,
                    "engine_ranks": {engine: rank},
                    "legacy_candidate_score": score,
                }
            )
        )
    if hasattr(selected_store, "attach_metadata"):
        results = selected_store.attach_metadata(results)
    return results


def _with_translated_pass(rows, variant, limit, selected_store):
    """Fuse a lane with its DE<->EN translated pass; failures keep the original lane."""
    try:
        translated = _lexical_pass(
            variant.text,
            limit,
            selected_store,
            weight=crosslingual.weight(),
            prefix_terms=variant.prefix_terms,
        )
    except Exception as exc:
        logger.warning("translated query pass failed (%s)", type(exc).__name__)
        return rows
    return crosslingual.merge_translated(
        rows,
        translated,
        limit,
        crosslingual.weight(),
        best_rank=crosslingual.best_rank_variant(variant),
    )


def _with_personal_boost(rows, query, variant, selected_store, settings):
    """Add personal-fact file candidates when missing, then apply the bounded boost."""
    present = {str(row.get("path", "")) for row in rows}
    missing = [path for path in settings["paths"] if path not in present]
    if missing:
        terms = " ".join(filter(None, (query, variant.text if variant else "")))
        try:
            extra = _lexical_pass(
                terms,
                len(missing) * 2,
                selected_store,
                engine="personal_fact",
                prefix_terms=variant.prefix_terms if variant else (),
                paths=missing,
            )
        except Exception as exc:
            logger.warning("personal fact candidates unavailable (%s)", type(exc).__name__)
            extra = []
        floor = min((row.get("score", 0) for row in rows), default=0)
        for row in extra:
            # Appended below the lane; the boost decides how far they move.
            row["score"] = min(row["score"], floor)
            row["legacy_candidate_score"] = row["score"]
        rows = rows + extra
    return crosslingual.apply_personal_boost(rows, settings["paths"], settings["rank"])


def _with_authority_candidates(rows, query, variant, selected_store, doc_paths):
    """Append missing authoritative documents below the lane floor (no lift here)."""
    present = {str(row.get("path", "")) for row in rows}
    missing = [path for path in doc_paths if path not in present]
    if not missing:
        return rows
    terms = " ".join(filter(None, (query, variant.text if variant else "")))
    try:
        extra = _lexical_pass(
            terms,
            len(missing) * 2,
            selected_store,
            engine="authority",
            prefix_terms=variant.prefix_terms if variant else (),
            paths=missing,
        )
    except Exception as exc:
        logger.warning("authority candidates unavailable (%s)", type(exc).__name__)
        return rows
    floor = min((row.get("score", 0) for row in rows), default=0)
    seen = set()
    kept = []
    for row in extra:
        if row.get("path") in seen:
            continue
        seen.add(row.get("path"))
        row["score"] = min(row["score"], floor)
        row["legacy_candidate_score"] = row["score"]
        kept.append(row)
    return rows + kept


def annotate_result(result):
    """Attach a source label without reading the artifact itself."""
    path = str(result.get("path", ""))
    source = "artifact" if path == "outputs/INDEX.md" or path.startswith("outputs/") else "memory"
    return {**result, "source": source}


def _relaxed_text(value):
    """Normalize punctuation/spacing for identifying verbatim query matches."""
    return " ".join(
        "".join(char if char.isalnum() else " " for char in str(value or "").casefold()).split()
    )


def exact_match_bonus(query, item, fuzzy_terms=()):
    """Promote exact entity/model matches above semantically similar results."""
    needle = _relaxed_text(query)
    if not needle:
        return 0.0, False
    haystack = _relaxed_text(f"{item.get('heading', '')} {item.get('text', '')}")
    path_text = _relaxed_text(item.get("path", ""))
    if len(needle) >= MIN_TERM_LENGTH and (needle in haystack or needle in path_text):
        return EXACT_MATCH_BOOST, True
    tokens = needle.split()
    identifiers: set[str] = set()
    if env_flag("EXACT_MATCH_ID_TERMS"):
        # Digit-bearing tokens (PR/issue numbers, versions, model IDs) are coverage
        # terms from two characters and must match a whole token, not a substring.
        identifiers = {t for t in tokens if len(t) >= 2 and any(ch.isdigit() for ch in t)}
        terms = [t for t in tokens if len(t) >= MIN_TERM_LENGTH and t not in identifiers]
        terms += [t for t in tokens if t in identifiers]
    else:
        terms = [term for term in tokens if len(term) >= MIN_TERM_LENGTH]
    if not terms:
        return 0.0, False
    fuzzy_terms = set(fuzzy_terms)
    words = set(haystack.split()) | set(path_text.split()) if identifiers else set()

    def has(term):
        if term in identifiers:
            return term in words
        return term in haystack or term in path_text or term in fuzzy_terms

    matched = sum(1 for term in terms if has(term))
    if matched == len(terms) and len(terms) >= 2:
        return FULL_COVERAGE_BOOST, False
    return TERM_COVERAGE_WEIGHT * matched / len(terms), False


def is_low_confidence(results, query=None, stores=()):
    """True when results carry no meaningful evidence and weak semantic similarity.

    Evidence is a verbatim query match, a semantic similarity at or above
    ``LOW_CONFIDENCE_SEMANTIC_FLOOR``, or lexical hits covering the query's
    content words (see ``confidence``). Transcripts that only quote the
    question are ignored. Without ``query`` any lexical hit counts.

    Results lacking the relevance fields (unknown) are never reported as low
    confidence. An empty result list is not "low confidence"; it is just empty.
    """
    if not results or any("semantic_similarity" not in item for item in results):
        return False
    lexical = []
    for item in results:
        if query and confidence.is_transcript_echo(query, item):
            continue
        if item.get("exact_match"):
            return False
        if item["semantic_similarity"] >= LOW_CONFIDENCE_SEMANTIC_FLOOR:
            return False
        if item.get("lexical_evidence", 0) > 0:
            lexical.append(item)
    if not query:
        return not lexical
    return not confidence.has_meaningful_match(query, lexical, stores)


def unified_source(result, archive=False, document=False):
    """Return the stable corpus label for a unified-search result."""
    if archive:
        return "archive"
    if document:
        return "document"
    path = str(result.get("path", ""))
    if path.startswith(("sessions/", "session/")) or "/sessions/" in path:
        return "session"
    if path == "outputs/INDEX.md" or path.startswith("outputs/"):
        return "artifact"
    return "memory"


def unified_result_id(result, source):
    """Build an ID independent of SQLite or Qdrant's backend-specific IDs."""
    normalized_text = " ".join(str(result.get("text", "")).casefold().split())
    if source in {"session", "archive"}:
        # Imported session corpora may contain the same transcript under several
        # provenance paths. Content identity prevents duplicate copies from
        # dominating recall while provenance remains attached below.
        identity = "\0".join(("conversation", normalized_text))
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()
    identity = "\0".join(
        (
            source,
            str(result.get("path", "")),
            str(result.get("line", "")),
            str(result.get("heading", "")),
            str(result.get("text", "")),
        )
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def result_provenance(result, source):
    return {
        "source": source,
        "path": str(result.get("path", "")),
        "heading": result.get("heading"),
        "line": result.get("line"),
    }


def apply_search_profile(results, limit, profile):
    if profile == "tool":
        return results[:limit]
    selected = []
    counts = {source: 0 for source in PROMPT_SOURCE_QUOTAS}
    for item in results:
        source = item["source"]
        if item.get("relevance_score", 0) < PROMPT_MIN_RELEVANCE:
            continue
        quota = PROMPT_SOURCE_QUOTAS.get(source, 0)
        if counts.get(source, 0) >= quota:
            continue
        counts[source] = counts.get(source, 0) + 1
        selected.append(item)
        if len(selected) >= limit:
            break
    return selected


COVERAGE_SOURCES = ("main", "archive", "documents")


def unified_search(query, limit, scope="all", profile="tool", audience=None):
    """Search the configured indexes; return ``(results, warnings)``."""
    results, warnings, *_ = unified_search_with_coverage(
        query, limit, scope, profile, audience=audience
    )
    return results, warnings


def unified_search_with_coverage(
    query, limit, scope="all", profile="tool", *, debug=False, audience=None
):
    """Search the configured indexes and report what was actually searched.

    Returns ``(results, warnings, coverage, degraded)``. ``degraded`` maps a searched
    source to ``lexical_fallback`` when semantic search failed and only FTS ran.
    ``coverage`` maps each of
    main/archive/documents to ``searched`` (backend ran without error),
    ``unavailable`` (requested by scope but not configured or failed) or
    ``not_searched`` (excluded by scope or audience).

    ``audience`` (``private`` or ``group``; default ``AUDIENCE_DEFAULT``) is
    enforced here, on candidates, before ranking and limit truncation.
    """
    audience = resolve_audience(audience)
    if scope == "mail":
        if profile not in {"tool", "prompt"}:
            raise ValueError("profile must be one of tool, prompt")
        coverage = dict.fromkeys((*COVERAGE_SOURCES, "mail"), "not_searched")
        if audience == "group":
            return [], ["audience=group: mail excluded"], coverage, {}
        if mail_store is None:
            raise LookupError("mail is not configured")
        mode = fusion_mode()
        _search_state.confidence_stores = [mail_store]
        previous_mode = getattr(_search_state, "rank_fusion", None)
        try:
            _search_state.rank_fusion = mode == "rrf"
            try:
                rows = hybrid_search(query, limit * 3, mail_store, mail_vector_store)
                original_fallback = getattr(_search_state, "lexical_fallback", False)
                original_reason = getattr(_search_state, "fallback_reason", None)
                try:
                    translated_query = translate_mail_query(query)
                except Exception:
                    translated_query = None
                if translated_query:
                    try:
                        _search_state.lexical_fallback = False
                        _search_state.fallback_reason = None
                        translated_rows = hybrid_search(
                            translated_query, limit * 3, mail_store, mail_vector_store
                        )
                        if not getattr(_search_state, "lexical_fallback", False):
                            rows = merge_mail_queries(rows, translated_rows)
                    except Exception:
                        # Auxiliary search failures never invalidate original results.
                        pass
                    finally:
                        _search_state.lexical_fallback = original_fallback
                        _search_state.fallback_reason = original_reason
            finally:
                _search_state.rank_fusion = previous_mode
        except Exception:
            coverage["mail"] = "unavailable"
            return [], ["mail: search backend unavailable"], coverage, {}
        coverage["mail"] = "searched"
        results = [
            {
                **row,
                "source": "mail",
                "id": unified_result_id(row, "mail"),
                "provenance": result_provenance(row, "mail"),
            }
            for row in rows
        ]
        # One result per message, not three chunks from one long mail.
        unique: dict[str, dict] = {}
        for row in results:
            unique.setdefault(row["path"], row)
        results = list(unique.values())[:limit]
        with mail_store._read_connection() as db:
            metadata_exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='mail_metadata'"
            ).fetchone()
            if metadata_exists:
                for row in results:
                    meta = db.execute(
                        "SELECT subject, sender, date FROM mail_metadata WHERE path=?",
                        (row["path"],),
                    ).fetchone()
                    if meta:
                        row["mail"] = dict(meta)
                        row["provenance"] = {**row["provenance"], **mail_date(meta["date"])}
        fallback = mail_vector_store is None or getattr(_search_state, "lexical_fallback", False)
        reason = getattr(_search_state, "fallback_reason", None) or REASON_VECTOR_BACKEND
        _search_state.degraded_reasons = {"mail": reason} if fallback else {}
        warnings = [_fallback_warning("mail", reason)] if fallback else []
        return results, warnings, coverage, {"mail": "lexical_fallback"} if fallback else {}
    if scope not in {"all", "main", "archive", "documents"}:
        raise ValueError("scope must be one of all, main, archive, documents, mail")
    if profile not in {"tool", "prompt"}:
        raise ValueError("profile must be one of tool, prompt")
    if scope == "archive" and not archive_store:
        raise LookupError("archive is not configured")
    if scope == "documents" and not documents_store and audience == "private":
        raise LookupError("documents are not configured")

    mode = fusion_mode()
    _search_state.degraded_reasons = {}
    lanes = []
    warnings = []
    merged: dict[str, dict] = {}
    variant = None
    try:
        variant = crosslingual.query_variant(query)
    except Exception as variant_exc:
        logger.warning("cross-lingual query variant failed (%s)", type(variant_exc).__name__)
    translated_lanes = crosslingual.lanes_for(variant)
    is_personal, personal_reason = crosslingual.personal_query(query)
    personal = crosslingual.personal_settings() if is_personal else None
    authority_settings = authority.settings(query, personal)
    _search_state.query_rewrite = variant.debug() if variant else None
    _search_state.personal_fact = {
        "detected": is_personal,
        "reason": personal_reason,
        "boost": personal is not None,
        **(personal or {}),
    }
    if authority_settings:
        _search_state.personal_fact["authority"] = {
            "paths": len(authority_settings["paths"]),
            "curated_paths": len(authority_settings["curated_paths"]),
            "doc_paths": len(authority_settings["doc_paths"]),
            "rank": authority_settings["rank"],
            "max": authority_settings["max"],
        }
    backends = []
    coverage = dict.fromkeys(COVERAGE_SOURCES, "not_searched")
    degraded: dict[str, str] = {}
    excluded = []
    if scope in {"all", "main"}:
        if audience == "group":
            excluded.append("main")
        else:
            backends.append(("main", store, vector_store, False, False))
    if scope in {"all", "archive"}:
        if archive_store:
            backends.append(("archive", archive_store, archive_vector_store, True, False))
        else:
            warnings.append("archive: not configured")
            coverage["archive"] = "unavailable"

    if scope in {"all", "documents"}:
        if audience == "group":
            excluded.append("documents")
        elif documents_store:
            backends.append(("documents", documents_store, documents_vector_store, False, True))
        else:
            warnings.append("documents: not configured")
            coverage["documents"] = "unavailable"

    if excluded:
        warnings.append(f"audience=group: {', '.join(excluded)} excluded")

    def search_backend(backend):
        name, selected_store, selected_vector_store, _, _ = backend
        row_filter = audience_row_filter(audience, name)
        previous_mode = getattr(_search_state, "rank_fusion", None)
        _search_state.lexical_fallback = False
        _search_state.fallback_reason = None
        _search_state.rank_fusion = mode == "rrf"
        try:
            _search_state.row_filter = row_filter
            rows = hybrid_search(query, limit * 3, selected_store, selected_vector_store)
            if name in translated_lanes:
                rows = _with_translated_pass(rows, variant, limit * 3, selected_store)
            if personal and name == "main":
                rows = _with_personal_boost(rows, query, variant, selected_store, personal)
            if authority_settings and authority_settings["doc_paths"] and name == "documents":
                rows = _with_authority_candidates(
                    rows, query, variant, selected_store, authority_settings["doc_paths"]
                )
            # Defence in depth: no augmentation step may reintroduce excluded rows.
            rows = [row for row in rows if row_filter(row)]
            reason = getattr(_search_state, "fallback_reason", None)
            if reason is None and getattr(_search_state, "lexical_fallback", False):
                reason = REASON_VECTOR_BACKEND
            return rows, reason, None
        except Exception as exc:
            return [], None, exc
        finally:
            _search_state.rank_fusion = previous_mode
            _search_state.row_filter = None

    # Shared SQLite connections must remain on the caller's thread. Futures are
    # otherwise collected in scope order, preserving tie and warning order.
    shared_connection = any(
        getattr(backend[1], "path", None) == ":memory:"
        or str(getattr(backend[1], "path", "")).startswith("file:")
        for backend in backends
    )
    if shared_connection:
        outcomes = [search_backend(backend) for backend in backends]
    else:
        with ThreadPoolExecutor(max_workers=max(1, len(backends))) as executor:
            futures = [executor.submit(search_backend, backend) for backend in backends]
            outcomes = [future.result() for future in futures]

    for (name, _selected_store, _selected_vector_store, is_archive, is_document), (
        rows,
        fallback_reason,
        exc,
    ) in zip(backends, outcomes, strict=True):
        if exc is not None:
            logger.warning("unified %s search unavailable (%s)", name, type(exc).__name__)
            warnings.append(f"{name}: search backend unavailable")
            coverage[name] = "unavailable"
            continue
        coverage[name] = "searched"
        if fallback_reason:
            degraded[name] = "lexical_fallback"
            _search_state.degraded_reasons[name] = fallback_reason
            warnings.append(_fallback_warning(name, fallback_reason))
        lane = []
        for row in rows:
            source = unified_source(row, archive=is_archive, document=is_document)
            result_id = unified_result_id(row, source)
            if mode == "rrf":
                lane.append(
                    {
                        **row,
                        "id": result_id,
                        "source": source,
                        "provenance": result_provenance(row, source),
                        "alternate_provenance": [],
                    }
                )
                continue
            item = merged.setdefault(
                result_id,
                {
                    **row,
                    "id": result_id,
                    "source": source,
                    "score": 0,
                    "lexical_score": 0,
                    "semantic_score": 0,
                    "lexical_evidence": 0,
                    "semantic_similarity": 0,
                    "relevance_score": 0,
                    "provenance": result_provenance(row, source),
                    "alternate_provenance": [],
                },
            )
            provenance = result_provenance(row, source)
            same_provenance = provenance == item["provenance"]
            if not same_provenance and provenance not in item["alternate_provenance"]:
                item["alternate_provenance"].append(provenance)
            combine = (lambda old, new: old + new) if same_provenance else max
            for field in ("score", "lexical_score", "semantic_score"):
                item[field] = combine(item[field], row.get(field, 0))
            for field in ("lexical_evidence", "semantic_similarity", "relevance_score"):
                item[field] = max(item[field], row.get(field, 0))

        if mode == "rrf":
            lanes.append((name, lane))

    if mode == "rrf":
        # Nimble supplies an optional within-scope rank, never a cross-scope score.
        # One bounded call retains its request deadline/candidate cap.
        # Interleave scope ranks so the bounded prefix is not main-only.
        # Dedup before Nimble so copies do not consume its bounded prefix.
        identity_cache = {id(row): _identities(row) for _, lane in lanes for row in lane}
        legacy_ranks: dict[tuple, int] = {}
        if debug:
            legacy_candidates = sorted(
                [row for _, lane in lanes for row in lane],
                key=lambda row: -row.get("legacy_candidate_score", row["score"]),
            )
            for rank, row in enumerate(legacy_candidates, 1):
                for key in identity_cache[id(row)]:
                    legacy_ranks.setdefault(key, rank)
        group_members: dict[int, list[dict]] = {}
        canonical = fuse_scopes(lanes, identity_cache=identity_cache, group_members=group_members)
        # Every original member (including transitive identity bridges) maps to
        # its group explicitly; canonical keys alone cannot identify all members.
        owner = {
            id(member): id(group) for group in canonical for member in group_members[id(group)]
        }
        canonical_lanes = []
        for name, _ in lanes:
            lane = [row for row in canonical if name in row["fusion_debug"]["scope_ranks"]]
            lane.sort(key=lambda row: row["fusion_debug"]["scope_ranks"][name])
            canonical_lanes.append((name, lane))
        ranked = [(rank, row) for _, lane in canonical_lanes for rank, row in enumerate(lane)]
        candidates = []
        seen = set()
        for _, row in sorted(ranked, key=lambda pair: pair[0]):
            if id(row) not in seen:
                candidates.append(row)
                seen.add(id(row))
        # Opt-in "fused" stage reranks the final fused order instead of lane slots.
        fused_stage = os.getenv("NIMBLE_RERANK_STAGE", "lanes").strip().lower() == "fused"
        reranked = candidates if fused_stage else nimble_rerank(query, candidates)
        if fused_stage:
            if authority_settings:
                config = nimble_settings()
                if config is not None:
                    canonical = authority.into_rerank_pool(canonical, authority_settings, config[2])
            results = nimble_rerank(query, canonical)
        elif [id(row) for row in reranked] == [id(row) for row in candidates]:
            # Disabled, fallback, and no-op reranking must preserve true ranks.
            # Reuse the first fusion rather than repeating identity/group work.
            results = canonical
        else:
            order = {id(row): rank for rank, row in enumerate(reranked)}
            moved = {id(row) for rank, row in enumerate(candidates) if order[id(row)] != rank}
            reordered = []
            for name, lane in lanes:
                # Reorder only moved groups represented in THIS lane, within
                # their existing slots. Unaffected members retain their original
                # relative order; a different lane's rank is never borrowed.
                slots = [i for i, row in enumerate(lane) if owner[id(row)] in moved]
                changed = sorted((lane[i] for i in slots), key=lambda row: order[owner[id(row)]])
                updated = list(lane)
                for i, row in zip(slots, changed, strict=True):
                    updated[i] = row
                reordered.append((name, updated))
            results = fuse_scopes(reordered, identity_cache=identity_cache)
        if debug:
            for item in results:
                item["fusion_debug"]["legacy_candidate_rank"] = min(
                    (legacy_ranks[key] for key in _identities(item) if key in legacy_ranks),
                    default=None,
                )
    else:
        results = sorted(merged.values(), key=lambda item: item["score"], reverse=True)
        results = nimble_rerank(query, results)
    if mode == "rrf" and titlematch.promote_enabled():
        results = titlematch.promote(results, titlematch.concepts(query, variant))
    from .fusion import demote_document_variants

    results = demote_document_variants(results)
    if authority_settings:
        results = authority.lift(results, authority_settings)
    # Last line of defence after fusion/authority lifts (candidates are already filtered).
    results = [
        row
        for row in results
        if audience_row_filter(audience, "archive" if row.get("source") == "archive" else "")(row)
    ]
    if warning := _rerank_warning(nimble_last_status()):
        warnings.append(warning)
    # Legacy/main evaluates only delivered rows; RRF keeps query-level evidence.
    _search_state.confidence_stores = [
        _statistics_store(backend[1], audience_row_filter(audience, backend[0]))
        for backend in backends
    ]
    _search_state.low_confidence = (
        is_low_confidence(results, query, _search_state.confidence_stores)
        if mode == "rrf"
        else None
    )
    selected = apply_search_profile(results, limit, profile)
    for rank, item in enumerate(selected, 1):
        if debug and "fusion_debug" in item:
            item["fusion_debug"]["post_profile_rank"] = rank
        item.pop("legacy_candidate_score", None)
        item.pop("engine_ranks", None)
        boost = item.pop("personal_fact_boost", None)
        if debug and boost and "fusion_debug" in item:
            item["fusion_debug"]["personal_fact_boost"] = boost
        elif debug and boost:
            item["personal_fact_boost"] = boost
        if not debug:
            item.pop("fusion_debug", None)
    roots = {"archive": ARCHIVE_ROOT, "document": DOCUMENTS_ROOT}
    for item in selected:
        if "provenance" in item:
            dated = file_date(item, roots.get(item["source"], ROOT))
            item["provenance"] = {**item["provenance"], **dated}
    return selected, warnings, coverage, degraded


def private_fact_log_path(target):
    """Classify raw and decoded paths before normalization can remove private prefixes."""
    try:
        parsed = urlparse(target)
        raw_path = target.split("?", 1)[0]
        decoded_path = unquote(parsed.path)
        path = "/" + posixpath.normpath(decoded_path).lstrip("/")
        paths = (raw_path, unquote(raw_path), parsed.path, decoded_path, path)
        keys = parse_qs(parsed.query, keep_blank_values=True)
    except ValueError:
        # Malformed targets are not safe to echo into access logs either.
        return "/"
    if any(candidate == "/facts" or candidate.startswith("/facts/") for candidate in paths) or any(
        key.casefold().startswith("fact_") for key in keys
    ):
        known_paths = {
            "/facts/drafts",
            "/facts/confirm",
            "/facts/end",
            "/facts/retract",
            "/facts/current",
            "/unified/search",
        }
        return path if path in known_paths else "/facts/"
    return None


class Handler(BaseHTTPRequestHandler):
    def send_json(self, code, payload, headers=None):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_db_unavailable(self, exc, error="database busy"):
        """503 + Retry-After for locked/busy SQLite; the raw error stays in the log."""
        logger.warning("%s unavailable: %s", self.path.split("?", 1)[0], exc)
        return self.send_json(
            503,
            {"error": error, "retry_after": DB_RETRY_AFTER_SECONDS},
            {"Retry-After": str(DB_RETRY_AFTER_SECONDS)},
        )

    def facts_authorized(self):
        if not FACTS_TOKEN:
            self.send_json(503, {"error": "fact authentication unavailable"})
            return False
        if not authorized(self.headers.get("Authorization"), FACTS_TOKEN):
            self.send_json(401, {"error": "fact authentication required"})
            return False
        return True

    def current_fact(self, params):
        subject = params.get("subject", [""])[0]
        predicate = params.get("predicate", [""])[0]
        if not subject or not predicate:
            raise FactError("subject and predicate are required")
        return fact_store.read(
            subject,
            predicate,
            params.get("item_key", [None])[0],
            params.get("as_of", [None])[0],
            params.get("include_history", ["false"])[0] == "true",
        )

    def facts_post(self):
        if not self.facts_authorized():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16384:
                raise FactError("invalid fact request size")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise FactError("invalid fact request")
            if self.path == "/facts/confirm":
                if set(payload) != {"draft_id", "confirmation"}:
                    raise FactError("draft_id and confirmation are required")
                if not isinstance(payload["draft_id"], str):
                    raise FactError("invalid draft id")
                result = fact_store.confirm(payload["draft_id"], payload["confirmation"])
                authority.invalidate()
            else:
                expected = {"/facts/end": "end", "/facts/retract": "retract"}.get(self.path)
                if expected and payload.get("action") != expected:
                    raise FactError("action does not match endpoint")
                result = fact_store.draft(payload)
            return self.send_json(200, result)
        except (ValueError, TypeError, KeyError, RecursionError):
            return self.send_json(400, {"error": "invalid or expired fact capture"})
        except (OSError, sqlite3.Error):
            return self.send_json(503, {"error": "fact store unavailable"})

    def do_GET(self):
        started = time.monotonic()
        parsed, params = urlparse(self.path), parse_qs(urlparse(self.path).query)
        if FACTS_ENABLED and parsed.path == "/facts/current":
            if not self.facts_authorized():
                return
            try:
                return self.send_json(200, self.current_fact(params))
            except FactError:
                return self.send_json(400, {"error": "invalid fact lookup"})
            except (OSError, sqlite3.Error):
                return self.send_json(
                    503,
                    {
                        "subject": params.get("subject", [""])[0],
                        "predicate": params.get("predicate", [""])[0],
                        "state": "unavailable",
                        "disclosures": ["partial_lane_unavailable"],
                    },
                )
        if parsed.path == "/healthz":
            availability = database_availability(
                store.db.execute("PRAGMA database_list").fetchone()[2]
            )
            return self.send_json(
                200,
                {
                    "status": availability["status"],
                    "backend": "sqlite+qdrant" if vector_store else "sqlite",
                    "database": availability,
                    **store.status(quick=True),
                },
            )
        if parsed.path == "/status":
            integrity = verify_database(store.db.execute("PRAGMA database_list").fetchone()[2])
            status = {
                "status": integrity["status"],
                "backend": "sqlite+qdrant" if vector_store else "sqlite",
                "database": integrity,
                **store.status(),
            }
            if vector_store:
                try:
                    status["vectors"] = vector_status(store, vector_store)
                except Exception as exc:
                    status["vectors"] = {"status": "error", "error": str(exc)}
            return self.send_json(
                200,
                status,
            )
        if parsed.path == "/documents/status":
            if not documents_store:
                return self.send_json(404, {"error": "documents are not configured"})
            try:
                integrity = database_availability(
                    documents_store.path, documents_store.read_timeout
                )
                document_status = DocumentIndexer(
                    DOCUMENTS_ROOT,
                    documents_store,
                    documents_vector_store,
                    embedder.embed,
                    include_patterns=DOCUMENTS_INCLUDE_PATTERNS,
                    exclude_patterns=DOCUMENTS_EXCLUDE_PATTERNS,
                    read_only=True,
                ).status(quick=True)
            except sqlite3.OperationalError as exc:
                logger.warning("%s unavailable: %s", parsed.path, exc)
                return self.send_json(503, {"error": "documents database busy", "detail": str(exc)})
            status = {"status": integrity["status"], "database": integrity, **document_status}
            if documents_vector_store:
                try:
                    status["vectors"] = vector_status(
                        documents_store, documents_vector_store, bounded=True
                    )
                except Exception as exc:
                    status["vectors"] = {"status": "error", "error": str(exc)}
            return self.send_json(200, status)
        if parsed.path == "/documents/parity":
            if not documents_store:
                return self.send_json(404, {"error": "documents are not configured"})
            if not documents_vector_store:
                return self.send_json(404, {"error": "vector store is not configured"})
            try:
                limit = int(params.get("limit", [256])[0])
            except ValueError:
                return self.send_json(400, {"error": "limit must be an integer"})
            if not 1 <= limit <= 1000:
                return self.send_json(400, {"error": "limit must be between 1 and 1000"})
            after = params.get("after", [""])[0]
            if len(after) > 1024 or "\x00" in after:
                return self.send_json(400, {"error": "after is not a valid cursor"})
            try:
                page = documents_vector_store.parity_page(documents_store, after, limit)
            except sqlite3.OperationalError as exc:
                logger.warning("%s unavailable: %s", parsed.path, exc)
                return self.send_json(503, {"error": "documents database busy", "detail": str(exc)})
            except Exception as exc:
                return self.send_json(
                    502, {"error": "vector store unavailable", "detail": str(exc)}
                )
            return self.send_json(200, {"status": "ok", "parity": "page", **page})
        if parsed.path == "/documents/errors":
            if not documents_store:
                return self.send_json(404, {"error": "documents are not configured"})
            try:
                limit = int(params.get("limit", [100])[0])
            except ValueError:
                return self.send_json(400, {"error": "limit must be an integer"})
            if not 1 <= limit <= 1000:
                return self.send_json(400, {"error": "limit must be between 1 and 1000"})
            indexer = DocumentIndexer(
                DOCUMENTS_ROOT,
                documents_store,
                documents_vector_store,
                embedder.embed,
                include_patterns=DOCUMENTS_INCLUDE_PATTERNS,
                exclude_patterns=DOCUMENTS_EXCLUDE_PATTERNS,
                read_only=True,
            )
            try:
                return self.send_json(200, {"errors": indexer.errors(limit=limit)})
            except sqlite3.OperationalError as exc:
                logger.warning("%s unavailable: %s", parsed.path, exc)
                return self.send_json(503, {"error": "documents database busy", "detail": str(exc)})
        if parsed.path == "/promotion/candidates":
            return self.send_json(200, {"candidates": candidates(ROOT)})
        if parsed.path == "/archive/status":
            if not archive_store:
                return self.send_json(404, {"error": "archive is not configured"})
            try:
                integrity = database_availability(
                    archive_store.database_path, archive_store.read_timeout
                )
                with archive_store._read_connection() as db:
                    archive_status = archive_store.status(
                        db, include_fts_diagnostics=False, quick=True
                    )
            except sqlite3.DatabaseError as exc:
                # A writer holding the file lock must yield a JSON 503, not a
                # dropped connection or a 500.
                return self.send_db_unavailable(exc, "archive database busy")
            status = {
                "status": integrity["status"],
                "database": integrity,
                "reindex": archive_jobs.snapshot(),
                **archive_status,
            }
            if archive_vector_store:
                try:
                    status["vectors"] = vector_status(
                        archive_store, archive_vector_store, bounded=True
                    )
                except Exception as exc:
                    status["vectors"] = {"status": "error", "error": str(exc)}
            return self.send_json(200, status)
        if parsed.path in ("/search", "/archive/search", "/documents/search"):
            is_archive = parsed.path.startswith("/archive/")
            is_documents = parsed.path.startswith("/documents/")
            if is_archive and not archive_store:
                return self.send_json(404, {"error": "archive is not configured"})
            if is_documents and not documents_store:
                return self.send_json(404, {"error": "documents are not configured"})
            query = params.get("q", [""])[0]
            try:
                audience = resolve_audience(params.get("audience", [None])[0])
            except ValueError:
                return self.send_json(400, {"error": "audience must be one of private, group"})
            try:
                limit = int(params.get("limit", [10])[0])
            except ValueError:
                return self.send_json(400, {"error": "limit must be an integer"})
            if not query.strip() or not 1 <= limit <= 100:
                return self.send_json(
                    400, {"error": "q is required and limit must be between 1 and 100"}
                )
            if audience == "group" and not is_archive:
                # Group audiences get no main memory or documents (fail closed).
                return self.send_json(200, {"results": []})
            try:
                search_source = "archive" if is_archive else "documents" if is_documents else "main"
                _search_state.row_filter = audience_row_filter(
                    audience, "archive" if is_archive else ""
                )
                results = hybrid_search(
                    query,
                    limit,
                    archive_store if is_archive else documents_store if is_documents else store,
                    archive_vector_store
                    if is_archive
                    else documents_vector_store
                    if is_documents
                    else vector_store,
                )
                if is_documents:
                    results = [{**row, "source": "document"} for row in results]
                logger.info(
                    "%s limit=%d results=%d took=%.1fms",
                    parsed.path,
                    limit,
                    len(results),
                    (time.monotonic() - started) * 1000,
                )
                response: dict = {"results": results}
                if getattr(_search_state, "lexical_fallback", False):
                    reason = (
                        getattr(_search_state, "fallback_reason", None) or REASON_VECTOR_BACKEND
                    )
                    response["degraded"] = {search_source: "lexical_fallback"}
                    response["degraded_reasons"] = {search_source: reason}
                    response["warnings"] = [_fallback_warning(search_source, reason)]
                return self.send_json(200, response)
            except Exception as exc:
                logger.exception("%s failed", parsed.path)
                return self.send_json(
                    503, {"error": "search backend unavailable", "detail": str(exc)}
                )
            finally:
                _search_state.row_filter = None
        if parsed.path == "/unified/search":
            current_state = None
            try:
                audience = resolve_audience(params.get("audience", [None])[0])
            except ValueError:
                return self.send_json(400, {"error": "audience must be one of private, group"})
            # Fact lookups are personal data: never returned to a group audience.
            if (
                audience == "private"
                and FACTS_ENABLED
                and ("fact_subject" in params or "fact_predicate" in params)
            ):
                if not self.facts_authorized():
                    return
                fact_params = {
                    key.removeprefix("fact_"): value
                    for key, value in params.items()
                    if key.startswith("fact_")
                }
                try:
                    current_state = [self.current_fact(fact_params)]
                except FactError:
                    return self.send_json(400, {"error": "invalid fact lookup"})
                except (OSError, sqlite3.Error):
                    current_state = [
                        {
                            "subject": fact_params.get("subject", [""])[0],
                            "predicate": fact_params.get("predicate", [""])[0],
                            "state": "unavailable",
                            "disclosures": ["partial_lane_unavailable"],
                        }
                    ]
            query = params.get("q", [""])[0]
            scope = params.get("scope", ["all"])[0]
            profile = params.get("profile", ["tool"])[0]
            if scope == "mail" and (
                not MAIL_TOKEN
                or not secrets.compare_digest(
                    self.headers.get("X-Mail-Access", "").encode(), MAIL_TOKEN.encode()
                )
            ):
                return self.send_json(403, {"error": "mail access denied"})
            try:
                limit = int(params.get("limit", [10])[0])
            except ValueError:
                return self.send_json(400, {"error": "limit must be an integer"})
            if not query.strip() or not 1 <= limit <= 100:
                return self.send_json(
                    400, {"error": "q is required and limit must be between 1 and 100"}
                )
            if scope not in {"all", "main", "archive", "documents", "mail"}:
                return self.send_json(
                    400, {"error": "scope must be one of all, main, archive, documents, mail"}
                )
            if profile not in {"tool", "prompt"}:
                return self.send_json(400, {"error": "profile must be one of tool, prompt"})
            _search_state.low_confidence = None
            _search_state.query_rewrite = None
            _search_state.personal_fact = None
            nimble_reset_status()
            debug = params.get("debug", ["0"])[0] == "1"
            try:
                # Keep the long-standing three-argument call shape for the
                # default profile; callers and test doubles remain compatible.
                # Keep the long-standing call shapes when nothing new is requested.
                extra = {"audience": audience} if audience != default_audience() else {}
                results, warnings, coverage, degraded = (
                    unified_search_with_coverage(query, limit, scope, **extra)
                    if profile == "tool" and not debug
                    else unified_search_with_coverage(
                        query, limit, scope, profile, debug=debug, **extra
                    )
                )
            except sqlite3.DatabaseError as exc:
                return self.send_db_unavailable(exc)
            except ValueError:
                logger.warning("invalid unified search configuration")
                return self.send_json(500, {"error": "invalid unified search configuration"})
            except LookupError as exc:
                return self.send_json(404, {"error": str(exc)})
            logger.info(
                "/unified/search scope=%s profile=%s audience=%s limit=%d results=%d "
                "warnings=%d took=%.1fms",
                scope,
                profile,
                audience,
                limit,
                len(results),
                len(warnings),
                (time.monotonic() - started) * 1000,
            )
            if not debug:
                results = [
                    {key: value for key, value in item.items() if key != "fusion_debug"}
                    for item in results
                ]
            payload: dict = {"current_state": current_state} if current_state is not None else {}
            payload.update(
                results=results,
                coverage=coverage,
                fusion=fusion_mode(),
            )
            if degraded:
                payload["degraded"] = degraded
                payload["degraded_reasons"] = {
                    name: getattr(_search_state, "degraded_reasons", {}).get(
                        name, REASON_VECTOR_BACKEND
                    )
                    for name in degraded
                }
            if warnings:
                payload["warnings"] = warnings
            if debug:
                query_rewrite = getattr(_search_state, "query_rewrite", None)
                personal_fact = getattr(_search_state, "personal_fact", None)
                if query_rewrite:
                    payload["query_rewrite"] = query_rewrite
                if personal_fact:
                    payload["personal_fact"] = personal_fact
            rerank_status = nimble_last_status()
            # Default-off deployments keep their payload unchanged.
            if rerank_status is not None and rerank_status["status"] != "disabled":
                payload["rerank"] = rerank_status
            low = getattr(_search_state, "low_confidence", None)
            if low is None:
                stores = getattr(_search_state, "confidence_stores", ())
                low = is_low_confidence(results, query, stores)
            if low:
                payload["low_confidence"] = True
                payload["confidence_note"] = (
                    "no meaningful lexical match and weak semantic similarity; "
                    "results are probably not relevant to the query"
                )
            return self.send_json(200, payload)
        self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if FACTS_ENABLED and self.path in {
            "/facts/drafts",
            "/facts/confirm",
            "/facts/end",
            "/facts/retract",
        }:
            return self.facts_post()
        if self.path in ("/reconcile", "/archive/reconcile", "/documents/reconcile"):
            is_archive = self.path.startswith("/archive/")
            is_documents = self.path.startswith("/documents/")
            selected_store = (
                archive_store if is_archive else documents_store if is_documents else store
            )
            selected_vectors = (
                archive_vector_store
                if is_archive
                else documents_vector_store
                if is_documents
                else vector_store
            )
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                if payload.get("confirm") is not True:
                    return self.send_json(400, {"error": "reconciliation requires confirm=true"})
                if not selected_store or not selected_vectors:
                    return self.send_json(404, {"error": "vector backend is not configured"})
                db_path = selected_store.db.execute("PRAGMA database_list").fetchone()[2]
                with open(db_path + ".vector-reconcile.lock", "w") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    limit = int(payload.get("limit", 1000))
                    if not 1 <= limit <= 10000:
                        return self.send_json(400, {"error": "limit must be between 1 and 10000"})
                    result = selected_vectors.reconcile_missing(
                        selected_store, embedder.embed, limit
                    )
                return self.send_json(200, result)
            except EmbedderUnavailable:
                # Never reconcile with substitute vectors; retry once the embedder is back.
                return self.send_json(503, {"error": "embedder_unavailable"})
            except (ValueError, OSError) as exc:
                return self.send_json(400, {"error": str(exc)})
        if self.path == "/promotion/promote":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                result = promote(
                    ROOT, payload["candidate"], payload["destination"], payload["approved_by"]
                )
                return self.send_json(200, result)
            except (KeyError, TypeError, json.JSONDecodeError, PromotionError) as exc:
                return self.send_json(400, {"error": str(exc)})
        if self.path == "/documents/index":
            if not documents_store:
                return self.send_json(404, {"error": "documents are not configured"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                max_files = int(payload.get("max_files", 250))
                reindex = payload.get("reindex", False)
                if not isinstance(reindex, bool):
                    raise ValueError("reindex must be a boolean")
                document_indexer = DocumentIndexer(
                    DOCUMENTS_ROOT,
                    documents_store,
                    documents_vector_store,
                    embedder.embed,
                    include_patterns=DOCUMENTS_INCLUDE_PATTERNS,
                    exclude_patterns=DOCUMENTS_EXCLUDE_PATTERNS,
                    context_header=DOCUMENTS_CONTEXT_HEADER,
                    frontmatter_date_keys=DOCUMENTS_DATE_FRONTMATTER_KEYS,
                )
                # Keep the long-standing call shape unless a re-index is requested.
                stats = (
                    document_indexer.scan(max_files=max_files, reindex=True)
                    if reindex
                    else document_indexer.scan(max_files=max_files)
                )
                logger.info("%s %s", self.path, stats.as_dict())
                return self.send_json(200, stats.as_dict())
            except IndexBusyError as exc:
                return self.send_json(409, {"error": str(exc)})
            except (json.JSONDecodeError, OSError, UnicodeError, ValueError) as exc:
                logger.warning("%s failed: %s", self.path, exc)
                return self.send_json(400, {"error": str(exc)})
        if self.path not in ("/index", "/archive/index"):
            return self.send_json(404, {"error": "not found"})
        is_archive = self.path == "/archive/index"
        if is_archive and not archive_store:
            return self.send_json(404, {"error": "archive is not configured"})
        if is_archive:
            return self.archive_index()
        try:
            stats = indexer(ROOT, store, vector_store, INCLUDE_PATTERNS, EXCLUDE_PATTERNS).scan()
            logger.info("%s %s", self.path, stats.as_dict())
            return self.send_json(200, stats.as_dict())
        except IndexBusyError as exc:
            return self.send_json(409, {"error": str(exc)})
        except sqlite3.DatabaseError as exc:
            return self.send_db_unavailable(exc)
        except (OSError, UnicodeError, ValueError) as exc:
            logger.warning("%s failed: %s", self.path, exc)
            return self.send_json(400, {"error": str(exc)})

    def archive_index(self):
        """Start the archive reindex in the background and answer 202 at once."""
        assert archive_store is not None  # guarded by do_POST
        if not ARCHIVE_ROOT or not os.path.isdir(ARCHIVE_ROOT):
            # Validate synchronously so callers that treat any 2xx as success
            # still see a misconfigured root as an error (400, as before).
            logger.warning("/archive/index failed: archive root does not exist")
            try:
                archive_store.set_index_metadata(
                    "last_index_started_at", datetime.now(UTC).isoformat()
                )
                archive_store.set_index_metadata("last_index_error", "archive root does not exist")
            except sqlite3.DatabaseError as exc:
                return self.send_db_unavailable(exc, "archive database busy")
            return self.send_json(400, {"error": "archive root does not exist"})
        archive_indexer = indexer(
            ARCHIVE_ROOT, archive_store, archive_vector_store, ("**/*.md",), ()
        )
        try:
            held = archive_indexer.busy()
        except sqlite3.DatabaseError as exc:
            return self.send_db_unavailable(exc, "archive database busy")
        running = archive_jobs.snapshot()
        if running and running["status"] != "running":
            running = None
        if held and running is None:
            # Another process (e.g. a CLI run) holds the scan lock.
            return self.send_json(409, {"error": "index already running"})

        def run():
            stats = archive_indexer.scan().as_dict()
            logger.info("/archive/index %s", stats)
            return stats

        job, started = archive_jobs.start(run)
        if not started:
            return self.send_json(409, {"error": "index already running", "job_id": job["job_id"]})
        return self.send_json(
            202,
            {"job_id": job["job_id"], "status": job["status"], "started_at": job["started_at"]},
        )

    def log_request(self, code="-", size="-"):
        # BaseHTTPRequestHandler otherwise logs the complete request/query.
        # Malformed request lines can reach this before path/command are set.
        if not hasattr(self, "path"):
            logger.info("request rejected before route parsing")
            return
        # BaseHTTPRequestHandler may rewrite self.path; classify the original
        # target so private fact lookups always collapse to their route bucket.
        request_parts = getattr(self, "requestline", "").split()
        target = request_parts[1] if len(request_parts) > 1 else self.path
        fact_path = private_fact_log_path(target)
        if fact_path is not None:
            logger.info("private fact request path=%s", fact_path)
            return
        path = getattr(self, "path", "").split("?", 1)[0]
        logger.info("http path=%s status=%s size=%s", path, code, size)

    def log_error(self, format, *args):
        # Parser errors interpolate the raw request line, including query secrets.
        logger.warning("http request rejected")

    def log_message(self, format, *args):
        logger.info("%s - %s", self.address_string(), format % args)


if __name__ == "__main__":
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    logger.info(
        "starting server on port %s "
        "(document_root=%s, qdrant=%s, archive_root=%s, documents_root=%s)",
        os.getenv("PORT", "8080"),
        ROOT,
        bool(vector_store),
        ARCHIVE_ROOT or "disabled",
        DOCUMENTS_ROOT or "disabled",
    )
    ThreadingHTTPServer(("0.0.0.0", int(os.getenv("PORT", "8080"))), Handler).serve_forever()
