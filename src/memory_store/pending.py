"""Deferred embedding for indexing while a configured embedder is down.

With ``EMBEDDING_URL`` set, a failing embedder must never make indexing write hash
vectors: they share no vector space with real embeddings. Instead a chunk keeps its
SQLite/FTS rows (so lexical search works) with a NULL vector and a row in
``pending_embeddings``; every later index run first retries those chunks.
"""

import logging

from .embeddings import EmbedderUnavailable

logger = logging.getLogger("memory_store.pending")

# Fixed tokens reported to callers; exception text is never exposed.
EMBEDDER_OK = "ok"
EMBEDDER_UNAVAILABLE = "embedder_unavailable"

# Pending chunks re-embedded per index run (the rest wait for the next run).
BACKFILL_BATCH = 256


class ScanEmbedder:
    """Wrap an embed callable for one index run.

    ``EmbedderUnavailable`` (raised only after the client's own bounded retries) is turned
    into ``None``, and the wrapper then stays down for the rest of the run so a dead
    endpoint costs one retry cycle instead of one per chunk.
    """

    def __init__(self, embed):
        self._embed = embed
        self.down = False

    def __call__(self, text):
        if self.down:
            return None
        try:
            return self._embed(text)
        except EmbedderUnavailable:
            self.down = True
            logger.warning("embedder unavailable; remaining chunks are left pending")
            return None


def backfill_pending(store, embedder, publish, limit=None):
    """Embed up to ``limit`` (default ``BACKFILL_BATCH``) pending chunks; return how many were completed.

    ``publish`` receives ``(id, path, heading, body, line, vector)`` rows and writes
    them to the vector store *before* SQLite marks them done, so a failure there leaves
    the chunks pending instead of silently missing from the vector store.
    """
    done = []
    for row in store.pending_embeddings(limit or BACKFILL_BATCH):
        vector = embedder(row["text"])
        if vector is None:
            break
        done.append((row, vector))
    if not done:
        return 0
    publish(
        [(r["id"], r["path"], r["heading"], r["body"], r["line"], vector) for r, vector in done]
    )
    store.complete_embeddings([(r["id"], vector) for r, vector in done])
    return len(done)


def finish_stats(stats, store, embedder, backfilled):
    """Record the embedding outcome of a run on its stats object and index metadata."""
    stats.backfilled = backfilled
    stats.pending_embeddings = store.pending_count()
    stats.embedder = EMBEDDER_UNAVAILABLE if embedder.down else EMBEDDER_OK
    store.set_index_metadata("embedder_state", stats.embedder)


def embedding_fields(stats):
    """Extra response keys; omitted entirely when nothing is degraded or pending."""
    if stats.embedder == EMBEDDER_OK and not stats.pending_embeddings and not stats.backfilled:
        return {}
    return {
        "embedder": stats.embedder,
        "pending_embeddings": stats.pending_embeddings,
        "backfilled": stats.backfilled,
    }
