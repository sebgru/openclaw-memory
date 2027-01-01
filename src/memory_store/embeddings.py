import hashlib
import json
import logging
import math
import os
import re
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

logger = logging.getLogger("memory_store.embeddings")


def hash_embedding(text: str, dimensions: int = 128) -> list[float]:
    """Deterministic, dependency-free baseline embedding."""
    if dimensions < 8:
        raise ValueError("dimensions must be at least 8")
    vector = [0.0] * dimensions
    for token in re.findall(r"\w+", text.lower()):
        digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        vector[index] += 1.0 if digest[4] & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def validate_vector(vector: list[float], dimensions: int) -> None:
    """Raise ValueError if a vector is malformed (wrong size, NaN, Inf)."""
    if len(vector) != dimensions:
        raise ValueError(f"embedding dimensions {len(vector)} do not match configured {dimensions}")
    for i, v in enumerate(vector):
        if not math.isfinite(v):
            raise ValueError(f"embedding contains non-finite value at index {i}: {v!r}")


class EmbedderUnavailable(RuntimeError):
    """The configured embedding endpoint could not produce a valid vector."""


def _nonnegative_env(name: str) -> float:
    try:
        value = float(os.getenv(name, "0"))
        return value if math.isfinite(value) and value >= 0 else 0.0
    except ValueError:
        return 0.0


class EmbeddingClient:
    """OpenAI-compatible embedding endpoint, with an offline deterministic fallback."""

    MAX_RETRIES = 3
    RETRY_BACKOFF = 0.5  # seconds; doubles each attempt

    def __init__(self, url=None, model="default", dimensions=128, timeout=10):
        self.url, self.model, self.dimensions, self.timeout = url, model, dimensions, timeout
        self.index_pause_factor = _nonnegative_env("EMBEDDING_INDEX_PAUSE_FACTOR")
        self.index_pause_max = _nonnegative_env("EMBEDDING_INDEX_PAUSE_MAX_SECONDS")

    def embed(self, text):
        """Embed for indexing.

        As with ``embed_query``, with an endpoint configured failure raises
        ``EmbedderUnavailable`` rather than returning hash vectors, which would be stored
        next to real embeddings in a different vector space. Index callers catch it and
        leave the chunk pending (see ``memory_store.pending``).
        """
        return self._embed(text, indexing=True)

    def embed_query(self, text):
        """Embed a search query, never substituting hash vectors for a configured endpoint.

        With no ``url`` the hash embedding is the configured (offline) embedder and is
        returned as is. When a ``url`` is configured but every attempt fails, raise
        ``EmbedderUnavailable`` so callers can drop the dense lane instead of mixing hash
        vectors into a ranking against real embeddings.
        """
        return self._embed(text, indexing=False)

    def _embed(self, text, indexing):
        if not self.url:
            return hash_embedding(text, self.dimensions)
        for attempt in range(self.MAX_RETRIES):
            try:
                start = time.monotonic()
                vector = self._fetch(text)
                validate_vector(vector, self.dimensions)
                if indexing and attempt == 0 and self.index_pause_factor and self.index_pause_max:
                    pause = min(
                        (time.monotonic() - start) * self.index_pause_factor, self.index_pause_max
                    )
                    if pause > 0:
                        time.sleep(pause)
                return vector
            except (URLError, OSError, ValueError, KeyError) as exc:
                if attempt < self.MAX_RETRIES - 1:
                    delay = self.RETRY_BACKOFF * (2**attempt)
                    logger.warning(
                        "embedding attempt %d/%d failed (%s); retrying in %.1fs",
                        attempt + 1,
                        self.MAX_RETRIES,
                        type(exc).__name__,
                        delay,
                    )
                    time.sleep(delay)
        logger.warning("embedding service unavailable after %d attempts", self.MAX_RETRIES)
        raise EmbedderUnavailable("embedding service unavailable")

    def _fetch(self, text):
        request = Request(
            self.url,
            data=json.dumps({"model": self.model, "input": [text]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=self.timeout) as response:
            payload = json.load(response)
        # Accept both OpenAI-compatible `{data: [{embedding: [...] }]}` and
        # Ollama `/api/embed` `{embeddings: [[...]]}` responses.
        vector = payload.get("data", [{}])[0].get("embedding") if payload.get("data") else None
        if vector is None:
            vector = payload["embeddings"][0]
        return list(vector)
