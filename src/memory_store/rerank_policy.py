"""Post-rerank ordering policy: sources before conversation transcripts.

The Nimble reranker judges one (query, candidate) pair at a time. A transcript
chunk that quotes the question ("an echo") looks like near-perfect evidence to
such a judge, although it usually holds the question and not the answer. The
fused ranking already prefers sources through a small tier rank offset, but
that offset acts before the reranker and cannot stop a rerank flip. This module
applies the preference after the reranker, on the reranker's own scale.

``RERANK_SOURCE_MARGIN`` (fix A, default ``0.10``; ``0``/``off`` disables)
    Memory, artifact and document rows get ``margin`` added to their rerank
    score before sorting. A conversation row (``archive``/``session``) must
    therefore beat a source row by more than the margin to rank above it.
    Answer-bearing guard: a conversation row that the reranker scores at least
    ``RERANK_ANSWER_MIN_SCORE`` (default ``0.9``) gets the same margin, so a
    clearly answer-bearing earlier discussion is never demoted below a weaker
    source row. A verbatim echo of the query (``exact_match``) never counts as
    answer-bearing. Rows the reranker could not score (negative score) are
    left unchanged.

``RERANK_TRANSCRIPT_ECHO_GUARD`` (fix B, default on; ``0`` disables)
    A conversation row whose text contains the whole query verbatim
    (``exact_match``) is treated as an echo of the question, not as evidence:
    1. it is never pinned ahead of the reranked pool (memory and document
       exact matches stay pinned);
    2. its rerank score is lowered by ``RERANK_TRANSCRIPT_ECHO_PENALTY``
       (default ``0.10``, clamp ``[0, 0.5]``). Together with fix A a source row
       beats an echo unless the echo scores more than margin + penalty higher.
    The echo stays in the pool and keeps its reranker score on the same scale,
    so an echo that the reranker clearly prefers can still rank first.

With ``RERANK_SOURCE_MARGIN=0`` and ``RERANK_TRANSCRIPT_ECHO_GUARD=0`` the
reranked order is exactly the plain score order of v1.39.0.
"""

import math
import os

CONVERSATION_SOURCES = frozenset({"archive", "session"})
DEFAULT_MARGIN = 0.10
MAX_MARGIN = 0.5
DEFAULT_ANSWER_MIN_SCORE = 0.9
DEFAULT_ECHO_PENALTY = 0.10
_OFF = {"0", "false", "no", "off"}


def _float(name: str, default: float, low: float, high: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    if raw.strip().lower() in _OFF:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value):
        return default
    return min(high, max(low, value))


def source_margin() -> float:
    """Rerank-score margin by which sources beat conversation rows (0 = off)."""
    return _float("RERANK_SOURCE_MARGIN", DEFAULT_MARGIN, 0.0, MAX_MARGIN)


def answer_min_score() -> float:
    """Rerank score from which a non-echo conversation row counts as answer-bearing."""
    return _float("RERANK_ANSWER_MIN_SCORE", DEFAULT_ANSWER_MIN_SCORE, 0.0, 1.0)


def echo_guard_enabled() -> bool:
    raw = os.getenv("RERANK_TRANSCRIPT_ECHO_GUARD")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in _OFF


def echo_penalty() -> float:
    """Score penalty for transcript echoes (0 when the echo guard is off)."""
    if not echo_guard_enabled():
        return 0.0
    return _float("RERANK_TRANSCRIPT_ECHO_PENALTY", DEFAULT_ECHO_PENALTY, 0.0, MAX_MARGIN)


def is_conversation(item: dict) -> bool:
    return item.get("source") in CONVERSATION_SOURCES


def is_echo(item: dict) -> bool:
    """A transcript row that contains the whole query verbatim."""
    return is_conversation(item) and bool(item.get("exact_match"))


def answer_bearing(item: dict, score: float) -> bool:
    """Guard: a conversation row the reranker clearly rates as an answer.

    A verbatim echo of the query (``exact_match``) never qualifies, because a
    pointwise reranker rates the quoted question itself as near-perfect.
    """
    return is_conversation(item) and not item.get("exact_match") and score >= answer_min_score()


def effective_scores(selected: list[dict], scores: list[float]) -> list[float]:
    margin, penalty = source_margin(), echo_penalty()
    out = []
    for item, score in zip(selected, scores, strict=True):
        if score < 0:
            out.append(score)
        elif not is_conversation(item) or answer_bearing(item, score):
            out.append(score + margin)
        elif is_echo(item):
            out.append(score - penalty)
        else:
            out.append(score)
    return out


def order(selected: list[dict], scores: list[float]) -> list[dict]:
    """Reranked order of ``selected`` (fused order) under the policy; annotates debug rows."""
    effective = effective_scores(selected, scores)
    ranked = sorted(range(len(selected)), key=lambda i: (-effective[i], i))
    for i, item in enumerate(selected):
        debug = item.get("fusion_debug")
        if isinstance(debug, dict):
            debug["rerank_score"] = round(scores[i], 4)
            if effective[i] != scores[i]:
                debug["rerank_effective"] = round(effective[i], 4)
    return [selected[i] for i in ranked]
