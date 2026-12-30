"""Decide whether lexical hits are meaningful evidence for a query.

Almost every question shares some ordinary word with some chunk, so a lexical
hit alone says nothing. A row counts as evidence only when the query's content
words it contains carry more than half of the query's total word weight. The
weight is the inverse document frequency in the searched stores, so rare words
(names, products, identifiers) dominate, and a word that exists nowhere weighs
the most. German and English words also match their lexicon translation.
"""

from __future__ import annotations

import math
import re

from . import crosslingual
from .doc_metadata import _STOPWORDS_RU
from .rerank_policy import is_conversation

CONTENT_SHARE = 0.5
# A transcript row quoting a question of at least this many words is an echo of
# the question; shorter queries (a name, a model number) are ordinary mentions.
ECHO_MIN_WORDS = 4

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = frozenset(
    crosslingual.fold(word)
    for word in (crosslingual.STOPWORDS_DE | crosslingual.STOPWORDS_EN | set(_STOPWORDS_RU))
)


def content_terms(query: str) -> list[str]:
    """Distinct query words that are not function words."""
    terms: dict[str, str] = {}
    for raw in _WORD.findall(str(query or "")):
        key = crosslingual.fold(raw)
        if len(key) >= 2 and key not in _STOPWORDS:
            terms.setdefault(key, raw)
    return list(terms.values())


def is_transcript_echo(query: str, item: dict) -> bool:
    """A conversation row that merely quotes the question."""
    return (
        is_conversation(item)
        and bool(item.get("exact_match"))
        and len(str(query).split()) >= ECHO_MIN_WORDS
    )


def _variants(term: str) -> tuple[str, ...]:
    """The word itself plus its German/English lexicon translations."""
    key = crosslingual.fold(term)
    translated = [*crosslingual.DE_TO_EN.get(key, ()), *crosslingual.EN_TO_DE.get(key, ())]
    return tuple(dict.fromkeys([term.lower(), term.casefold(), *translated]))


def _weights(groups: list[tuple[str, ...]], stores) -> list[float]:
    total = 0
    frequencies = [0] * len(groups)
    for store in stores:
        count = getattr(store, "term_document_counts", None)
        if count is None:
            continue
        try:
            size, found = count(groups)
        except Exception:  # A failed statistic must never fail a search.
            continue
        total += size
        frequencies = [a + b for a, b in zip(frequencies, found, strict=True)]
    if not total:
        return [1.0] * len(groups)
    return [math.log(1 + (total - min(df, total) + 0.5) / (df + 0.5)) for df in frequencies]


def _contains(variants: tuple[str, ...], text: str, words: set[str]) -> bool:
    for variant in variants:
        needle = crosslingual.fold(variant)
        if needle in words or (len(needle) >= 4 and needle in text):
            return True
        # Plural and inflected query words: "invoices" also matches "invoice".
        if len(needle) > 5 and any(needle[:-cut] in words for cut in (1, 2)):
            return True
    return False


def has_meaningful_match(query: str, rows: list[dict], stores=()) -> bool:
    """True when one of the lexically matched ``rows`` covers the query's content."""
    if not rows:
        return False
    groups = [_variants(term) for term in content_terms(query)]
    if not groups:
        return True  # Only function words: nothing to judge, keep the lexical hit.
    weights = _weights(groups, stores)
    needed = CONTENT_SHARE * sum(weights)
    for row in rows:
        text = crosslingual.fold(
            " ".join(str(row.get(field) or "") for field in ("path", "heading", "text"))
        )
        words = set(_WORD.findall(text))
        found = sum(
            w for group, w in zip(groups, weights, strict=True) if _contains(group, text, words)
        )
        if found > needed:
            return True
    return False
