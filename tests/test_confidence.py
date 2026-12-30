"""Meaningful lexical evidence for the low-confidence flag (synthetic data)."""

import tempfile
import unittest
from pathlib import Path

from memory_store import confidence, server
from memory_store.sqlite_store import SQLiteStore


class FakeStore:
    """Reports document frequencies for a small imaginary corpus."""

    def __init__(self, frequencies, total=1000):
        self.frequencies, self.total = frequencies, total

    def term_document_counts(self, groups):
        return self.total, [max(self.frequencies.get(w, 0) for w in group) for group in groups]


class BrokenStore:
    def term_document_counts(self, groups):
        raise RuntimeError("locked")


def row(text, **kwargs):
    return {
        "source": "memory",
        "path": "notes.md",
        "heading": "Notes",
        "text": text,
        "lexical_evidence": 2.0,
        "semantic_similarity": 0.4,
        "exact_match": False,
        **kwargs,
    }


STORE = FakeStore({"meeting": 300, "colour": 40, "color": 40, "invoice": 100})


class ConfidenceTests(unittest.TestCase):
    def low(self, query, rows, stores=(STORE,)):
        return server.is_low_confidence(rows, query, stores)

    def test_common_word_alone_is_not_evidence(self):
        query = "what was the zorblax meeting"
        self.assertTrue(self.low(query, [row("Weekly meeting agenda")]))
        self.assertFalse(self.low(query, [row("Zorblax meeting agenda")]))

    def test_rare_word_alone_is_evidence(self):
        self.assertFalse(self.low("wann war das zorblax meeting", [row("Zorblax was set up")]))

    def test_function_words_carry_no_weight(self):
        self.assertEqual(confidence.content_terms("Was ist das für ein Gerät?"), ["Gerät"])
        self.assertTrue(self.low("what is the zorblax", [row("what is the meaning")]))
        # A query made of function words alone keeps the plain lexical rule.
        self.assertFalse(self.low("what was it", [row("what was it")]))

    def test_translation_and_plural_count_as_the_word(self):
        self.assertFalse(self.low("colour", [row("colour chart")]))
        self.assertFalse(self.low("invoices", [row("one invoice")]))
        self.assertFalse(self.low("Rechnung", [row("the invoice arrived")]))

    def test_path_and_heading_count(self):
        self.assertFalse(self.low("zorblax", [row("see above", path="projects/zorblax.md")]))

    def test_exact_match_and_semantic_floor_still_suppress(self):
        query = "zorblax warranty"
        self.assertFalse(self.low(query, [row("unrelated", exact_match=True)]))
        self.assertFalse(self.low(query, [row("unrelated", semantic_similarity=0.6)]))

    def test_transcript_quoting_the_question_is_ignored(self):
        query = "how long is the zorblax warranty"
        echo = row(query, source="archive", exact_match=True, semantic_similarity=0.9)
        self.assertTrue(self.low(query, [echo, row("warranty of something")]))
        # Short queries are ordinary mentions, and source documents are never echoes.
        self.assertFalse(self.low("zorblax warranty", [{**echo, "text": "zorblax warranty"}]))
        self.assertFalse(self.low(query, [{**echo, "source": "memory"}]))

    def test_without_statistics_words_weigh_equally(self):
        query = "zorblax warranty extension"
        for stores in ((), (BrokenStore(),), (object(),)):
            self.assertTrue(self.low(query, [row("warranty")], stores))
            self.assertFalse(self.low(query, [row("warranty extension")], stores))

    def test_without_query_any_lexical_hit_counts(self):
        self.assertFalse(server.is_low_confidence([row("unrelated")]))

    def test_store_counts_chunks_containing_any_variant(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteStore(Path(directory) / "memory.db", 8)
            self.assertEqual(store.term_document_counts([("colour",)]), (0, [0]))
            store.upsert_file(
                "a.md", "digest", [("1", "H", "colour chart", 1), ("2", "H", "a Farbe", 2)]
            )
            total, counts = store.term_document_counts([("colour", "farbe"), ('zor"blax',)])
            self.assertEqual((total, counts), (2, [2, 0]))
