import os
import unittest
from unittest.mock import patch

from memory_store.sqlite_store import SQLiteStore, _content_terms, filler_stopwords_enabled

ON = {"LEXICAL_FILLER_STOPWORDS": "1"}


class ContentTermTests(unittest.TestCase):
    def test_filler_is_dropped_and_hyphenated_tokens_stay_whole(self):
        self.assertEqual(
            _content_terms(["the", "earlier", "loan-rate", "review", "we", "did"]),
            (["earlier", "loan-rate", "review"], True),
        )

    def test_edge_punctuation_is_stripped_and_german_filler_dropped(self):
        self.assertEqual(
            _content_terms(["wie", "viel", "haben", "wir", "für", "Gartenbank", "gezahlt?"]),
            (["Gartenbank", "gezahlt"], True),
        )

    def test_short_query_keeps_original_terms(self):
        self.assertEqual(
            _content_terms(["what", "is", "Zephyr?"]), (["what", "is", "Zephyr?"], False)
        )
        self.assertEqual(
            _content_terms(["der", "Alpha-Beta"]),
            (["der", "Alpha-Beta"], False),
        )

    def test_query_without_filler_is_unchanged(self):
        self.assertEqual(_content_terms(["Orion", "ledger"]), (["Orion", "ledger"], False))

    def test_edge_punctuation_only_tokens_are_ignored(self):
        self.assertEqual(
            _content_terms(["what", "?", "Orion", "ledger"]), (["Orion", "ledger"], True)
        )

    def test_flag_is_off_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(filler_stopwords_enabled())
        for value in ("1", "true", "YES", " on "):
            with patch.dict(os.environ, {"LEXICAL_FILLER_STOPWORDS": value}):
                self.assertTrue(filler_stopwords_enabled())
        with patch.dict(os.environ, {"LEXICAL_FILLER_STOPWORDS": "0"}):
            self.assertFalse(filler_stopwords_enabled())


class FillerSearchTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore(enable_fuzzy=False)
        chunks = {
            "loan": "Loan rate review versus an index fund.",
            "noise1": "We did the earlier steps and the rest of the day we did nothing.",
            "noise2": "The meeting we did earlier was about the weather and the trip.",
            "noise3": "What is the plan? It is my turn and the plan is mine.",
            "birth": "Place of birth: Examplestadt",
        }
        for key, body in chunks.items():
            self.store.upsert_file(key, key, [(key, "", body, 1)])

    def tearDown(self):
        self.store.close()

    def ids(self, query):
        return [row["id"] for row in self.store.search(query, 3)]

    def test_default_off_matches_filler_only_chunks(self):
        with patch.dict(os.environ, {}, clear=True):
            rows = [
                row["id"] for row in self.store.search("the earlier loan-rate review we did", 10)
            ]
        self.assertIn("noise3", rows)

    def test_flag_drops_filler_only_chunks(self):
        with patch.dict(os.environ, ON):
            rows = [
                row["id"] for row in self.store.search("the earlier loan-rate review we did", 10)
            ]
        self.assertEqual(rows[0], "loan")
        self.assertNotIn("noise3", rows)

    def test_flag_promotes_content_match(self):
        with patch.dict(os.environ, ON):
            self.assertEqual(self.ids("the earlier loan-rate review we did")[0], "loan")
            self.assertEqual(self.ids("what is my place of birth?")[0], "birth")

    def test_flag_falls_back_when_content_terms_match_nothing(self):
        with patch.dict(os.environ, ON):
            rows = self.ids("what is the Quasar Nebula")
        self.assertIn("noise3", rows)

    def test_flag_keeps_short_queries_and_empty_results(self):
        with patch.dict(os.environ, ON):
            short_on = self.ids("the Zephyr")
            self.assertEqual(self.ids("Quasar Nebula"), [])
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(short_on, self.ids("the Zephyr"))
