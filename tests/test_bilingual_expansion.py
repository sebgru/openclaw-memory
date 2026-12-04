import os
import unittest
from unittest.mock import patch

from memory_store.sqlite_store import SQLiteStore, _lexical_terms


class BilingualExpansionTests(unittest.TestCase):
    def test_terms_are_deterministic_exact_and_deduplicated(self):
        self.assertEqual(
            _lexical_terms("Rechnung INVOICE Rechnung Vertrag", True),
            ["Rechnung", "INVOICE", "Rechnung", "Vertrag", "contract"],
        )
        self.assertEqual(
            _lexical_terms("Rechnungen invoice-extra", True), ["Rechnungen", "invoice-extra"]
        )

    def test_opt_in_bidirectional_and_default_off(self):
        with patch.dict(os.environ, {}, clear=True):
            store = SQLiteStore(enable_fuzzy=False)
        try:
            store.upsert_file("de", "d", [("de", "", "Rechnung", 1)])
            store.upsert_file("en", "e", [("en", "", "invoice", 1)])
            self.assertEqual([row["id"] for row in store.search("Rechnung")], ["de"])
            store.bilingual_expansion = True
            self.assertEqual({row["id"] for row in store.search("Rechnung")}, {"de", "en"})
            self.assertEqual({row["id"] for row in store.search("INVOICE")}, {"de", "en"})
            self.assertEqual([row["id"] for row in store.search_exact("Rechnung")], ["de"])
        finally:
            store.close()

    def test_fts_operators_are_not_interpreted_as_syntax(self):
        store = SQLiteStore(enable_fuzzy=False, bilingual_expansion=True)
        try:
            store.upsert_file("de", "d", [("de", "", "Rechnung", 1)])
            for query in [
                'invoice OR "contract"',
                "invoice NEAR(a b)",
                "invoice *",
                '"',
                "invoice:foo",
            ]:
                with self.subTest(query=query):
                    store.search(query)
        finally:
            store.close()

    def test_environment_opt_in_and_explicit_override(self):
        with patch.dict(os.environ, {"LEXICAL_BILINGUAL_EXPANSION": "true"}):
            enabled = SQLiteStore(enable_fuzzy=False)
            disabled = SQLiteStore(enable_fuzzy=False, bilingual_expansion=False)
        try:
            self.assertTrue(enabled.bilingual_expansion)
            self.assertFalse(disabled.bilingual_expansion)
        finally:
            enabled.close()
            disabled.close()
