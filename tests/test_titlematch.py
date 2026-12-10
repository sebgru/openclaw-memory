"""File-name (title) matching and promotion (synthetic fixtures only)."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from memory_store import crosslingual, server, titlematch
from memory_store.sqlite_store import SQLiteStore

CLEAN_ENV = {
    key: value
    for key, value in os.environ.items()
    if not key.startswith(("TITLE_", "NIMBLE_", "UNIFIED_FUSION", "CROSSLINGUAL_"))
}


def row(path, **kwargs):
    return {"id": path, "path": path, "text": "text " + path, "line": 1, **kwargs}


class ConceptTests(unittest.TestCase):
    def test_drops_stopwords_and_short_words(self):
        wanted = titlematch.concepts("Wo ist der Leasingvertrag für das Auto")
        self.assertEqual(wanted, [{"leasingvertrag"}, {"auto"}])
        self.assertEqual(titlematch.concepts("the of an"), [])

    def test_variant_adds_translated_spellings(self):
        variant = SimpleNamespace(translated=["lease->leasing", "contract->vertrag vereinbarung"])
        wanted = titlematch.concepts("lease contract", variant)
        self.assertEqual(wanted, [{"lease", "leasing"}, {"contract", "vertrag", "vereinbarung"}])

    def test_duplicates_collapse(self):
        self.assertEqual(titlematch.concepts("lease Lease LEASE"), [{"lease"}])

    def test_possessive_owner_is_dropped(self):
        # "wife's" loses the possessive suffix; "wife" stays as a concept.
        self.assertEqual(titlematch.concepts("my wife's passport"), [{"wife"}, {"passport"}])

    def test_variant_entries_without_a_source_are_ignored(self):
        variant = SimpleNamespace(translated=["leasing", "lease->leasing"])
        self.assertEqual(titlematch.concepts("lease", variant), [{"lease", "leasing"}])


class MatchTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, CLEAN_ENV, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_single_concept_needs_the_file_name(self):
        wanted = titlematch.concepts("Leasingvertrag")
        self.assertTrue(titlematch.is_title_match("docs/Auto/Leasingvertrag.md", wanted))
        self.assertTrue(titlematch.is_title_match("docs/Leasingvertrag_2024.md", wanted))
        # Folder-only mention is not a file-name match.
        self.assertFalse(titlematch.is_title_match("Leasingvertrag/notes.md", wanted))

    def test_two_concepts_need_two_matches_with_one_in_the_name(self):
        wanted = titlematch.concepts("insurance contract")
        self.assertTrue(titlematch.is_title_match("docs/insurance/contract.md", wanted))
        self.assertTrue(titlematch.is_title_match("insurance contract 2024.md", wanted))
        # One generic word alone must not promote a file.
        self.assertFalse(titlematch.is_title_match("docs/other/contract.md", wanted))
        self.assertFalse(titlematch.is_title_match("docs/insurance/readme.md", wanted))

    def test_prefix_match_only_for_long_spellings(self):
        long_wanted = titlematch.concepts("Leasing")
        short_wanted = titlematch.concepts("lea")
        self.assertTrue(titlematch.is_title_match("Leasingvertrag.md", long_wanted))
        self.assertFalse(titlematch.is_title_match("Leasingvertrag.md", short_wanted))

    def test_compound_flag_matches_inside_german_compounds(self):
        wanted = titlematch.concepts("Leasing")
        self.assertFalse(titlematch.is_title_match("Privatleasing.md", wanted))
        with patch.dict(os.environ, {"TITLE_COMPOUND": "1"}):
            self.assertTrue(titlematch.is_title_match("Privatleasing.md", wanted))
        # Short spellings never match infix, even with the flag.
        with patch.dict(os.environ, {"TITLE_COMPOUND": "1"}):
            self.assertFalse(
                titlematch.is_title_match("Privatleasing.md", titlematch.concepts("rat"))
            )

    def test_translated_spelling_matches_german_file_name(self):
        variant = SimpleNamespace(translated=["birth->geburt", "certificate->urkunde"])
        wanted = titlematch.concepts("birth certificate", variant)
        with patch.dict(os.environ, {"TITLE_COMPOUND": "1"}):
            self.assertTrue(titlematch.is_title_match("docs/Geburtsurkunde.pdf.md", wanted))
        self.assertFalse(titlematch.is_title_match("docs/Geburtsurkunde.pdf.md", wanted))

    def test_flags_default_off(self):
        self.assertFalse(titlematch.promote_enabled())
        self.assertFalse(titlematch.compound_enabled())
        with patch.dict(os.environ, {"TITLE_PROMOTE": "on", "TITLE_COMPOUND": "true"}):
            self.assertTrue(titlematch.promote_enabled())
            self.assertTrue(titlematch.compound_enabled())

    def test_explicit_off_value_beats_the_default(self):
        with patch.dict(os.environ, {"TITLE_PROMOTE": "off", "TITLE_COMPOUND": "no"}):
            self.assertFalse(titlematch.promote_enabled())
            self.assertFalse(titlematch.compound_enabled())

    def test_invalid_numeric_override_falls_back_to_the_default(self):
        with patch.dict(os.environ, {"TITLE_PROMOTE_MAX": "nope"}):
            self.assertEqual(titlematch._int("TITLE_PROMOTE_MAX", 7), 7)

    def test_no_concepts_never_matches(self):
        self.assertFalse(titlematch.is_title_match("docs/anything.md", []))


class PromoteTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, CLEAN_ENV, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.wanted = titlematch.concepts("Verbraucherdarlehen")

    def paths(self, rows):
        return [r["path"] for r in rows]

    def test_moves_file_name_match_to_rank_three(self):
        rows = [row(f"n{i}.md") for i in range(6)]
        rows.insert(5, row("docs/Verbraucherdarlehen.md", fusion_debug={}))
        out = titlematch.promote(rows, self.wanted)
        self.assertEqual(self.paths(out)[2], "docs/Verbraucherdarlehen.md")
        self.assertEqual(len(out), len(rows))
        self.assertEqual(out[2]["fusion_debug"]["title_match"], {"from_rank": 6, "to_rank": 3})

    def test_rows_already_in_top_slots_stay(self):
        rows = [row("docs/Verbraucherdarlehen.md"), row("a.md"), row("b.md"), row("c.md")]
        self.assertEqual(titlematch.promote(rows, self.wanted), rows)

    def test_moves_are_bounded(self):
        rows = [row(f"n{i}.md") for i in range(5)]
        rows += [row(f"docs/Verbraucherdarlehen_{i}.md") for i in range(4)]
        out = titlematch.promote(rows, self.wanted)
        self.assertEqual(
            self.paths(out)[2:4], ["docs/Verbraucherdarlehen_0.md", "docs/Verbraucherdarlehen_1.md"]
        )
        # Only two moved; the remaining matches keep their relative position.
        self.assertEqual(
            self.paths(out)[-2:], ["docs/Verbraucherdarlehen_2.md", "docs/Verbraucherdarlehen_3.md"]
        )
        with patch.dict(os.environ, {"TITLE_PROMOTE_MAX": "1"}):
            out = titlematch.promote(rows, self.wanted)
        self.assertEqual(self.paths(out).index("docs/Verbraucherdarlehen_0.md"), 2)
        self.assertEqual(self.paths(out).index("docs/Verbraucherdarlehen_1.md"), 6)

    def test_scan_window_and_rank_overrides(self):
        rows = [row(f"n{i}.md") for i in range(40)] + [row("docs/Verbraucherdarlehen.md")]
        self.assertEqual(titlematch.promote(rows, self.wanted), rows)  # beyond scan=30
        with patch.dict(os.environ, {"TITLE_PROMOTE_SCAN": "50", "TITLE_PROMOTE_RANK": "1"}):
            out = titlematch.promote(rows, self.wanted)
        self.assertEqual(out[0]["path"], "docs/Verbraucherdarlehen.md")

    def test_no_concepts_or_no_match_is_a_no_op(self):
        rows = [row("a.md"), row("b.md")]
        self.assertEqual(titlematch.promote(rows, []), rows)
        self.assertEqual(titlematch.promote(rows, self.wanted), rows)

    def test_input_is_not_mutated(self):
        rows = [row(f"n{i}.md") for i in range(5)] + [row("docs/Verbraucherdarlehen.md")]
        before = list(rows)
        titlematch.promote(rows, self.wanted)
        self.assertEqual(rows, before)


class ServerHookTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, {**CLEAN_ENV, "UNIFIED_FUSION_MODE": "rrf"}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.store = SQLiteStore()
        self.addCleanup(self.store.close)
        # Notes that mention the term many times outrank the file that carries it as a name.
        for index in range(6):
            path = f"notes/mention-{index}.md"
            text = "darlehen vertrag " * (8 - index)
            self.store.upsert_file(path, "d", [(path, "H", text, 1)])
        path = "documents/Kredit/Verbraucherdarlehen.md"
        self.store.upsert_file(path, "d", [(path, "H", "darlehen", 1)])
        for name, value in (
            ("store", self.store),
            ("vector_store", None),
            ("archive_store", None),
            ("documents_store", None),
            ("nimble_rerank", lambda query, rows: rows),
        ):
            patcher = patch.object(server, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def search(self):
        results, *_ = server.unified_search_with_coverage(
            "darlehen", 10, "main", "tool", debug=True
        )
        return [r["path"] for r in results]

    def test_off_by_default_and_promoted_when_enabled(self):
        target = "documents/Kredit/Verbraucherdarlehen.md"
        baseline = self.search()
        self.assertIn(target, baseline)
        self.assertGreater(baseline.index(target), 2)
        # The file name only carries the term inside a German compound: needs TITLE_COMPOUND.
        with patch.dict(os.environ, {"TITLE_PROMOTE": "1"}):
            self.assertEqual(self.search(), baseline)
        with patch.dict(os.environ, {"TITLE_PROMOTE": "1", "TITLE_COMPOUND": "1"}):
            promoted = self.search()
        self.assertLessEqual(promoted.index(target), 2)
        self.assertEqual(sorted(promoted), sorted(baseline))

    def test_legacy_mode_is_untouched(self):
        with patch.dict(os.environ, {"UNIFIED_FUSION_MODE": "legacy", "TITLE_PROMOTE": "1"}):
            with patch.object(server.titlematch, "promote") as promote:
                server.unified_search_with_coverage("darlehen", 5, "main", "tool")
        promote.assert_not_called()


class ServerHookVariantTests(unittest.TestCase):
    """The cross-lingual variant's translated spellings also drive title promotion."""

    TARGET = "documents/Finanzen/Darlehen.md"

    def setUp(self):
        patcher = patch.dict(os.environ, {**CLEAN_ENV, "UNIFIED_FUSION_MODE": "rrf"}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.store = SQLiteStore()
        self.addCleanup(self.store.close)
        # English notes mention the term often; the German-named file mentions it once.
        for index in range(6):
            path = f"notes/mention-{index}.md"
            self.store.upsert_file(path, "d", [(path, "H", "loan terms " * (8 - index), 1)])
        self.store.upsert_file(self.TARGET, "d", [(self.TARGET, "H", "loan", 1)])
        variant = crosslingual.QueryVariant(
            text="darlehen", source="en", target="de", translated=["loan->darlehen"]
        )
        for target, name, value in (
            (server, "store", self.store),
            (server, "vector_store", None),
            (server, "archive_store", None),
            (server, "documents_store", None),
            (server, "nimble_rerank", lambda query, rows: rows),
            (server.crosslingual, "query_variant", lambda query: variant),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def search(self):
        results, *_ = server.unified_search_with_coverage("loan", 10, "main", "tool", debug=True)
        return [r["path"] for r in results]

    def test_translated_spelling_promotes_file_name_match(self):
        baseline = self.search()
        self.assertIn(self.TARGET, baseline)
        self.assertGreater(baseline.index(self.TARGET), 2)
        with patch.dict(os.environ, {"TITLE_PROMOTE": "1"}):
            promoted = self.search()
        self.assertLessEqual(promoted.index(self.TARGET), 2)
        self.assertEqual(sorted(promoted), sorted(baseline))

    def test_without_variant_the_query_words_alone_do_not_match(self):
        with patch.object(server.crosslingual, "query_variant", lambda query: None):
            baseline = self.search()
            with patch.dict(os.environ, {"TITLE_PROMOTE": "1"}):
                self.assertEqual(self.search(), baseline)
        self.assertGreater(baseline.index(self.TARGET), 2)


if __name__ == "__main__":
    unittest.main()
