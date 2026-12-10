import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from memory_store.chunker import chunk_markdown
from memory_store.indexer import Indexer
from memory_store.sqlite_store import SQLiteStore


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = SQLiteStore()

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_chunking_preserves_headings(self):
        chunks = chunk_markdown("# One\nalpha\n\n## Two\nbeta")
        self.assertEqual([c.heading for c in chunks], ["One", "Two"])

    def test_incremental_and_removal(self):
        file = self.root / "a.md"
        file.write_text("# Topic\nhello world")
        self.assertEqual(
            Indexer(self.root, self.store).scan().as_dict(),
            {"added": 1, "changed": 0, "removed": 0, "unchanged": 0},
        )
        self.assertEqual(Indexer(self.root, self.store).scan().unchanged, 1)
        self.assertTrue(self.store.search("hello"))
        file.unlink()
        self.assertEqual(Indexer(self.root, self.store).scan().removed, 1)
        self.assertFalse(self.store.search("hello"))

    def test_search_exact_uses_bounded_fts_term_intersection(self):
        self.store.upsert_file(
            "invoice.md", "digest", [("target", "Receipt", "Acme RCV-Z4200QXAB invoice", 1)]
        )
        self.store.upsert_file(
            "overview.md", "other", [("generic", "Overview", "Acme receiver overview", 1)]
        )
        results = self.store.search_exact("Acme RCV-Z4200QXAB", limit=500)
        self.assertEqual([row["id"] for row in results], ["target"])

    def test_fuzzy_search_recovers_german_typo_and_remains_separate(self):
        self.store.upsert_file(
            "sessions/mat.md",
            "digest",
            [("mat", "Telegram", "fyssmatte Z7 fahrerseite hinten", 4)],
        )
        rows = self.store.search_fuzzy("die fussmatte Z7", limit=5)
        self.assertEqual([row["path"] for row in rows], ["sessions/mat.md"])
        self.assertTrue(rows[0]["fuzzy_match"])
        lexical = self.store.search("die fussmatte Z7")
        self.assertEqual([row["path"] for row in lexical], ["sessions/mat.md"])
        self.assertLess(lexical[0]["score"], 0.01)  # only the exact Z7 token matched
        self.store.delete_file("sessions/mat.md")
        self.assertEqual(self.store.search_fuzzy("die fussmatte Z7"), [])

    def test_fuzzy_search_negative_controls(self):
        for path, text in [
            ("steuer.md", "Steuererklaerung Abgabe Finanzamt"),
            ("yoga.md", "Matte Yoga Training Fitness"),
            ("acme.md", "ACME Z7 elektrische Heckklappe"),
        ]:
            self.store.upsert_file(path, "digest", [(path, "H", text, 1)])
        # Unrelated query, exact-word hit, and a merely similar-looking word
        # must not produce fuzzy candidates.
        self.assertEqual(self.store.search_fuzzy("weather forecast tomorrow"), [])
        self.assertEqual(self.store.search_fuzzy("Steuererklaerung Abgabe"), [])
        self.assertEqual(self.store.search_fuzzy("Matratze kaufen"), [])

    def test_fuzzy_bmw_and_matte_negatives_do_not_match_target_query(self):
        for path, text in [
            ("yoga.md", "Matte Yoga Training Fitness"),
            ("acme.md", "ACME Z7 elektrische Heckklappe Ladekante"),
            ("mat.md", "fyssmatte Z7 fahrerseite hinten"),
        ]:
            self.store.upsert_file(path, "digest", [(path, "H", text, 1)])
        rows = self.store.search_fuzzy("die fussmatte Z7", limit=5)
        self.assertEqual([row["path"] for row in rows], ["mat.md"])
        self.assertEqual(self.store.search_fuzzy("Matratze kaufen"), [])

    def test_fuzzy_index_stays_consistent_on_upsert_replace_and_delete(self):
        def trigram_ids():
            return {r[0] for r in self.store.db.execute("SELECT id FROM chunks_trigram")}

        self.store.upsert_file("a.md", "d1", [("a1", "H", "fyssmatte alt", 1)])
        self.store.upsert_file("a.md", "d2", [("a2", "H", "Heckklappe neu", 1)])
        self.assertEqual(trigram_ids(), {"a2"})
        self.assertEqual(self.store.search_fuzzy("fussmatte"), [])
        self.store.upsert_file_precomputed("b.md", "d3", [("b1", "H", "fyssmatte b", 1, [0.0])])
        self.assertEqual(trigram_ids(), {"a2", "b1"})
        self.store.upsert_file_precomputed("b.md", "d4", [("b2", "H", "Heckklappe", 1, [0.0])])
        self.assertEqual(trigram_ids(), {"a2", "b2"})
        self.store.delete_file("a.md")
        self.store.delete_file("b.md")
        self.assertEqual(trigram_ids(), set())

    def test_fuzzy_index_backfills_existing_database(self):
        path = self.root / "legacy.db"
        legacy = SQLiteStore(path, enable_fuzzy=False)
        legacy.upsert_file("mat.md", "d", [("m", "H", "fyssmatte Z7", 1)])
        legacy.close()
        upgraded = SQLiteStore(path)
        rows = upgraded.search_fuzzy("fussmatte")
        self.assertEqual([r["path"] for r in rows], ["mat.md"])
        upgraded.close()
        reopened = SQLiteStore(path)  # backfill must be idempotent
        try:
            count = reopened.db.execute("SELECT COUNT(*) FROM chunks_trigram").fetchone()[0]
            self.assertEqual(count, 1)
        finally:
            reopened.close()

    def test_fuzzy_rejects_german_inflections_but_accepts_typos(self):
        from memory_store.sqlite_store import _fold, _is_typo_variant

        for token, word in [
            ("rechnung", "Rechnungen"),
            ("projekt", "Projekte"),
            ("termin", "Termine"),
            ("strom", "Stroms"),
            ("kauft", "kaufe"),
            ("matratze", "Matte"),
            ("fussmatte", "Matte"),
            ("fussmatte", "Autofussmatten"),
        ]:
            self.assertFalse(_is_typo_variant(_fold(token), word), (token, word))
        for token, word in [
            ("fussmatte", "fyssmatte"),
            ("fussmatte", "Fußmatte"),
            ("fussmatte", "fusmatte"),
            ("fussmatte", "fussmtate"),
            ("rechnung", "rechmung"),
            ("heckklappe", "Hecklappe"),
        ]:
            self.assertTrue(_is_typo_variant(_fold(token), word), (token, word))
        # Raw exact hits are lexical evidence, not typos.
        self.assertFalse(_is_typo_variant("fussmatte", "Fussmatte"))

    def test_fuzzy_inflection_noise_does_not_crowd_target(self):
        for i in range(60):
            self.store.upsert_file(
                f"n{i}.md", "d", [(f"n{i}", "H", f"Rechnungen Projekte Termine {i}", 1)]
            )
        self.store.upsert_file("mat.md", "d", [("m", "H", "fyssmatte Rechnung", 1)])
        rows = self.store.search_fuzzy("fussmatte Rechnung Projekt Termin")
        self.assertEqual([r["path"] for r in rows], ["mat.md"])

    def test_fuzzy_candidates_bounded_regardless_of_limit(self):
        for i in range(60):
            self.store.upsert_file(f"t{i}.md", "d", [(f"t{i}", "H", f"fyssmatte {i}", 1)])
        self.assertLessEqual(len(self.store.search_fuzzy("fussmatte", limit=10000)), 20)

    def test_trigram_backfill_runs_once_and_is_idempotent(self):
        path = self.root / "mig.db"
        legacy = SQLiteStore(path, enable_fuzzy=False)
        for i in range(5):
            legacy.upsert_file(f"f{i}.md", "d", [(f"c{i}", "H", f"fyssmatte {i}", 1)])
        legacy.close()

        first = SQLiteStore(path)
        n = first.db.execute("SELECT COUNT(*) FROM chunks_trigram").fetchone()[0]
        self.assertEqual(n, 5)
        self.assertEqual(first.db.execute("SELECT COUNT(*) FROM trigram_state").fetchone()[0], 1)
        first.close()

        statements = []
        second = SQLiteStore.__new__(SQLiteStore)
        import sqlite3

        real_connect = sqlite3.connect

        def traced(*args, **kwargs):
            conn = real_connect(*args, **kwargs)
            conn.set_trace_callback(statements.append)
            return conn

        sqlite3.connect = traced
        try:
            SQLiteStore.__init__(second, path)
        finally:
            sqlite3.connect = real_connect
        try:
            self.assertFalse(
                any(
                    "INSERT INTO chunks_trigram" in s or "DELETE FROM chunks_trigram" in s
                    for s in statements
                ),
                statements,
            )
            self.assertEqual(
                second.db.execute("SELECT COUNT(*) FROM chunks_trigram").fetchone()[0], 5
            )
        finally:
            second.close()

    def test_fuzzy_index_can_be_disabled_for_large_document_corpus(self):
        store = SQLiteStore(enable_fuzzy=False)
        try:
            store.upsert_file("doc.md", "digest", [("doc", "Manual", "fyssmatte replacement", 1)])
            # Precomputed writes and deletes must skip the trigram table too.
            store.upsert_file_precomputed(
                "doc.md", "digest2", [("doc2", "Manual", "fyssmatte replacement v2", 1, [0.0])]
            )
            store.delete_file("doc.md")
            self.assertEqual(store.search("replacement"), [])
            self.assertEqual(store.search_fuzzy("fussmatte"), [])
            tables = {
                row[0]
                for row in store.db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            self.assertNotIn("chunks_trigram", tables)
        finally:
            store.close()

    def test_index_status_records_freshness_and_errors(self):
        file = self.root / "a.md"
        file.write_text("# Topic\nhello world")
        Indexer(self.root, self.store).scan()
        status = self.store.status()["index"]
        self.assertTrue(status["last_index_started_at"])
        self.assertTrue(status["last_index_completed_at"])
        self.assertEqual(status["last_index_error"], "")
        with self.assertRaises(FileNotFoundError):
            Indexer(self.root / "missing", self.store).scan()
        self.assertIn("does not exist", self.store.status()["index"]["last_index_error"])

    def test_status_reports_lexical_index_drift(self):
        self.store.upsert_file(
            "known.md", "digest", [("known-id", "Known phrase", "needle phrase", 1)]
        )
        self.assertEqual(self.store.search("needle phrase")[0]["path"], "known.md")
        lexical = self.store.status()["lexicalIndex"]
        self.assertEqual(lexical, {"chunks": 1, "missing": 0, "orphaned": 0, "inSync": True})

        # Simulate a stale FTS table without touching any on-disk or production data.
        self.store.db.execute("DELETE FROM chunks_fts WHERE id=?", ("known-id",))
        lexical = self.store.status()["lexicalIndex"]
        self.assertEqual(lexical, {"chunks": 0, "missing": 1, "orphaned": 0, "inSync": False})

    def test_missing_root(self):
        with self.assertRaises(FileNotFoundError):
            Indexer(self.root / "missing", self.store).scan()

    def test_include_and_exclude_patterns(self):
        (self.root / "MEMORY.md").write_text("# Durable\nkeep this")
        (self.root / "OTHER.md").write_text("# Other\nignore this")
        (self.root / "memory" / "review-candidates").mkdir(parents=True)
        (self.root / "memory" / "daily.md").write_text("# Daily\nremember this")
        (self.root / "memory" / "review-candidates" / "draft.md").write_text(
            "# Draft\nnot authoritative"
        )
        stats = Indexer(
            self.root,
            self.store,
            include_patterns=("MEMORY.md", "memory/**/*.md"),
            exclude_patterns=("memory/review-candidates/**",),
        ).scan()
        self.assertEqual(stats.added, 2)
        self.assertTrue(self.store.search("keep"))
        self.assertTrue(self.store.search("remember"))
        self.assertFalse(self.store.search("authoritative"))
        self.assertIsNone(self.store.file_digest("OTHER.md"))

    def test_exchange_can_be_excluded_from_source_corpus(self):
        (self.root / "outputs").mkdir()
        (self.root / "outputs" / "INDEX.md").write_text("# Outputs\nartifact registry")
        (self.root / "exchange").mkdir()
        (self.root / "exchange" / "transfer.md").write_text("private transfer")
        stats = Indexer(
            self.root,
            self.store,
            exclude_patterns=("exchange/**", "**/exchange/**"),
        ).scan()
        self.assertEqual(stats.added, 1)
        self.assertTrue(self.store.search("artifact"))
        self.assertFalse(self.store.search("transfer"))

    def test_default_hygiene_exclusions_remove_workflow_material(self):
        from memory_store.server import EXCLUDE_PATTERNS

        files = {
            "memory/daily.md": "# Daily\nauthoritative fact",
            "memory/dreaming/noise.md": "dream noise",
            "memory/.dreams/staged.md": "staged noise",
            "memory/digests/news.md": "digest noise",
            "memory/handoffs/task.md": "handoff noise",
            "memory/system-health/report.md": "health noise",
            "memory/review-candidates/draft.md": "candidate noise",
            "memory/archive/old.md": "archive noise",
            "nested/exchange/transfer.md": "exchange noise",
        }
        for relative, content in files.items():
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        Indexer(self.root, self.store, exclude_patterns=EXCLUDE_PATTERNS).scan()
        self.assertTrue(self.store.search("authoritative"))
        for term in (
            "dream",
            "staged",
            "digest",
            "handoff",
            "health",
            "candidate",
            "archive",
            "exchange",
        ):
            self.assertFalse(self.store.search(term), term)

    def test_hygiene_reconciliation_removes_previously_indexed_noise(self):
        authoritative = self.root / "memory" / "daily.md"
        noise = self.root / "memory" / "dreaming" / "staged.md"
        authoritative.parent.mkdir(parents=True)
        noise.parent.mkdir(parents=True)
        authoritative.write_text("# Daily\nkeep this fact")
        noise.write_text("# Staged\nremove this noise")
        Indexer(self.root, self.store).scan()
        self.assertTrue(self.store.search("noise"))

        from memory_store.server import EXCLUDE_PATTERNS

        stats = Indexer(self.root, self.store, exclude_patterns=EXCLUDE_PATTERNS).scan()
        self.assertEqual(stats.removed, 1)
        self.assertTrue(self.store.search("fact"))
        self.assertFalse(self.store.search("noise"))


if __name__ == "__main__":
    unittest.main()
