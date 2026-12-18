"""A chunker version bump re-chunks already indexed files exactly once."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from memory_store import document_indexer, indexer
from memory_store.chunker import CHUNKER_VERSION
from memory_store.document_indexer import DocumentIndexer
from memory_store.indexer import Indexer, file_digest
from memory_store.sqlite_store import SQLiteStore


class CountingEmbed:
    def __init__(self, dimensions):
        self.dimensions = dimensions
        self.calls = 0

    def __call__(self, text, dimensions=None):
        self.calls += 1
        return [0.25] * self.dimensions


class RecordingVectors:
    def __init__(self):
        self.deleted, self.upserted = [], []

    def delete_file(self, path):
        self.deleted.append(path)

    def upsert(self, records, embed):
        self.upserted.extend(records)


class MainIndexChunkerVersionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "a.md").write_text("# Topic\n\nalpha beta\n")
        (self.root / "b.md").write_text("# Other\n\ngamma delta\n")
        self.store = SQLiteStore(dimensions=8)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def scan(self, vectors=None):
        embed = CountingEmbed(8)
        stats = Indexer(self.root, self.store, vector_store=vectors, embed=embed).scan()
        return stats, embed.calls

    def test_digest_includes_chunker_version_and_is_deterministic(self):
        content = "# Topic\n\nalpha beta\n"
        self.assertEqual(file_digest(content), file_digest(content))
        self.assertNotEqual(file_digest(content), hashlib.sha256(content.encode()).hexdigest())
        self.assertNotEqual(file_digest(content), file_digest(content + "x"))
        current = file_digest(content)
        with mock.patch.object(indexer, "CHUNKER_VERSION", CHUNKER_VERSION + 1):
            self.assertNotEqual(file_digest(content), current)
        self.assertEqual(file_digest(content), current)

    def test_stored_digest_is_the_versioned_digest(self):
        self.scan()
        self.assertEqual(self.store.file_digest("a.md"), file_digest("# Topic\n\nalpha beta\n"))

    def test_unchanged_files_are_not_re_embedded_on_second_pass(self):
        first, first_calls = self.scan()
        self.assertEqual((first.added, first.unchanged), (2, 0))
        self.assertGreater(first_calls, 0)
        second, second_calls = self.scan()
        self.assertEqual((second.added, second.changed, second.unchanged), (0, 0, 2))
        self.assertEqual(second_calls, 0)

    def test_legacy_raw_content_digest_triggers_one_time_rechunk(self):
        self.scan()
        content = (self.root / "a.md").read_text()
        with self.store.db:
            self.store.db.execute(
                "UPDATE files SET digest=? WHERE path=?",
                (hashlib.sha256(content.encode()).hexdigest(), "a.md"),
            )
        vectors = RecordingVectors()
        stats, calls = self.scan(vectors)
        self.assertEqual((stats.changed, stats.unchanged), (1, 1))
        self.assertGreater(calls, 0)
        self.assertEqual(vectors.deleted, ["a.md"])
        self.assertEqual({record[1] for record in vectors.upserted}, {"a.md"})
        again, again_calls = self.scan()
        self.assertEqual((again.changed, again.unchanged), (0, 2))
        self.assertEqual(again_calls, 0)

    def test_chunker_version_bump_rechunks_every_file_once(self):
        self.scan()
        with mock.patch.object(indexer, "CHUNKER_VERSION", CHUNKER_VERSION + 1):
            bumped, bumped_calls = self.scan()
            self.assertEqual((bumped.changed, bumped.unchanged), (2, 0))
            self.assertGreater(bumped_calls, 0)
            stable, stable_calls = self.scan()
            self.assertEqual((stable.changed, stable.unchanged), (0, 2))
            self.assertEqual(stable_calls, 0)


class DocumentProfileChunkerVersionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "converted"
        self.root.mkdir()
        (self.root / "one.md").write_text("# One\n\nFirst synthetic document.\n")
        (self.root / "two.md").write_text("# Two\n\nSecond synthetic document.\n")
        self.store = SQLiteStore(
            Path(self.tmp.name) / "documents.db", 8, enable_fuzzy=False, doc_metadata=True
        )

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def indexer(self, embed=None):
        return DocumentIndexer(self.root, self.store, None, embed or CountingEmbed(8))

    def test_profile_records_chunker_version(self):
        self.assertIn(f"|chunker{CHUNKER_VERSION}|", self.indexer().profile)
        with mock.patch.object(document_indexer, "CHUNKER_VERSION", CHUNKER_VERSION + 1):
            self.assertIn(f"|chunker{CHUNKER_VERSION + 1}|", self.indexer().profile)

    def test_chunker_bump_needs_explicit_bounded_reindex(self):
        self.indexer().scan()
        with mock.patch.object(document_indexer, "CHUNKER_VERSION", CHUNKER_VERSION + 1):
            plain_embed = CountingEmbed(8)
            plain = self.indexer(plain_embed).scan()
            self.assertEqual((plain.changed, plain.unchanged), (0, 2))
            self.assertEqual(plain_embed.calls, 0)
            embed = CountingEmbed(8)
            bumped = self.indexer(embed)
            first = bumped.scan(max_files=1, reindex=True)
            self.assertEqual((first.changed, first.pending), (1, 1))
            second = bumped.scan(max_files=1, reindex=True)
            self.assertEqual((second.changed, second.pending), (1, 0))
            self.assertGreater(embed.calls, 0)
            done = bumped.scan(reindex=True)
            self.assertEqual((done.changed, done.unchanged, done.pending), (0, 2, 0))


if __name__ == "__main__":
    unittest.main()
