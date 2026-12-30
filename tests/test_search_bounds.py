"""Bounded lexical queries and in-query group restriction. Synthetic data only."""

import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import fixture_harness as fh  # noqa: E402
from memory_store.qdrant import QdrantStore  # noqa: E402
from memory_store.server import _statistics_store, audience_row_filter  # noqa: E402
from memory_store.sqlite_store import (  # noqa: E402
    LEXICAL_MAX_TERMS,
    SQLiteStore,
    _lexical_terms,
)

SRC = Path(__file__).parents[1] / "src"
DIRECT = "sessions/2026/2026-01/agent:main:telegram:direct:u1-1.md"
GROUP = "sessions/2026/2026-01/agent:main:telegram:group:g1-1.md"


def _filler(count):
    return [f"q{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(count)]


class LexicalTermTests(unittest.TestCase):
    def test_repeated_terms_are_dropped_ignoring_case_and_punctuation(self):
        self.assertEqual(
            _lexical_terms("Zorplex zorplex, ZORPLEX? quorbel"), ["Zorplex", "quorbel"]
        )

    def test_a_query_within_the_cap_keeps_its_stop_words(self):
        query = "Wo ist die Zorplex für the quorbel and where?"
        self.assertEqual(_lexical_terms(query), query.split())

    def test_exactly_the_cap_of_distinct_terms_is_left_alone(self):
        query = ["the", *_filler(LEXICAL_MAX_TERMS - 1)]
        self.assertEqual(_lexical_terms(" ".join(query + query)), query)

    def test_above_the_cap_stop_words_are_dropped_in_both_languages(self):
        filler = _filler(LEXICAL_MAX_TERMS - 2)
        query = " ".join(["die", "the", *filler, "und"])
        self.assertEqual(_lexical_terms(query), filler)

    def test_a_long_query_of_stop_words_only_keeps_them(self):
        with patch("memory_store.sqlite_store.LEXICAL_MAX_TERMS", 2):
            self.assertEqual(_lexical_terms("who are you who"), ["who", "are", "you"][:2])

    def test_punctuation_only_terms_are_dropped(self):
        self.assertEqual(_lexical_terms("- zorplex ..."), ["zorplex"])
        store = SQLiteStore(enable_fuzzy=False)
        self.addCleanup(store.close)
        self.assertEqual(store.search("- ..."), [])

    def test_cap_prefers_digits_then_length_and_keeps_query_order(self):
        filler = _filler(100)
        query = " ".join(["ab", *filler, "extraordinarily", "x7"])
        terms = _lexical_terms(query)
        self.assertEqual(len(terms), LEXICAL_MAX_TERMS)
        self.assertEqual(terms[-2:], ["extraordinarily", "x7"])
        self.assertNotIn("ab", terms)
        self.assertEqual(terms[:3], filler[:3])


class PathRestrictionTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore(enable_fuzzy=True)
        self.addCleanup(self.store.close)
        for i in range(30):
            fh.seed_markdown(self.store, f"private/{i}.md", "# P\n\n" + "zorplex quorbel " * 20)
        fh.seed_markdown(self.store, GROUP, "# G\n\nzorplex quorbel once")

    def test_every_lexical_query_applies_paths_before_the_limit(self):
        for found in (
            self.store.search("zorplex", 1, paths=[GROUP]),
            self.store.search_exact("zorplex quorbel", 1, paths=[GROUP]),
            self.store.search_fuzzy("zorqlex", 1, paths=[GROUP]),
        ):
            self.assertEqual([row["path"] for row in found], [GROUP])

    def test_empty_path_list_returns_nothing(self):
        self.assertEqual(self.store.search("zorplex", paths=[]), [])
        self.assertEqual(self.store.search_exact("zorplex", paths=[]), [])
        self.assertEqual(self.store.search_fuzzy("zorqlex", paths=[]), [])

    def test_more_paths_than_the_sql_variable_limit(self):
        paths = [f"none/{i}.md" for i in range(40000)] + [GROUP]
        self.assertEqual([r["path"] for r in self.store.search("zorplex", paths=paths)], [GROUP])

    def test_qdrant_search_sends_the_path_filter(self):
        backend = QdrantStore("http://qdrant.invalid")
        with patch.object(backend, "_request", return_value={"result": []}) as request:
            backend.search([0.0], 3, paths=[GROUP])
            self.assertEqual(
                request.call_args.args[2]["filter"],
                {"must": [{"key": "path", "match": {"any": [GROUP]}}]},
            )
            backend.search([0.0], 3)
            self.assertNotIn("filter", request.call_args.args[2])
            request.reset_mock()
            self.assertEqual(backend.search([0.0], 3, paths=[]), [])
            request.assert_not_called()


class LeakingVectorStore:
    """Ignores the path restriction and returns private rows."""

    def __init__(self):
        self.seen_paths = []

    def search(self, vector, limit=20, paths=None):
        self.seen_paths.append(paths)
        return [
            {"id": "p", "path": DIRECT, "heading": "", "text": "zorplex secret", "score": 0.99},
            {"id": "m", "path": "memory/note.md", "heading": "", "text": "zorplex", "score": 0.98},
        ]


class GroupRequestTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        directory = Path(tmp.name)
        self.svc = fh.ScratchService(
            SRC,
            directory,
            main_db=str(directory / "m.db"),
            archive_db=str(directory / "a.db"),
            documents_db=str(directory / "d.db"),
            env={"AUDIENCE_DEFAULT": "group", "CROSSLINGUAL_DIRECTIONAL": "1"},
        )
        self.addCleanup(self.svc.close)
        self.server = self.svc.server
        self.stores = self.svc.stores()

    def seed_private(self):
        text = "# P\n\n" + "zorplex rechnung invoice " * 10
        fh.seed_markdown(self.stores["archive"], DIRECT, text)
        fh.seed_markdown(self.stores["main"], "memory/note.md", text)
        fh.seed_document(self.stores["documents"], "shared/doc.md", text)

    def get(self, path):
        with urllib.request.urlopen(self.svc.base + path, timeout=30) as response:
            return json.load(response)

    def test_nothing_qualifies_returns_without_embedding_or_querying(self):
        self.seed_private()
        archive = self.stores["archive"]
        boom = AssertionError("must not run")
        with (
            patch.object(self.server.embedder, "embed_query", side_effect=boom),
            patch.object(archive, "search", side_effect=boom),
            patch.object(archive, "search_exact", side_effect=boom),
            patch.object(archive, "search_fuzzy", side_effect=boom),
        ):
            payload = self.get("/unified/search?q=zorplex+rechnung&audience=group")
        self.assertEqual(payload["results"], [])
        self.assertNotIn("degraded", payload)

    def test_no_endpoint_returns_private_rows_from_mixed_data(self):
        self.seed_private()
        fh.seed_markdown(self.stores["archive"], GROUP, "# G\n\nzorplex rechnung once")
        requests = [
            "/unified/search?q=zorplex+rechnung",
            "/unified/search?q=zorplex+rechnung&audience=group",
            "/unified/search?q=zorplex+rechnung&audience=group&scope=archive&profile=prompt",
            "/unified/search?q=zorplex+rechnung&audience=group&debug=1",
            "/archive/search?q=zorplex+rechnung",
            "/archive/search?q=zorplex+rechnung&audience=group",
        ]
        for request in requests:
            found = {row["path"] for row in self.get(request)["results"]}
            self.assertEqual(found, {GROUP}, request)
        for request in ("/search?q=zorplex", "/documents/search?q=zorplex"):
            self.assertEqual(self.get(request)["results"], [], request)
        for scope in ("main", "documents"):
            payload = self.get(f"/unified/search?q=zorplex&scope={scope}&audience=group")
            self.assertEqual(payload["results"], [], scope)

    def test_private_content_does_not_weigh_in_on_the_group_confidence_flag(self):
        archive = self.stores["archive"]
        fh.seed_markdown(archive, GROUP, "# G\n\nzorplex once")
        for i in range(30):
            fh.seed_markdown(
                archive,
                f"sessions/2026/2026-01/agent:main:telegram:direct:s{i}-1.md",
                "# P\n\n" + "quorbel " * 5,
            )
        group = audience_row_filter("group", "archive")
        groups = [("zorplex",), ("quorbel",)]
        self.assertEqual(
            _statistics_store(archive, group).term_document_counts(groups), (1, [1, 0])
        )
        private = _statistics_store(archive, audience_row_filter("private", "archive"))
        self.assertIs(private, archive)
        self.assertEqual(private.term_document_counts(groups), (31, [1, 30]))
        other = _statistics_store(self.stores["main"], audience_row_filter("group", "main"))
        self.assertEqual(other.term_document_counts(groups), (0, [0, 0]))
        unlisted = _statistics_store(object(), group)
        self.assertEqual(unlisted.term_document_counts(groups), (0, [0, 0]))
        with patch.object(
            archive, "term_document_counts", wraps=archive.term_document_counts
        ) as counted:
            self.get("/unified/search?q=zorplex+quorbel&audience=group")
        self.assertTrue(counted.called)
        for call in counted.call_args_list:
            self.assertEqual(call.kwargs.get("paths"), [GROUP])

    def test_vector_backend_ignoring_the_restriction_still_cannot_leak(self):
        self.seed_private()
        fh.seed_markdown(self.stores["archive"], GROUP, "# G\n\nzorplex once")
        backend = LeakingVectorStore()
        with patch.object(self.server, "archive_vector_store", backend):
            payload = self.get("/unified/search?q=zorplex&audience=group")
        self.assertEqual({row["path"] for row in payload["results"]}, {GROUP})
        self.assertEqual(backend.seen_paths, [[GROUP]])

    def test_group_row_behind_many_private_matches_beyond_the_fetch_cap_is_found(self):
        for i in range(30):
            fh.seed_markdown(
                self.stores["archive"],
                f"sessions/2026/2026-01/agent:main:telegram:direct:p{i}-1.md",
                "# P\n\n" + "kelvane " * 20,
            )
        fh.seed_markdown(self.stores["archive"], GROUP, "# G\n\nkelvane once")
        with patch.object(self.server, "AUDIENCE_MAX_FETCH", 4):
            payload = self.get("/unified/search?q=kelvane&audience=group&limit=1")
        self.assertEqual([row["path"] for row in payload["results"]], [GROUP])

    def test_auxiliary_lexical_pass_is_restricted_too(self):
        self.seed_private()
        archive = self.stores["archive"]
        fh.seed_markdown(archive, GROUP, "# G\n\nzorplex once")
        state = self.server._search_state
        state.row_filter = self.server.audience_row_filter("group", "archive")
        self.addCleanup(setattr, state, "row_filter", None)
        rows = self.server._lexical_pass("zorplex", 5, archive)
        self.assertEqual([row["path"] for row in rows], [GROUP])
        self.assertEqual(self.server._lexical_pass("zorplex", 5, archive, paths=[DIRECT]), [])


if __name__ == "__main__":
    unittest.main()
