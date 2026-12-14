"""Cross-lingual query variant and personal-fact boost (synthetic fixtures only)."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from memory_store import crosslingual, mail_dual, server
from memory_store.crosslingual import (
    apply_personal_boost,
    best_rank_variant,
    detect_query_language,
    lexicon_variant,
    merge_translated,
    personal_query,
    query_variant,
    split_compound,
)
from memory_store.sqlite_store import SQLiteStore

CLEAN_ENV = {
    key: value
    for key, value in os.environ.items()
    if not key.startswith(
        ("CROSSLINGUAL_", "PERSONAL_DETECT_", "PERSONAL_FACT_", "NIMBLE_", "UNIFIED_FUSION")
    )
}


def row(path, score=1.0, line=1, text=None, **kwargs):
    return {
        "id": path,
        "path": path,
        "heading": "H",
        "text": text or "text " + path,
        "line": line,
        "score": score,
        **kwargs,
    }


class CompoundSplitTests(unittest.TestCase):
    def test_splits_known_heads_with_and_without_fugen(self):
        self.assertEqual(split_compound("Leasingvertrag"), ("leasing", "vertrag"))
        # Fugen-s: "Versicherung" + s + "vertrag".
        self.assertEqual(split_compound("Versicherungsvertrag"), ("versicherung", "vertrag"))
        self.assertEqual(split_compound("Baufinanzierung"), ("baufinanzierung",))

    def test_unknown_parts_do_not_split(self):
        self.assertIsNone(split_compound("Zinsbindungxyz"))
        self.assertIsNone(split_compound("abc"))


class VariantTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, CLEAN_ENV, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_language_detection(self):
        self.assertEqual(detect_query_language("which car do we lease at the moment")[0], "en")
        self.assertEqual(detect_query_language("Wann läuft der Leasingvertrag aus")[0], "de")
        # Shared/entity-only tokens give no evidence either way.
        self.assertIsNone(detect_query_language("nimble rerank timeout")[0])
        self.assertIsNone(detect_query_language("DeepSeek V3")[0])

    def test_german_compound_translates_to_english(self):
        variant = lexicon_variant("Wann läuft der Leasingvertrag aus?")
        self.assertEqual((variant.source, variant.target), ("de", "en"))
        self.assertIn("lease", variant.terms)
        self.assertIn("contract", variant.terms)
        self.assertEqual(variant.prefix_terms, [])

    def test_english_query_gets_german_prefix_terms(self):
        variant = lexicon_variant("which car do we lease at the moment")
        self.assertEqual(variant.target, "de")
        self.assertIn("auto", variant.terms)
        self.assertIn("leasing", variant.prefix_terms)
        # Kept original words are never widened to prefixes.
        restart = lexicon_variant("what is the gateway restart procedure")
        self.assertEqual(restart.prefix_terms, ["neustart"])

    def test_mortgage_and_entity_preservation(self):
        variant = lexicon_variant("mortgage loan for the house financing")
        for term in ("hypothek", "kredit", "darlehen", "haus"):
            self.assertIn(term, variant.terms)
        n21 = lexicon_variant("Korrektur der DeepSeek-Modell-ID in den Fallbacks")
        self.assertEqual(n21.target, "en")
        for term in ("correction", "DeepSeek", "model", "ID", "Fallbacks"):
            self.assertIn(term, n21.terms)

    def test_umlaut_stopwords_are_dropped_after_folding(self):
        variant = lexicon_variant("Welche Architektur-Option haben wir für das Gedächtnis gewählt?")
        self.assertEqual(variant.target, "en")
        self.assertIn("memory", variant.terms)
        self.assertNotIn("für", variant.terms)
        self.assertNotIn("über", lexicon_variant("Notiz über den Leasingvertrag").terms)

    def test_no_variant_without_translation(self):
        self.assertIsNone(lexicon_variant("nimble rerank timeout"))
        self.assertIsNone(lexicon_variant(""))

    def test_env_switch_and_debug_payload(self):
        with patch.dict(os.environ, {"CROSSLINGUAL_QUERY": "0"}):
            self.assertIsNone(query_variant("Dashboard Präferenz gehostet"))
        debug = query_variant("Dashboard Präferenz gehostet").debug()
        self.assertEqual(debug["method"], "lexicon")
        self.assertEqual(debug["source_language"], "de")
        self.assertIn("preference", debug["variant"])

    def test_llm_path_falls_back_to_lexicon(self):
        with (
            patch.dict(os.environ, {"CROSSLINGUAL_LLM": "1"}),
            patch("memory_store.mail_dual._request", side_effect=TimeoutError),
        ):
            variant = query_variant("Dashboard Präferenz gehostet")
        self.assertEqual(variant.method, "lexicon")
        with (
            patch.dict(os.environ, {"CROSSLINGUAL_LLM": "1"}),
            patch("memory_store.mail_dual._request", return_value="hosted dashboard preference"),
        ):
            variant = query_variant("Dashboard Präferenz gehostet")
        self.assertEqual(variant.method, "llm")
        self.assertEqual(variant.text, "hosted dashboard preference")

    def test_variant_and_detection_stay_fast(self):
        queries = [
            "Korrektur der DeepSeek-Modell-ID in den Fallbacks",
            "which car do we lease at the moment",
            "mortgage loan for the house financing",
        ]
        started = time.perf_counter()
        for _ in range(100):
            for query in queries:
                query_variant(query)
                personal_query(query)
        per_query_ms = (time.perf_counter() - started) * 1000 / 300
        self.assertLess(per_query_ms, 10)


class DirectionalLaneTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, CLEAN_ENV, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_no_variant_means_no_lanes(self):
        self.assertEqual(crosslingual.lanes_for(None), set())

    def test_directional_is_default_and_follows_target_language(self):
        german_query = lexicon_variant("Wann läuft der Leasingvertrag aus?")
        english_query = lexicon_variant("which car do we lease at the moment")
        self.assertEqual(german_query.target, "en")
        self.assertEqual(english_query.target, "de")
        # German query translated to English -> only the (English) notes lane.
        self.assertEqual(crosslingual.lanes_for(german_query), {"main"})
        # English query translated to German -> only the (German) documents lane.
        self.assertEqual(crosslingual.lanes_for(english_query), {"documents"})

    def test_directional_off_restores_static_lanes(self):
        variant = lexicon_variant("Wann läuft der Leasingvertrag aus?")
        with patch.dict(os.environ, {"CROSSLINGUAL_DIRECTIONAL": "0"}):
            self.assertEqual(crosslingual.lanes_for(variant), {"main", "documents"})
        with patch.dict(
            os.environ, {"CROSSLINGUAL_DIRECTIONAL": "off", "CROSSLINGUAL_LANES": "documents"}
        ):
            self.assertEqual(crosslingual.lanes_for(variant), {"documents"})

    def test_explicit_lanes_win_over_directional(self):
        variant = lexicon_variant("Wann läuft der Leasingvertrag aus?")
        with patch.dict(os.environ, {"CROSSLINGUAL_LANES": "documents, archive"}):
            self.assertEqual(crosslingual.lanes_for(variant), {"documents", "archive"})

    def test_translated_pass_only_runs_in_the_directional_lane(self):
        store = SQLiteStore()
        self.addCleanup(store.close)
        store.upsert_file("notes/a.md", "d", [("notes/a.md", "H", "contract runtime", 1)])
        calls = []

        def fake_pass(rows, variant, limit, selected_store):
            calls.append(variant.target)
            return rows

        with (
            patch.dict(os.environ, {**CLEAN_ENV, "UNIFIED_FUSION_MODE": "rrf"}, clear=True),
            patch.object(server, "store", store),
            patch.object(server, "vector_store", None),
            patch.object(server, "archive_store", None),
            patch.object(server, "documents_store", store),
            patch.object(server, "documents_vector_store", None),
            patch.object(server, "nimble_rerank", lambda query, rows: rows),
            patch.object(server, "_with_translated_pass", fake_pass),
        ):
            server.unified_search_with_coverage("Wann läuft der Leasingvertrag aus", 5, "all")
            # German query -> English variant -> notes lane only (one call, not two).
            self.assertEqual(calls, ["en"])
            calls.clear()
            server.unified_search_with_coverage("which car do we lease at the moment", 5, "all")
            self.assertEqual(calls, ["de"])


class MergeTests(unittest.TestCase):
    def test_translated_hits_fuse_and_agreement_ranks_first(self):
        original = [row("a.md", 3), row("b.md", 2), row("c.md", 1)]
        translated = [row("c.md", 9), row("d.md", 8)]
        merged = merge_translated(original, translated, 10)
        self.assertEqual([r["path"] for r in merged], ["c.md", "a.md", "b.md", "d.md"])
        self.assertEqual(merged[0]["engine_ranks"], {"translated": 1})
        self.assertGreater(merged[0]["score"], 1)
        self.assertEqual(merged[3]["engine_ranks"], {"translated": 2})
        self.assertNotIn("translated_rank", merged[0])
        self.assertNotIn("engine_ranks", original[2])

    def test_best_rank_keeps_original_top_hit(self):
        # Without best_rank this is the O-04 regression: summing both RRF terms
        # let a rank-3 passport row outrank the original rank-2 USER.md row.
        original = [row(f"o{i}.md") for i in range(1, 12)]
        original[1] = row("USER.md")
        original[2] = row("passport.md")
        translated = [row(f"t{i}.md") for i in range(1, 21)]
        translated[9] = row("passport.md")
        translated[19] = row("USER.md")
        summed = [r["path"] for r in merge_translated(original, translated, 50)]
        self.assertGreater(summed.index("USER.md"), summed.index("passport.md"))
        ranked = [r["path"] for r in merge_translated(original, translated, 50, best_rank=True)]
        self.assertLess(ranked.index("USER.md"), ranked.index("passport.md"))

    def test_best_rank_uses_ranks_not_raw_lane_scores(self):
        original = [row("first.md", 1), row("second.md", 100)]
        translated = [row("second.md", 100)]
        merged = merge_translated(original, translated, 10, w=0.5, best_rank=True)
        self.assertEqual([r["path"] for r in merged], ["first.md", "second.md"])

    def test_best_rank_only_for_short_anchored_queries(self):
        self.assertTrue(best_rank_variant(lexicon_variant("Lena passport")))
        self.assertFalse(best_rank_variant(lexicon_variant("vaccination record")))
        self.assertFalse(best_rank_variant(lexicon_variant("where do we live address")))
        self.assertFalse(best_rank_variant(lexicon_variant("Geburtstag Max")))
        self.assertFalse(best_rank_variant(lexicon_variant("Paula Kita Lena Schule")))
        self.assertFalse(
            best_rank_variant(
                lexicon_variant(
                    "Was wurde bei der Reparatur des Dokumentenindex im September gefunden?"
                )
            )
        )

    def test_weight_and_limit(self):
        original = [row("a.md")]
        translated = [row("b.md")]
        self.assertEqual(
            [r["path"] for r in merge_translated(original, translated, 10, 0.5)],
            ["a.md", "b.md"],
        )
        self.assertEqual(len(merge_translated(original, translated, 1)), 1)


class PersonalTests(unittest.TestCase):
    def test_positive_queries(self):
        for query in (
            "hosted dashboard preference",
            "Dashboard Präferenz gehostet",
            "Wie alt ist meine Tochter?",
            "my wife's birthday",
            "Lieblingsessen von Lena",
            "what is my blood type",
            "where do we live",
        ):
            self.assertTrue(personal_query(query)[0], query)

    def test_negative_queries(self):
        for query in (
            "nimble rerank timeout",
            "how do I make the cron job work",
            "Korrektur der DeepSeek-Modell-ID in den Fallbacks",
            "which car do we lease at the moment",
            "gateway restart procedure",
            "Rechnung Stromanbieter 2025",
        ):
            self.assertFalse(personal_query(query)[0], query)

    def test_settings(self):
        with patch.dict(os.environ, CLEAN_ENV, clear=True):
            self.assertEqual(
                crosslingual.personal_settings(),
                {
                    "paths": ["USER.md", "MEMORY.md", "memory/knowledge/work-preferences.md"],
                    "rank": 3,
                },
            )
        with patch.dict(os.environ, {**CLEAN_ENV, "PERSONAL_FACT_PATHS": "USER.md"}, clear=True):
            self.assertEqual(crosslingual.personal_settings()["paths"], ["USER.md"])
        with patch.dict(os.environ, {**CLEAN_ENV, "PERSONAL_FACT_BOOST": "off"}, clear=True):
            self.assertIsNone(crosslingual.personal_settings())
        with patch.dict(os.environ, {**CLEAN_ENV, "PERSONAL_FACT_RANK": "0"}, clear=True):
            self.assertEqual(crosslingual.personal_settings()["rank"], 1)

    def test_boost_is_bounded_and_ordered(self):
        rows = [row(f"r{i}.md", 10 - i) for i in range(6)]
        rows.insert(5, row("USER.md", 0.1))
        rows.append(row("MEMORY.md", 0.05))
        rows.append(row("USER.md", 0.01, line=9))
        boosted = apply_personal_boost(rows, ["USER.md", "MEMORY.md"], 3)
        paths = [r["path"] for r in boosted]
        self.assertEqual(paths[:5], ["r0.md", "r1.md", "USER.md", "MEMORY.md", "r2.md"])
        self.assertEqual(boosted[2]["personal_fact_boost"], {"from_rank": 6, "to_rank": 3})
        self.assertEqual(boosted[3]["personal_fact_boost"], {"from_rank": 8, "to_rank": 4})
        # Only the best chunk per file moves.
        self.assertEqual(boosted[-1]["line"], 9)
        self.assertNotIn("personal_fact_boost", boosted[-1])
        self.assertGreaterEqual(boosted[2]["score"], boosted[3]["score"])

    def test_boost_keeps_rows_already_high(self):
        rows = [row("USER.md"), row("a.md")]
        self.assertEqual(apply_personal_boost(rows, ["USER.md"], 3), rows)
        self.assertEqual(apply_personal_boost([], ["USER.md"], 3), [])

    def test_boost_lifts_best_ranked_chunk_not_first(self):
        # A long profile section was split: the first chunk is a header/subtitle lead-in
        # (weak, spread over engines); the later chunk holds the answer (strong in one engine).
        header = row(
            "USER.md",
            0.2,
            line=1,
            text="# Alex Example - profile",
            engine_ranks={"vector": 40, "lexical": 35},
        )
        answer = row(
            "USER.md",
            0.1,
            line=30,
            text="Alex Example lives in Sampletown.",
            engine_ranks={"lexical": 2},
        )
        rows = [row(f"r{i}.md", 10 - i) for i in range(5)] + [header, row("x.md", 0.15), answer]
        boosted = apply_personal_boost(rows, ["USER.md"], 3)
        self.assertEqual(boosted[2]["line"], 30)
        self.assertEqual(boosted[2]["text"], "Alex Example lives in Sampletown.")
        self.assertEqual(boosted[2]["personal_fact_boost"], {"from_rank": 8, "to_rank": 3})
        # The header chunk keeps its place and is not marked as boosted.
        header_after = next(r for r in boosted if r["line"] == 1 and r["path"] == "USER.md")
        self.assertNotIn("personal_fact_boost", header_after)
        self.assertEqual(len(boosted), len(rows))

    def test_boost_single_chunk_path_unchanged_behaviour(self):
        rows = [row(f"r{i}.md", 10 - i) for i in range(5)]
        rows.insert(4, row("USER.md", 0.1, engine_ranks={"vector": 9}))
        boosted = apply_personal_boost(rows, ["USER.md"], 2)
        self.assertEqual(
            [r["path"] for r in boosted][:3],
            ["r0.md", "USER.md", "r1.md"],
        )
        self.assertEqual(boosted[1]["personal_fact_boost"], {"from_rank": 5, "to_rank": 2})
        self.assertGreaterEqual(boosted[1]["score"], boosted[2]["score"])

    def test_boost_ignores_non_personal_paths(self):
        rows = [
            row("notes/Sampletown-trip.md", 3, engine_ranks={"lexical": 1}),
            row("a.md", 2),
            row("b.md", 1),
            row("c.md", 0.5),
            row("d.md", 0.4, engine_ranks={"lexical": 1}),
        ]
        self.assertEqual(apply_personal_boost(rows, ["USER.md", "MEMORY.md"], 2), rows)
        self.assertEqual(crosslingual._best_chunk_index(rows, "USER.md"), None)
        # Input list is not mutated.
        snapshot = [dict(r) for r in rows]
        apply_personal_boost(rows, ["USER.md"], 2)
        self.assertEqual(rows, snapshot)

    def test_boost_tie_picks_earliest_chunk_stably(self):
        rows = [row(f"r{i}.md", 10 - i) for i in range(4)]
        rows.append(row("USER.md", 0.3, line=1, engine_ranks={"lexical": 4, "vector": 7}))
        rows.append(row("USER.md", 0.2, line=12, engine_ranks={"lexical": 4}))
        rows.append(row("USER.md", 0.1, line=20, engine_ranks={"vector": 4}))
        self.assertEqual(crosslingual._best_chunk_index(rows, "USER.md"), 4)
        boosted = apply_personal_boost(rows, ["USER.md"], 2)
        self.assertEqual(boosted[1]["line"], 1)
        self.assertEqual(boosted, apply_personal_boost(rows, ["USER.md"], 2))

    def test_best_chunk_index_without_engine_ranks_uses_first_chunk(self):
        rows = [
            row("a.md"),
            row("USER.md", line=1),
            row("USER.md", line=9),
            row("MEMORY.md", line=3, engine_ranks={}),
            row("MEMORY.md", line=5, engine_ranks={"lexical": "n/a"}),
        ]
        self.assertEqual(crosslingual._best_chunk_index(rows, "USER.md"), 1)
        self.assertEqual(crosslingual._best_chunk_index(rows, "MEMORY.md"), 3)
        # A ranked chunk beats an unranked one even when it comes later.
        rows[2]["engine_ranks"] = {"lexical": 6}
        self.assertEqual(crosslingual._best_chunk_index(rows, "USER.md"), 2)


class ServerIntegrationTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, {**CLEAN_ENV, "UNIFIED_FUSION_MODE": "rrf"}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.store = SQLiteStore()
        self.addCleanup(self.store.close)
        files = {
            "documents/Auto/Leasingvertrag.md": "Leasingvertrag ACME Laufzeit 36 Monate",
            "notes/cars.md": "Notizen zu Reifen und Werkstatt",
            "USER.md": "Der Nutzer bevorzugt gehostete Dashboards auf Cloudflare",
            "notes/dashboard.md": "dashboard dashboard dashboard widget layout",
        }
        for path, text in files.items():
            self.store.upsert_file(path, "digest", [(path, "H", text, 1)])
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

    def search(self, query, **kwargs):
        results, *_ = server.unified_search_with_coverage(
            query, 5, "main", "tool", debug=True, **kwargs
        )
        return results

    def test_english_query_finds_german_compound_through_translated_pass(self):
        # Scope "main" only has the notes lane; pin the translated pass to it.
        with patch.dict(os.environ, {"CROSSLINGUAL_LANES": "main"}):
            paths = [r["path"] for r in self.search("which car do we lease at the moment")]
        self.assertIn("documents/Auto/Leasingvertrag.md", paths)
        self.assertEqual(server._search_state.query_rewrite["target_language"], "de")
        with patch.dict(os.environ, {"CROSSLINGUAL_QUERY": "0"}):
            off = [r["path"] for r in self.search("which car do we lease at the moment")]
        self.assertNotIn("documents/Auto/Leasingvertrag.md", off)
        self.assertIsNone(server._search_state.query_rewrite)

    def test_translated_pass_failure_keeps_original_lane(self):
        variant = query_variant("which car do we lease at the moment")
        original = [row("a.md")]
        with patch.object(server, "_lexical_pass", side_effect=RuntimeError):
            self.assertEqual(
                server._with_translated_pass(original, variant, 5, self.store), original
            )

    def test_personal_query_injects_and_boosts_user_md(self):
        for index in range(6):
            path = f"notes/hosted-{index}.md"
            # German words too, so the translated pass alone does not lift USER.md.
            text = "hosted dashboard preference gehostete Dashboards " * (6 - index)
            self.store.upsert_file(path, "digest", [(path, "H", text, 1)])
        results = self.search("hosted dashboard preference")
        self.assertEqual(results[2]["path"], "USER.md")
        self.assertEqual(results[2]["fusion_debug"]["personal_fact_boost"]["to_rank"], 3)
        state = server._search_state.personal_fact
        self.assertTrue(state["detected"])
        self.assertTrue(state["boost"])
        with patch.dict(os.environ, {"PERSONAL_FACT_BOOST": "0"}):
            off = [r["path"] for r in self.search("hosted dashboard preference")]
        self.assertNotIn("USER.md", off[:3])
        self.assertFalse(server._search_state.personal_fact["boost"])

    def test_non_personal_query_is_not_boosted(self):
        results = self.search("dashboard widget layout")
        self.assertNotIn("USER.md", [r["path"] for r in results[:1]])
        self.assertFalse(any("personal_fact_boost" in r.get("fusion_debug", {}) for r in results))
        self.assertFalse(server._search_state.personal_fact["detected"])

    def test_debug_payload_exposes_rewrite_and_personal_fact(self):
        import json
        from http.client import HTTPConnection
        from http.server import ThreadingHTTPServer
        from threading import Thread
        from urllib.parse import quote

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        with patch.object(server, "TOKEN", "", create=True):
            conn = HTTPConnection("127.0.0.1", httpd.server_port, timeout=10)
            query = quote("Dashboard Präferenz gehostet")
            conn.request("GET", f"/unified/search?q={query}&scope=main&debug=1")
            payload = json.loads(conn.getresponse().read())
            conn.request("GET", f"/unified/search?q={query}&scope=main")
            plain = json.loads(conn.getresponse().read())
        self.assertEqual(payload["query_rewrite"]["source_language"], "de")
        self.assertTrue(payload["personal_fact"]["detected"])
        self.assertNotIn("query_rewrite", plain)
        self.assertNotIn("personal_fact", plain)

    def test_variant_failure_is_logged_and_ignored(self):
        with patch.object(crosslingual, "query_variant", side_effect=RuntimeError("boom")):
            with self.assertLogs("memory_store", "WARNING"):
                paths = [r["path"] for r in self.search("dashboard widget layout")]
        self.assertNotIn("documents/Auto/Leasingvertrag.md", paths)
        self.assertIsNone(server._search_state.query_rewrite)

    def test_legacy_debug_keeps_personal_fact_boost_on_the_row(self):
        for index in range(6):
            path = f"notes/hosted-legacy-{index}.md"
            text = "hosted dashboard preference gehostete Dashboards " * (8 - index)
            self.store.upsert_file(path, "digest", [(path, "H", text, 1)])
        with patch.dict(os.environ, {"UNIFIED_FUSION_MODE": "legacy"}):
            results = self.search("hosted dashboard preference")
        boosted = [r for r in results if "personal_fact_boost" in r]
        self.assertTrue(boosted)
        self.assertTrue(all("fusion_debug" not in r for r in boosted))

    def test_debug_payload_omits_absent_request_state(self):
        import json
        from http.client import HTTPConnection
        from http.server import ThreadingHTTPServer
        from threading import Thread

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        stub = Mock(return_value=([], [], {"main": "searched"}, {}))
        with (
            patch.object(server, "TOKEN", "", create=True),
            patch.object(server, "unified_search_with_coverage", stub),
        ):
            conn = HTTPConnection("127.0.0.1", httpd.server_port, timeout=10)
            conn.request("GET", "/unified/search?q=widget&scope=main&debug=1")
            payload = json.loads(conn.getresponse().read())
        self.assertNotIn("query_rewrite", payload)
        self.assertNotIn("personal_fact", payload)


class LexiconInternalsTests(unittest.TestCase):
    """Defensive paths of the lexicon parser and variant builder."""

    def setUp(self):
        patcher = patch.dict(os.environ, CLEAN_ENV, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_lexicon_parsing_skips_malformed_entries(self):
        de2en, en2de = crosslingual._parse_entries(
            "no separator\nleft |\n| right\n# commented out\nword | word"
        )
        self.assertEqual(de2en["word"], ["word"])
        self.assertEqual(en2de["word"], ["word"])
        self.assertNotIn("left", de2en)
        self.assertNotIn("right", en2de)

    def test_lexicon_size_counts_german_entries(self):
        self.assertGreater(crosslingual.lexicon_size(), 100)

    def test_possessive_and_entity_tokens(self):
        self.assertEqual(crosslingual._tokens("my wife's birthday"), ["my", "wife", "birthday"])
        terms, translated = crosslingual._translate_en(["DeepSeek", "notes"])
        self.assertIn("DeepSeek", terms)
        self.assertEqual(translated, ["notes->notiz notizen"])

    def test_variants_are_skipped_when_nothing_changes(self):
        # Language detected, but no lexicon word: no translated variant.
        self.assertIsNone(lexicon_variant("the zebra"))
        # The translation folds back onto the original words: no variant.
        self.assertIsNone(lexicon_variant("das cousin"))

    def test_repeated_terms_are_deduplicated_in_the_variant(self):
        variant = lexicon_variant("Rechnung Rechnung")
        self.assertEqual(variant.terms, ["invoice", "bill"])

    def test_weight_setting_defaults_on_invalid_input(self):
        with patch.dict(os.environ, {"CROSSLINGUAL_WEIGHT": "nope"}, clear=False):
            self.assertEqual(crosslingual.weight(), 1.0)

    def test_llm_variant_returns_the_lexicon_fallback(self):
        query = "which car do we lease at the moment"
        variant = lexicon_variant(query)
        # LLM disabled: settings() is None, so the lexicon variant passes through.
        self.assertIs(crosslingual._llm_variant(query, variant), variant)
        with (
            patch.dict(os.environ, {"CROSSLINGUAL_LLM": "true"}, clear=False),
            patch.object(mail_dual, "translate_with", side_effect=RuntimeError("down")),
        ):
            self.assertIs(crosslingual._llm_variant(query, variant), variant)

    def test_personal_settings_defaults_rank_on_invalid_input(self):
        with patch.dict(os.environ, {"PERSONAL_FACT_RANK": "nope"}, clear=False):
            self.assertEqual(crosslingual.personal_settings()["rank"], 3)

    def test_family_and_attribute_without_possessive_is_personal(self):
        self.assertEqual(personal_query("daughter school"), (True, "family:daughter school"))


class PersonalDetectV2Tests(unittest.TestCase):
    NAMES = {"PERSONAL_FACT_NAMES": "Lena, Max ,Paula"}

    def env(self, **extra):
        return patch.dict(os.environ, {**CLEAN_ENV, **extra}, clear=True)

    def test_flag_off_keeps_existing_behaviour(self):
        # Names are configured but the flag is off: nothing new is detected.
        queries = (
            "Lena's current address",
            "Where is Paula's passport",
            "Max's birthplace",
            "what is the place of birth of the office",
            "passport of Lena",
        )
        with self.env(**self.NAMES):
            for query in queries:
                self.assertEqual(personal_query(query), (False, None), query)
            self.assertEqual(personal_query("my wife's birthday"), (True, "attribute:birthday"))
            self.assertEqual(personal_query("daughter school"), (True, "family:daughter school"))

    def test_flag_off_explicit_false(self):
        with self.env(PERSONAL_DETECT_V2="false", **self.NAMES):
            self.assertFalse(personal_query("Lena's current address")[0])

    def test_possessive_s_counts_like_my(self):
        with self.env(PERSONAL_DETECT_V2="true"):
            self.assertEqual(
                personal_query("Lena's current address"), (True, "attribute:'s address")
            )
            self.assertEqual(
                personal_query("Max\u2019s current address"), (True, "attribute:'s address")
            )
            # A possessive 's alone, without a personal attribute, is not enough.
            self.assertFalse(personal_query("the gateway's restart procedure")[0])

    def test_configured_names_act_as_family_words(self):
        with self.env(PERSONAL_DETECT_V2="true", **self.NAMES):
            self.assertEqual(personal_query("passport of Paula"), (True, "family:paula passport"))
            self.assertEqual(personal_query("Lena's passport"), (True, "family:'s lena"))
            self.assertEqual(personal_query("where does Max live"), (True, "family:max live"))
        with self.env(PERSONAL_DETECT_V2="true"):
            # Without configured names there is no name-based detection.
            self.assertFalse(personal_query("where does Paula work")[0])
            self.assertFalse(personal_query("passport of Paula")[0])

    def test_names_do_not_match_without_an_attribute(self):
        with self.env(PERSONAL_DETECT_V2="true", **self.NAMES):
            self.assertFalse(personal_query("send a message to Lena")[0])
            self.assertFalse(personal_query("Max release notes")[0])

    def test_extra_attribute_words_and_phrase(self):
        with self.env(PERSONAL_DETECT_V2="true"):
            self.assertEqual(personal_query("my passport"), (True, "attribute:my passport"))
            self.assertEqual(personal_query("mein Reisepass"), (True, "attribute:mein reisepass"))
            self.assertEqual(personal_query("my birthplace"), (True, "attribute:my birthplace"))
            self.assertEqual(personal_query("place of birth"), (True, "attribute:place of birth"))
            self.assertFalse(personal_query("passport office opening hours")[0])
        with self.env():
            self.assertFalse(personal_query("my passport")[0])

    def test_names_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "names.txt"
            path.write_text("# family\nLena\nPaula, Max\n", encoding="utf-8")
            with self.env(PERSONAL_DETECT_V2="true", PERSONAL_FACT_NAMES_FILE=str(path)):
                self.assertEqual(crosslingual.personal_names(), frozenset({"lena", "paula", "max"}))
                self.assertTrue(personal_query("where does Lena live")[0])
            with self.env(
                PERSONAL_DETECT_V2="true",
                PERSONAL_FACT_NAMES_FILE=str(path),
                PERSONAL_FACT_NAMES="Nora",
            ):
                self.assertEqual(
                    crosslingual.personal_names(), frozenset({"nora", "lena", "paula", "max"})
                )

    def test_missing_names_file_is_ignored(self):
        with self.env(
            PERSONAL_DETECT_V2="true", PERSONAL_FACT_NAMES_FILE="/nonexistent/names.invalid"
        ):
            self.assertEqual(crosslingual.personal_names(), frozenset())
            self.assertFalse(personal_query("where does Lena live")[0])

    def test_names_fold_diacritics(self):
        with self.env(PERSONAL_DETECT_V2="true", PERSONAL_FACT_NAMES="Jörg"):
            self.assertTrue(personal_query("where does Jorg live")[0])
            self.assertTrue(personal_query("wo wohnt Jörg")[0])


class MergeDuplicatesTests(unittest.TestCase):
    def test_merge_translated_collapses_repeated_rows_in_both_lists(self):
        first = row("a.md")
        merged = merge_translated([first, dict(first)], [dict(first), dict(first)], 10)
        self.assertEqual([r["path"] for r in merged], ["a.md"])


class RetrievalPathTests(unittest.TestCase):
    def test_lexical_pass_plain_fallback_when_store_rejects_kwargs(self):
        store = Mock(spec=["search"])
        store.search.side_effect = [TypeError("no kwargs"), [row("a.md")]]
        self.assertEqual([r["path"] for r in server._lexical_pass("q", 5, store)], ["a.md"])

    def test_path_restricted_pass_requires_store_support(self):
        store = Mock(spec=["search"])
        store.search.side_effect = TypeError("no kwargs")
        self.assertEqual(server._lexical_pass("q", 5, store, paths=["USER.md"]), [])

    def test_lexical_pass_collapses_duplicate_identities(self):
        store = Mock(spec=["search"])
        duplicate = row("a.md")
        store.search.return_value = [duplicate, dict(duplicate)]
        self.assertEqual(len(server._lexical_pass("q", 5, store)), 1)

    def test_personal_candidate_failure_keeps_the_lane(self):
        rows = [row("a.md")]
        settings = {"paths": ["USER.md"], "rank": 3}
        with patch.object(server, "_lexical_pass", side_effect=RuntimeError("down")):
            boosted = server._with_personal_boost(rows, "q", None, Mock(spec=["search"]), settings)
        self.assertEqual([r["path"] for r in boosted], ["a.md"])

    def test_personal_boost_skips_fetch_when_the_file_is_present(self):
        rows = [row("r0.md"), row("USER.md", 0.1)]
        settings = {"paths": ["USER.md"], "rank": 3}
        with patch.object(server, "_lexical_pass") as fetch:
            boosted = server._with_personal_boost(rows, "q", None, Mock(spec=["search"]), settings)
        fetch.assert_not_called()
        self.assertEqual([r["path"] for r in boosted], ["r0.md", "USER.md"])


class StorePathFilterTests(unittest.TestCase):
    def test_empty_path_filter_returns_nothing(self):
        store = SQLiteStore()
        self.addCleanup(store.close)
        store.upsert_file("a.md", "d", [("c", "H", "alpha", 1)])
        self.assertEqual(store.search("alpha", paths=[]), [])
        self.assertEqual(store.search("alpha", paths=["a.md"])[0]["path"], "a.md")


if __name__ == "__main__":
    unittest.main()
