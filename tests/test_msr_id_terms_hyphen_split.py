from memory_store import server
from memory_store.sqlite_store import SQLiteStore, _lexical_terms

QUERY = "PR#52 is merged already"
KEY = {"path": "memory/2026-12-04.md", "heading": "", "text": "PR #52 was merged today."}
DECOY = {"path": "memory/2026-10-07.md", "heading": "", "text": "PR #3 is already merged."}
SUBSTRING = {"path": "memory/x.md", "heading": "", "text": "PR #520 merged already"}


def test_id_terms_off_ignores_identifier_tokens(monkeypatch):
    monkeypatch.delenv("EXACT_MATCH_ID_TERMS", raising=False)
    assert server.exact_match_bonus(QUERY, DECOY) == (server.FULL_COVERAGE_BOOST, False)
    key_score, _ = server.exact_match_bonus(QUERY, KEY)
    assert key_score == server.TERM_COVERAGE_WEIGHT * 1 / 2
    assert server.exact_match_bonus("v2 ok", KEY) == (0.0, False)


def test_id_terms_on_counts_identifier_tokens_as_whole_words(monkeypatch):
    monkeypatch.setenv("EXACT_MATCH_ID_TERMS", "1")
    # terms: merged, already, pr (too short, no digit -> dropped), 52
    key_score, exact = server.exact_match_bonus(QUERY, KEY)
    decoy_score, _ = server.exact_match_bonus(QUERY, DECOY)
    assert not exact
    assert key_score == server.TERM_COVERAGE_WEIGHT * 2 / 3
    assert decoy_score == server.TERM_COVERAGE_WEIGHT * 2 / 3
    # "52" must not match inside "520"
    assert server.exact_match_bonus(QUERY, SUBSTRING)[0] == server.TERM_COVERAGE_WEIGHT * 2 / 3
    full = {"path": "memory/y.md", "heading": "", "text": "PR #52 merged already"}
    assert server.exact_match_bonus("merged already PR 52", full) == (
        server.FULL_COVERAGE_BOOST,
        False,
    )
    # identifier tokens also match whole words of the path
    in_path = {"path": "models/qwen2-5vl-3b.md", "heading": "", "text": "vision"}
    assert server.exact_match_bonus("qwen2 5vl 3b", in_path)[0] == server.FULL_COVERAGE_BOOST
    # short digit-only queries now yield terms
    assert server.exact_match_bonus("v2 ok", {"path": "a.md", "text": "v2"}) == (
        server.TERM_COVERAGE_WEIGHT,
        False,
    )


def test_id_terms_on_keeps_fuzzy_and_plain_terms(monkeypatch):
    monkeypatch.setenv("EXACT_MATCH_ID_TERMS", "true")
    item = {"path": "a.md", "heading": "", "text": "nothing"}
    assert server.exact_match_bonus("fussmatte 7", item, fuzzy_terms=("fussmatte",)) == (
        server.TERM_COVERAGE_WEIGHT,
        False,
    )
    assert server.exact_match_bonus("ok", item) == (0.0, False)


def test_hyphen_split_off_keeps_phrase_only(monkeypatch):
    monkeypatch.delenv("LEXICAL_HYPHEN_SPLIT", raising=False)
    assert _lexical_terms("the earlier credit-data analysis?") == [
        "the",
        "earlier",
        "credit-data",
        "analysis?",
    ]


def test_hyphen_split_on_appends_parts_once(monkeypatch):
    monkeypatch.setenv("LEXICAL_HYPHEN_SPLIT", "1")
    assert _lexical_terms("credit-data credit x-ray end-to-end-test?") == [
        "credit-data",
        "credit",
        "x-ray",
        "end-to-end-test?",
        "data",
        "ray",
        "end",
        "test",
    ]
    assert _lexical_terms("rechnung-pdf", expand=True) == ["rechnung-pdf", "rechnung", "pdf"]
    assert _lexical_terms("rechnung foo--bar", expand=True) == [
        "rechnung",
        "foo--bar",
        "invoice",
        "foo",
        "bar",
    ]


def test_hyphen_split_widens_fts_search(monkeypatch, tmp_path):
    store = SQLiteStore(str(tmp_path / "m.db"), 8)
    store.upsert_file("notes.md", "digest", [("c1", "Credits", "the credit analysis from July", 1)])
    monkeypatch.delenv("LEXICAL_HYPHEN_SPLIT", raising=False)
    assert store.search("credit-data", 5) == []
    monkeypatch.setenv("LEXICAL_HYPHEN_SPLIT", "1")
    assert [row["path"] for row in store.search("credit-data", 5)] == ["notes.md"]
    store.close()
