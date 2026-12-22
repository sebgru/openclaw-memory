"""Synthetic invariants for the mail-only cosine-base correction."""

from unittest.mock import Mock

import pytest

from memory_store import server
from memory_store.indexer import Indexer
from memory_store.qdrant import point_id
from memory_store.sqlite_store import SQLiteStore


@pytest.mark.parametrize("mail_scope", [True, False])
@pytest.mark.parametrize("rank_fusion", [True, False])
@pytest.mark.parametrize("overlap", ["none", "lexical", "fuzzy", "both", "exact"])
def test_vector_base_once_with_overlapping_evidence(
    tmp_path, monkeypatch, mail_scope, rank_fusion, overlap
):
    root = tmp_path / "messages"
    root.mkdir()
    (root / "target.md").write_text("# Invented\nSynthetic target text")
    selected = SQLiteStore(str(tmp_path / "index.sqlite"))
    Indexer(root, selected).scan()
    chunk = dict(selected.db.execute("SELECT * FROM chunks").fetchone())
    lexical_row = {**chunk, "text": chunk["body"], "score": 2.0}
    vector_row = {**lexical_row, "id": point_id(chunk["id"]), "score": 0.8}
    monkeypatch.setattr(server, "mail_store", selected if mail_scope else None)
    monkeypatch.setattr(server._search_state, "rank_fusion", rank_fusion, raising=False)
    monkeypatch.setattr(server.embedder, "embed_query", lambda q: [0.0])
    monkeypatch.setattr(
        selected, "search", lambda *a: [lexical_row] if overlap in {"lexical", "both"} else []
    )
    monkeypatch.setattr(
        selected, "search_exact", lambda *a: [lexical_row] if overlap == "exact" else []
    )
    monkeypatch.setattr(
        selected, "search_fuzzy", lambda *a: [lexical_row] if overlap in {"fuzzy", "both"} else []
    )
    # Keep bonuses explicit so the invariant also detects lost/doubled bonuses.
    monkeypatch.setattr(server, "exact_match_bonus", lambda *a: (0.2, True))
    try:
        vector_only = overlap == "none"
        base = 0.8 if mail_scope or vector_only else 0
        lexical = 1 / 61 if overlap in {"lexical", "both", "exact"} else 0
        fuzzy = server.FUZZY_RANK_WEIGHT / 61 if overlap in {"fuzzy", "both"} else 0
        result = server.hybrid_search(
            "invented query", 3, selected, Mock(search=lambda *a: [vector_row])
        )[0]
        expected = lexical + fuzzy + 1 / 61
        assert result["score"] == pytest.approx(
            expected + (0.2 / 61 if rank_fusion else base + 0.2)
        )
        assert result["semantic_similarity"] == 0.8
        assert result["exact_match"] is True
        if rank_fusion:
            assert result["legacy_candidate_score"] == pytest.approx(expected + base + 0.2)
        # Lexical-only fallback must not receive a phantom cosine base.
        fallback = server.hybrid_search(
            "invented query", 3, selected, Mock(search=Mock(side_effect=OSError))
        )
        assert server._search_state.lexical_fallback is True
        if fallback:
            assert fallback[0]["semantic_similarity"] == 0
            assert fallback[0]["score"] == pytest.approx(
                lexical + fuzzy + (0.2 / 61 if rank_fusion else 0.2)
            )
    finally:
        selected.close()
