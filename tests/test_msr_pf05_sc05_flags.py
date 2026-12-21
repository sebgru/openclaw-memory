from memory_store import crosslingual, fusion, nimble

QUERY = "what is the communication convention for sending me files?"


def test_convention_attribute_is_flag_gated(monkeypatch):
    monkeypatch.delenv("PERSONAL_DETECT_CONVENTIONS", raising=False)
    assert crosslingual.personal_query(QUERY) == (False, None)
    monkeypatch.setenv("PERSONAL_DETECT_CONVENTIONS", "1")
    assert crosslingual.personal_query(QUERY) == (True, "attribute:me convention")
    assert crosslingual.personal_query("what are the coding conventions?") == (False, None)


def _doc(name, heading="Salary"):
    return {"source": "document", "path": f"contracts/{name}.md", "heading": heading}


def test_dated_variants_prefer_signed_and_defer_draft(monkeypatch):
    rows = [_doc("2026-01-26 contract"), _doc("other")] + [_doc(f"f{i}") for i in range(10)]
    rows.insert(2, _doc("2026-01-29 contract-signed"))
    monkeypatch.setenv("DOCUMENT_VARIANT_DEDUP", "1")
    monkeypatch.delenv("DOCUMENT_VARIANT_DATED", raising=False)
    assert fusion.demote_document_variants(list(rows))[0]["path"].endswith("26 contract.md")
    monkeypatch.setenv("DOCUMENT_VARIANT_DATED", "1")
    out = [row["path"] for row in fusion.demote_document_variants(list(rows))]
    assert out[0] == "contracts/2026-01-29 contract-signed.md"
    assert out.index("contracts/2026-01-26 contract.md") >= 10


def test_exact_transcript_rows_join_rerank_pool(monkeypatch):
    rows = [
        {"source": "archive", "exact_match": True, "text": "echo"},
        {"source": "memory", "exact_match": True, "text": "pinned"},
        {"source": "document", "text": "answer"},
    ]
    monkeypatch.setattr(nimble, "settings", lambda: ("http://x", 1, 15))
    monkeypatch.setattr(nimble, "_skip_until", 0)
    monkeypatch.setattr(
        nimble,
        "_score_all",
        lambda e, d, q, items: [1.0 if i["text"] == "answer" else 0.0 for i in items],
    )
    monkeypatch.delenv("NIMBLE_RERANK_EXACT_TRANSCRIPTS", raising=False)
    monkeypatch.setenv("RERANK_TRANSCRIPT_ECHO_GUARD", "0")
    assert [r["text"] for r in nimble.rerank("q", rows)] == ["echo", "pinned", "answer"]
    # The transcript echo guard (default on) reranks transcript exact rows by itself.
    monkeypatch.delenv("RERANK_TRANSCRIPT_ECHO_GUARD")
    assert [r["text"] for r in nimble.rerank("q", rows)] == ["pinned", "answer", "echo"]
    monkeypatch.setenv("NIMBLE_RERANK_EXACT_TRANSCRIPTS", "1")
    monkeypatch.setenv("RERANK_TRANSCRIPT_ECHO_GUARD", "0")
    assert [r["text"] for r in nimble.rerank("q", rows)] == ["pinned", "answer", "echo"]


def test_variant_key_ignores_non_documents_and_headingless_rows():
    assert fusion._variant_key({"source": "memory", "path": "a.md", "heading": "x"}) is None
    assert fusion._variant_key({"source": "document", "path": ""}) is None
    assert fusion._variant_key({"source": "document", "path": "c/a.md", "heading": ""}) is None


def test_final_variant_only_swaps_with_its_own_draft():
    rows = [_doc("2026-01-26 contract"), _doc("2026-01-29 memo-signed"), _doc("x-final", "Other")]
    out = [row["path"] for row in fusion._prefer_final_variants(rows)]
    assert out == [row["path"] for row in rows]
