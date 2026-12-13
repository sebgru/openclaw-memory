from memory_store.fusion import demote_document_variants, fuse_scopes


def test_document_variants_preserved_and_demoted(monkeypatch):
    a = {
        "source": "document",
        "path": "docs/Contract.pdf",
        "heading": "Contract",
        "line": 1,
        "text": "one",
    }
    b = {**a, "path": "docs/Contract_apostille_trans.md", "line": 99, "text": "different"}
    others = [
        {"source": "document", "path": f"docs/other{i}.pdf", "heading": "Other", "text": str(i)}
        for i in range(11)
    ]
    rows = [b, a, *others]
    monkeypatch.delenv("DOCUMENT_VARIANT_DEDUP", raising=False)
    assert demote_document_variants(rows) == rows
    monkeypatch.setenv("DOCUMENT_VARIANT_DEDUP", "true")
    assert len(fuse_scopes([("documents", [a, b])])) == 2
    result = demote_document_variants(rows)
    assert result[0] == b and result[10] == a and len(result) == len(rows)
    assert demote_document_variants([a, {**b, "path": "else/Contract-x.pdf"}]) == [
        a,
        {**b, "path": "else/Contract-x.pdf"},
    ]


def test_ineligible_row(monkeypatch):
    monkeypatch.setenv("DOCUMENT_VARIANT_DEDUP", "1")
    row = {"source": "mail"}
    assert demote_document_variants([row]) == [row]


def test_deep_copies_are_not_promoted_and_unrelated_displacement_is_bounded(monkeypatch):
    monkeypatch.setenv("DOCUMENT_VARIANT_DEDUP", "1")
    root = {"source": "document", "path": "docs/Contract.pdf", "heading": "Contract"}
    top_copy = {**root, "path": "docs/Contract_signed.pdf"}
    deep_copy = {**root, "path": "docs/Contract_copy.pdf"}
    other = [{"source": "memory", "path": f"other-{i}"} for i in range(14)]
    rows = [root, top_copy, *other[:11], deep_copy, *other[11:]]
    result = demote_document_variants(rows)
    assert result.index(top_copy) == 10
    assert result.index(deep_copy) >= rows.index(deep_copy)
    assert result.index(other[9]) <= rows.index(other[9]) + 1


def test_deep_copy_at_eleven_is_not_pulled_into_top_ten(monkeypatch):
    monkeypatch.setenv("DOCUMENT_VARIANT_DEDUP", "1")
    root = {"source": "document", "path": "docs/Contract.pdf", "heading": "Contract"}
    first = {**root, "path": "docs/Contract_signed.pdf"}
    deep = {**root, "path": "docs/Contract_other.pdf"}
    others = [{"source": "memory", "path": f"other-{i}"} for i in range(10)]
    rows = [root, first, *others[:8], deep, *others[8:]]
    result = demote_document_variants(rows)
    assert result.index(first) == 10
    assert result.index(deep) >= 10
    assert result.index(others[8]) == 9


def test_insufficient_noncopy_fillers_keeps_original_order(monkeypatch):
    monkeypatch.setenv("DOCUMENT_VARIANT_DEDUP", "1")
    root = {"source": "document", "path": "docs/Contract.pdf", "heading": "Contract"}
    copy = {**root, "path": "docs/Contract_signed.pdf"}
    rows = [root, copy]
    assert demote_document_variants(rows) == rows
