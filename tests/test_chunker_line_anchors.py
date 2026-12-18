from memory_store.chunker import chunk_markdown


def test_section_chunk_anchors_first_text_line_not_blank_line():
    text = "# Title\n\nintro\n\n## File delivery\n\nSend files as attachments.\n"
    chunks = chunk_markdown(text)
    lines = text.splitlines()
    for chunk in chunks:
        assert lines[chunk.start_line - 1].strip() == chunk.text.splitlines()[0].strip()
    assert [c.start_line for c in chunks] == [3, 7]


def test_split_section_chunks_anchor_their_own_paragraph():
    first, second = "a" * 90, "b" * 90
    text = f"## H\n\n{first}\n\n{second}\n"
    chunks = chunk_markdown(text, max_chars=100)
    assert [(c.text[0], c.start_line) for c in chunks] == [("a", 3), ("b", 5)]


def test_oversized_paragraph_parts_use_real_line_offsets():
    body = "\n".join(["x" * 60] * 4)
    chunks = chunk_markdown(f"## H\n{body}\n", max_chars=100)
    text_lines = f"## H\n{body}\n".splitlines()
    assert chunks[0].start_line == 2
    for chunk in chunks:
        assert 2 <= chunk.start_line <= len(text_lines)
        assert chunk.text[:10] in text_lines[chunk.start_line - 1]
