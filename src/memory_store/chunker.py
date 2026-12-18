"""Small, dependency-free Markdown scanner/chunker."""

import re
from dataclasses import dataclass

# Bump whenever chunk boundaries, chunk text or line anchors change. The main
# index folds it into each file digest and the document index into its index
# profile, so already indexed files are re-chunked instead of keeping old chunks.
# 2: chunks are anchored at their first text line (v1.38.0).
CHUNKER_VERSION = 2


@dataclass(frozen=True)
class MarkdownChunk:
    heading: str
    text: str
    start_line: int


_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def chunk_markdown(markdown: str, max_chars: int = 1600) -> list[MarkdownChunk]:
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    sections: list[tuple[str, int, list[str]]] = []
    heading = ""
    start = 1
    lines: list[str] = []
    for number, line in enumerate(markdown.splitlines(), 1):
        match = _HEADING.match(line)
        if match:
            if any(x.strip() for x in lines):
                sections.append((heading, start, lines))
            heading, start, lines = match.group(2), number, []
        else:
            if not lines:
                start = number
            lines.append(line)
    if any(x.strip() for x in lines):
        sections.append((heading, start, lines))
    chunks: list[MarkdownChunk] = []
    for title, start_line, body in sections:
        current = ""
        current_line = start_line
        for paragraph, paragraph_line in _paragraphs(body, start_line):
            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if current and len(candidate) > max_chars:
                chunks.append(MarkdownChunk(title, current, current_line))
                current, current_line = paragraph, paragraph_line
            elif len(candidate) <= max_chars:
                if not current:
                    current_line = paragraph_line
                current = candidate
            else:
                for offset in range(0, len(paragraph), max_chars):
                    part = paragraph[offset : offset + max_chars]
                    part_line = paragraph_line + paragraph.count("\n", 0, offset)
                    chunks.append(MarkdownChunk(title, part, part_line))
                current = ""
        if current:
            chunks.append(MarkdownChunk(title, current, current_line))
    return chunks


def _paragraphs(body: list[str], first_line: int) -> list[tuple[str, int]]:
    """Blank-line separated paragraphs with the 1-based line of their first text line."""
    paragraphs: list[tuple[str, int]] = []
    run: list[str] = []
    run_line = first_line
    for number, line in enumerate(body, first_line):
        if line.strip():
            if not run:
                run_line = number
            run.append(line)
        elif run:
            paragraphs.append(("\n".join(run).strip(), run_line))
            run = []
    if run:
        paragraphs.append(("\n".join(run).strip(), run_line))
    return paragraphs
