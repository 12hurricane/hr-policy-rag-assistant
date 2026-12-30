"""Chunker: split a policy into searchable passages (Flow 1, step 2).

Splits on Markdown headings first so every chunk knows its section
(needed for citations like "Leave Policy, section: Sick Leave"),
then packs paragraphs up to a size limit with a small overlap.
"""
from __future__ import annotations

import re

from .models import Chunk, Document

MAX_CHARS = 700
OVERLAP_CHARS = 120


def _sections(text: str) -> list[tuple[str, str]]:
    """Return [(section_heading, body), ...]."""
    parts: list[tuple[str, str]] = []
    heading, buf = "", []
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)$", line.strip())
        if m:
            if buf:
                parts.append((heading, "\n".join(buf).strip()))
            heading, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if buf:
        parts.append((heading, "\n".join(buf).strip()))
    return [(h, b) for h, b in parts if b]


def chunk_document(doc: Document) -> list[Chunk]:
    chunks: list[Chunk] = []
    position = 0
    for heading, body in _sections(doc.content):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        current = ""
        for para in paragraphs:
            if current and len(current) + len(para) + 2 > MAX_CHARS:
                chunks.append(Chunk(doc.id, doc.title, current, heading, position))
                position += 1
                current = current[-OVERLAP_CHARS:] + "\n\n" + para
            else:
                current = f"{current}\n\n{para}" if current else para
            # A single very long paragraph: hard-split it.
            while len(current) > MAX_CHARS * 2:
                chunks.append(Chunk(doc.id, doc.title, current[:MAX_CHARS], heading, position))
                position += 1
                current = current[MAX_CHARS - OVERLAP_CHARS:]
        if current.strip():
            chunks.append(Chunk(doc.id, doc.title, current.strip(), heading, position))
            position += 1
    return chunks
