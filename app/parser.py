"""Document parser: turn uploaded files into plain text (Flow 1, step 1)."""
from __future__ import annotations

import io


def parse_bytes(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith((".txt", ".md", ".markdown")):
        return data.decode("utf-8", errors="replace")
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader  # optional dependency
        except ImportError as exc:  # pragma: no cover
            raise ValueError("PDF support needs the optional 'pypdf' package") from exc
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    raise ValueError(f"Unsupported file type: {filename} (use .txt, .md or .pdf)")


def parse_text(content: str) -> str:
    text = content.replace("\r\n", "\n").strip()
    if not text:
        raise ValueError("Document content is empty")
    return text
