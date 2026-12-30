"""Generation (inaraX Part 5, Flow 2 step 4).

Default: extractive — quote the permitted passages and cite document,
section and version. No API key, never invents.
Optional: an LLM writes the answer from the built prompt (passages
only), enabled with USE_LLM=1 + OPENAI_API_KEY; any failure falls back
to the extractive answer.
"""
from __future__ import annotations

import json
import os
import urllib.request

from .models import Citation
from .prompt import Prompt


def extractive_answer(citations: list[Citation]) -> str:
    lines = []
    for i, c in enumerate(citations, 1):
        where = f"{c.document_title} v{c.version}"
        if c.section:
            where += f", section: {c.section}"
        lines.append(f"{c.excerpt} [{i}] ({where})")
    return "\n".join(lines)


def llm_answer(prompt: Prompt) -> str | None:  # pragma: no cover - needs a key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or os.getenv("USE_LLM", "").lower() not in {"1", "true", "yes"}:
        return None
    payload = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "messages": prompt.messages(),
        "temperature": 0,
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)["choices"][0]["message"]["content"].strip()
    except Exception:
        return None  # fall back to the extractive, cited answer


def generate(prompt: Prompt, citations: list[Citation]) -> str:
    return llm_answer(prompt) or extractive_answer(citations)
