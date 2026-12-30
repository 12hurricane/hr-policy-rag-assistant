"""Reranking (inaraX Part 5, Flow 2 step 2).

Vector search returns a wide pool of *permitted* passages; reranking
re-orders them with cheap lexical signals so the section that actually
answers the question (e.g. "Leave Carryover") ranks above loosely
related passages (e.g. "Sick Leave"). In production this slot is where
a cross-encoder reranker would go, behind the same interface.
"""
from __future__ import annotations

from .embeddings import tokenize
from .models import Chunk


def rerank(
    question: str, hits: list[tuple[Chunk, float]]
) -> list[tuple[Chunk, float, float]]:
    """Return [(chunk, retrieval_score, rerank_score), ...] best first."""
    q_tokens = set(tokenize(question))
    q_phrase = " ".join(question.lower().split())
    scored: list[tuple[Chunk, float, float]] = []
    for chunk, score in hits:
        section_tokens = set(tokenize(chunk.section))
        title_tokens = set(tokenize(chunk.document_title))
        text_tokens = set(tokenize(chunk.text))
        overlap = len(q_tokens & text_tokens) / max(len(q_tokens), 1)
        # A heading that names the topic is the strongest relevance signal.
        section_match = len(q_tokens & section_tokens) / max(len(section_tokens), 1)
        title_match = len(q_tokens & title_tokens) / max(len(title_tokens), 1)
        phrase = 1.0 if q_phrase and q_phrase in chunk.text.lower() else 0.0
        rerank_score = (
            score
            + 0.35 * overlap
            + 0.45 * section_match
            + 0.15 * title_match
            + 0.25 * phrase
        )
        scored.append((chunk, score, rerank_score))
    scored.sort(key=lambda item: item[2], reverse=True)
    return scored
