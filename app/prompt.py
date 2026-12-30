"""Prompt builder (inaraX Part 5, Flow 2 step 3).

Combines the system instructions, the employee's question and the top
(permitted, reranked) passages — each labelled with document, section
and version so generation can cite exactly where an answer came from.
"""
from __future__ import annotations

from dataclasses import dataclass

from .models import Citation

SYSTEM_PROMPT = (
    "You are an HR policy assistant. Answer using ONLY the policy passages "
    "provided. Cite every claim with its passage number like [1], and name "
    "the policy, section and version. If the passages do not answer the "
    "question, say you could not find it in the current HR policies and "
    "point the person to HR instead of guessing."
)


@dataclass
class Prompt:
    system: str
    user: str

    def messages(self) -> list[dict]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]


def build_prompt(question: str, citations: list[Citation]) -> Prompt:
    passages = "\n\n".join(
        f"[{i}] {c.document_title} v{c.version}"
        + (f", section: {c.section}" if c.section else "")
        + f"\n{c.excerpt}"
        for i, c in enumerate(citations, 1)
    )
    user = f"Policy passages:\n{passages}\n\nQuestion: {question}"
    return Prompt(system=SYSTEM_PROMPT, user=user)
