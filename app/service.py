"""RAG service: the two flows from the inaraX Masterclass.

Flow 1 (prepare documents): add / update / withdraw a policy
        -> reindex job -> parser -> chunker -> embedding -> search index
Flow 2 (answer a question): question -> search index
        -> relevant passages -> answer that cites its sources,
           or an honest "not in the policies" when nothing matches.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request

from .chunker import chunk_document
from .index import SearchIndex
from .models import Answer, Citation, Document, DocumentStatus, JobStatus, ReindexJob
from .parser import parse_text

MIN_SCORE = 0.08   # below this, retrieval is too weak to answer from


class RagService:
    def __init__(self, index: SearchIndex | None = None) -> None:
        self.index = index or SearchIndex()
        self.documents: dict[str, Document] = {}
        self.jobs: list[ReindexJob] = []
        self._lock = threading.RLock()

    # ---------------- Flow 1: prepare the documents --------------------
    def add_document(self, title: str, content: str, source: str = "manual") -> tuple[Document, ReindexJob]:
        doc = Document(title=title.strip(), content=parse_text(content), source=source)
        with self._lock:
            self.documents[doc.id] = doc
        return doc, self._run_job(doc, "added")

    def update_document(self, document_id: str, content: str, title: str | None = None) -> tuple[Document, ReindexJob]:
        doc = self._get(document_id)
        doc.content = parse_text(content)
        if title:
            doc.title = title.strip()
        doc.status = DocumentStatus.ACTIVE
        doc.version += 1
        doc.updated_at = time.time()
        return doc, self._run_job(doc, "updated")

    def withdraw_document(self, document_id: str) -> tuple[Document, ReindexJob]:
        doc = self._get(document_id)
        doc.status = DocumentStatus.WITHDRAWN
        doc.version += 1
        doc.updated_at = time.time()
        return doc, self._run_job(doc, "withdrawn")

    def _run_job(self, doc: Document, action: str) -> ReindexJob:
        """Reindex job: parser output -> chunker -> embedding -> index.
        Runs inline here; in production push it to a queue (Celery/RQ)
        so uploads return immediately - the job record stays the same."""
        job = ReindexJob(document_id=doc.id, action=action)
        with self._lock:
            self.jobs.append(job)
        job.status = JobStatus.RUNNING
        try:
            if action == "withdrawn":
                self.index.remove_document(doc.id)
                job.chunks_indexed = 0
            else:
                job.chunks_indexed = self.index.index_document(chunk_document(doc))
            job.status = JobStatus.DONE
        except Exception as exc:  # job must record failure, not crash uploads
            job.status = JobStatus.FAILED
            job.error = str(exc)
        job.finished_at = time.time()
        return job

    # ---------------- Flow 2: answer a question ------------------------
    def ask(self, question: str, top_k: int = 4) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question is empty")
        from .embeddings import tokenize
        q_tokens = set(tokenize(question))
        hits = []
        for chunk, score in self.index.search(question, top_k):
            if score < MIN_SCORE:
                continue
            # Grounding guard: a single common word ("company") must not
            # make an unrelated passage look like an answer.
            matched = q_tokens & set(tokenize(f"{chunk.section} {chunk.text}"))
            if len(matched) >= 2 or (len(q_tokens) <= 2 and matched):
                hits.append((chunk, score))
        if not hits:
            return Answer(
                question=question,
                answer=("I could not find this in the current HR policies. "
                        "Please check with the HR team instead of relying on a guess."),
                citations=[], grounded=False,
            )
        citations = [
            Citation(c.document_id, c.document_title, c.section,
                     excerpt=_best_sentences(question, c.text), score=round(s, 4))
            for c, s in hits
        ]
        text = _llm_answer(question, citations) or _extractive_answer(citations)
        return Answer(question=question, answer=text, citations=citations, grounded=True)

    # ---------------- helpers ------------------------------------------
    def _get(self, document_id: str) -> Document:
        try:
            return self.documents[document_id]
        except KeyError:
            raise KeyError(f"Document not found: {document_id}") from None

    def list_documents(self) -> list[Document]:
        return sorted(self.documents.values(), key=lambda d: d.created_at)

    def load_sample_policies(self, folder: str) -> int:
        count = 0
        for name in sorted(os.listdir(folder)):
            if name.endswith((".md", ".txt")):
                with open(os.path.join(folder, name), encoding="utf-8") as fh:
                    content = fh.read()
                title = _title_from(content) or name.rsplit(".", 1)[0].replace("-", " ").title()
                self.add_document(title, content, source=name)
                count += 1
        return count


def _title_from(content: str) -> str:
    m = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
    return m.group(1).strip() if m else ""


def _best_sentences(question: str, text: str, limit: int = 2) -> str:
    from .embeddings import tokenize
    q = set(tokenize(question))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")) if s.strip()]
    ranked = sorted(sentences, key=lambda s: len(q & set(tokenize(s))), reverse=True)
    chosen = [s for s in ranked[:limit] if len(q & set(tokenize(s))) > 0] or sentences[:1]
    return " ".join(chosen)


def _extractive_answer(citations: list[Citation]) -> str:
    """No-LLM answer: quote the policy, cite every claim. Never invents."""
    lines = []
    for i, c in enumerate(citations, 1):
        where = f"{c.document_title}" + (f", section: {c.section}" if c.section else "")
        lines.append(f"{c.excerpt} [{i}] ({where})")
    return "\n".join(lines)


def _llm_answer(question: str, citations: list[Citation]) -> str | None:  # pragma: no cover
    """Optional generation step. Only when OPENAI_API_KEY is configured;
    the model is instructed to answer ONLY from the retrieved passages."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or os.getenv("USE_LLM", "").lower() not in {"1", "true", "yes"}:
        return None
    context = "\n\n".join(
        f"[{i}] {c.document_title} / {c.section}\n{c.excerpt}"
        for i, c in enumerate(citations, 1))
    payload = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "messages": [
            {"role": "system", "content":
             "Answer using ONLY the policy passages. Cite sources as [1], [2]. "
             "If the passages do not answer the question, say so."},
            {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"},
        ],
        "temperature": 0,
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)["choices"][0]["message"]["content"].strip()
    except Exception:
        return None  # fall back to the extractive, cited answer
