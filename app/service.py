"""RAG service: the two flows from the inaraX Masterclass (Parts 2 + 5).

Flow 1 (prepare documents): add / update / withdraw a policy
        -> reindex job -> parser -> chunker -> embedding -> search index
        Updates create a new version and retire the old one; only the
        current version, with its access rules, lives in the index.
Flow 2 (answer a question): question -> access-filtered search
        -> reranking -> prompt builder -> generation (extractive by
        default, optional LLM) -> query log. Answers cite document,
        section and version, or honestly say "not in the policies".
"""
from __future__ import annotations

import os
import re
import threading
import time

from .chunker import chunk_document
from .embeddings import tokenize
from .generation import generate
from .index import SearchIndex
from .models import (
    Answer, Citation, Document, DocumentStatus, JobStatus, QueryLog,
    ReindexJob, normalize_role, normalize_roles,
)
from .parser import parse_text
from .prompt import build_prompt
from .reranker import rerank

MIN_SCORE = 0.08   # below this, retrieval is too weak to answer from
NOT_FOUND = ("I could not find this in the current HR policies. "
             "Please check with the HR team instead of relying on a guess.")


class RagService:
    def __init__(self, index: SearchIndex | None = None) -> None:
        self.index = index or SearchIndex()
        self.documents: dict[str, Document] = {}
        self.jobs: list[ReindexJob] = []
        self.query_log: list[QueryLog] = []
        self._lock = threading.RLock()

    # ---------------- Flow 1: prepare the documents --------------------
    def add_document(self, title: str, content: str, source: str = "manual",
                     allowed_roles=None) -> tuple[Document, ReindexJob]:
        doc = Document(title=title.strip(), content=parse_text(content),
                       source=source, allowed_roles=normalize_roles(allowed_roles))
        with self._lock:
            self.documents[doc.id] = doc
        return doc, self._run_job(doc, "added")

    def update_document(self, document_id: str, content: str,
                        title: str | None = None,
                        allowed_roles=None) -> tuple[Document, ReindexJob]:
        doc = self._get(document_id)
        # Part 5 versioning: publish version N+1, retire version N. The
        # index replaces the chunks, so search only finds the new rule.
        doc.retired_versions.append(doc.version)
        doc.version += 1
        doc.content = parse_text(content)
        if title:
            doc.title = title.strip()
        if allowed_roles is not None:
            doc.allowed_roles = normalize_roles(allowed_roles)
        doc.status = DocumentStatus.ACTIVE
        doc.updated_at = time.time()
        return doc, self._run_job(doc, "updated")

    def withdraw_document(self, document_id: str) -> tuple[Document, ReindexJob]:
        doc = self._get(document_id)
        if doc.status != DocumentStatus.WITHDRAWN:
            doc.retired_versions.append(doc.version)
        doc.status = DocumentStatus.WITHDRAWN
        doc.updated_at = time.time()
        return doc, self._run_job(doc, "withdrawn")

    def _run_job(self, doc: Document, action: str) -> ReindexJob:
        """Reindex job: parser output -> chunker -> embedding -> index.
        Runs inline here; in production push it to a queue (Celery/RQ)
        so uploads return immediately - the job record stays the same."""
        job = ReindexJob(document_id=doc.id, action=action, version=doc.version)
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
    def ask(self, question: str, top_k: int = 4, role: str = "employee") -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question is empty")
        role = normalize_role(role)

        # 1) Search: wide pool, access-filtered by role inside the index.
        pool = self.index.search(question, top_k=max(top_k * 3, 12), role=role)
        # 2) Rerank: the section that answers the question ranks first.
        q_tokens = set(tokenize(question))
        hits = []
        for chunk, score, rerank_score in rerank(question, pool):
            if score < MIN_SCORE:
                continue
            # Grounding guard: a single common word ("company") must not
            # make an unrelated passage look like an answer.
            matched = q_tokens & set(tokenize(f"{chunk.section} {chunk.text}"))
            # Majority of the question's content words must be present:
            # "employee annual bonus percentage" must not match Annual
            # Leave on just "employee" + "annual" (contractor scenario).
            if len(matched) * 2 > len(q_tokens) or (len(q_tokens) <= 2 and matched):
                hits.append((chunk, score, rerank_score))
            if len(hits) >= top_k:
                break

        if hits:
            # Drop loosely related passages far below the best rerank score.
            cutoff = max(0.35, hits[0][2] * 0.5)
            hits = [h for h in hits if h[2] >= cutoff]
        if not hits:
            # No permitted passage matched: say so, never guess. The log
            # records the gap so HR can spot missing/restricted policies.
            answer = Answer(question=question, answer=NOT_FOUND,
                            citations=[], grounded=False, role=role)
            return self._log(answer)

        citations = [
            Citation(c.document_id, c.document_title, c.section,
                     excerpt=_best_sentences(question, c.text),
                     score=round(s, 4), version=c.version,
                     rerank_score=round(r, 4))
            for c, s, r in hits
        ]
        # 3) Prompt builder + 4) generation (extractive / optional LLM).
        text = generate(build_prompt(question, citations), citations)
        answer = Answer(question=question, answer=text, citations=citations,
                        grounded=True, role=role)
        # 5) Log question, sources (with versions) and answer.
        return self._log(answer)

    def _log(self, answer: Answer) -> Answer:
        entry = QueryLog(
            question=answer.question, role=answer.role, answer=answer.answer,
            grounded=answer.grounded,
            sources=[{
                "document_id": c.document_id,
                "document_title": c.document_title,
                "section": c.section,
                "version": c.version,
                "score": c.score,
                "rerank_score": c.rerank_score,
            } for c in answer.citations],
        )
        with self._lock:
            self.query_log.append(entry)
        answer.query_log_id = entry.id
        return answer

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
                    raw = fh.read()
                content, allowed_roles = _split_front_matter(raw)
                title = _title_from(content) or name.rsplit(".", 1)[0].replace("-", " ").title()
                self.add_document(title, content, source=name,
                                  allowed_roles=allowed_roles)
                count += 1
        return count


def _split_front_matter(raw: str) -> tuple[str, tuple[str, ...] | None]:
    """Sample policies may declare access rules in front matter:

        ---
        allowed_roles: employee, manager, hr
        ---
    """
    m = re.match(r"^---\n(.*?)\n---\n", raw, re.DOTALL)
    if not m:
        return raw, None
    roles = None
    for line in m.group(1).splitlines():
        if line.strip().lower().startswith("allowed_roles:"):
            roles = normalize_roles(line.split(":", 1)[1])
    return raw[m.end():], roles


def _title_from(content: str) -> str:
    m = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
    return m.group(1).strip() if m else ""


def _best_sentences(question: str, text: str, limit: int = 2) -> str:
    q = set(tokenize(question))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")) if s.strip()]
    ranked = sorted(sentences, key=lambda s: len(q & set(tokenize(s))), reverse=True)
    chosen = [s for s in ranked[:limit] if len(q & set(tokenize(s))) > 0] or sentences[:1]
    return " ".join(chosen)
