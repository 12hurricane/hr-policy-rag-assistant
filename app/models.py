from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class DocumentStatus(str, Enum):
    ACTIVE = "active"
    WITHDRAWN = "withdrawn"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class Document:
    title: str
    content: str
    source: str = "manual"          # filename / HR system reference
    id: str = field(default_factory=lambda: _id("doc"))
    status: DocumentStatus = DocumentStatus.ACTIVE
    version: int = 1
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


@dataclass
class Chunk:
    document_id: str
    document_title: str
    text: str
    section: str = ""               # nearest heading, used in citations
    position: int = 0
    id: str = field(default_factory=lambda: _id("chk"))


@dataclass
class ReindexJob:
    """Flow 1 unit of work: one document change -> one reindex job."""
    document_id: str
    action: str                     # added | updated | withdrawn
    id: str = field(default_factory=lambda: _id("job"))
    status: JobStatus = JobStatus.QUEUED
    chunks_indexed: int = 0
    error: str = ""
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None


@dataclass
class Citation:
    document_id: str
    document_title: str
    section: str
    excerpt: str
    score: float


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[Citation]
    grounded: bool                  # False => "not in the policies", no guessing
