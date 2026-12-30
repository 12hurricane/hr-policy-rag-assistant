from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


# Access rules (inaraX Part 5): every policy declares which roles may
# retrieve it. Search filters on this BEFORE reranking/generation, so a
# restricted passage is never even seen by the answer step.
ROLES = ("employee", "contractor", "manager", "hr")
ALL_ROLES = ROLES


def normalize_roles(roles) -> tuple[str, ...]:
    """Validate/normalise a role collection; raises ValueError if invalid."""
    if roles is None:
        return ALL_ROLES
    if isinstance(roles, str):
        roles = roles.replace(";", ",").split(",")
    cleaned = tuple(dict.fromkeys(str(r).strip().lower() for r in roles if str(r).strip()))
    if not cleaned:
        raise ValueError("allowed_roles must contain at least one role")
    unknown = [r for r in cleaned if r not in ROLES]
    if unknown:
        raise ValueError(f"Unknown role(s): {', '.join(unknown)} (use: {', '.join(ROLES)})")
    return cleaned


def normalize_role(role: str | None) -> str:
    role = (role or "employee").strip().lower()
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role} (use: {', '.join(ROLES)})")
    return role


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
    allowed_roles: tuple[str, ...] = ALL_ROLES
    id: str = field(default_factory=lambda: _id("doc"))
    status: DocumentStatus = DocumentStatus.ACTIVE
    version: int = 1                # current version; only this is indexed
    retired_versions: list[int] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        self.allowed_roles = normalize_roles(self.allowed_roles)


@dataclass
class Chunk:
    document_id: str
    document_title: str
    text: str
    section: str = ""               # nearest heading, used in citations
    position: int = 0
    version: int = 1                # document version this chunk came from
    allowed_roles: tuple[str, ...] = ALL_ROLES
    id: str = field(default_factory=lambda: _id("chk"))


@dataclass
class ReindexJob:
    """Flow 1 unit of work: one document change -> one reindex job."""
    document_id: str
    action: str                     # added | updated | withdrawn
    version: int = 1                # document version after the change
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
    score: float                    # retrieval (cosine) score
    version: int = 1                # policy version cited (Part 5)
    rerank_score: float = 0.0       # score after reranking


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[Citation]
    grounded: bool                  # False => "not in the policies", no guessing
    role: str = "employee"
    query_log_id: str = ""


@dataclass
class QueryLog:
    """Part 5 log: question, role, sources used (with versions), answer.

    Ungrounded questions are logged too (sources=[]) so HR can spot real
    gaps in the policies / access rules.
    """
    question: str
    role: str
    answer: str
    grounded: bool
    sources: list[dict] = field(default_factory=list)
    id: str = field(default_factory=lambda: _id("qry"))
    created_at: float = field(default_factory=time.time)
