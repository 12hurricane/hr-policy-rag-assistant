"""FastAPI app.

Flow 1 endpoints: POST /documents, POST /documents/upload,
                  PUT /documents/{id}, POST /documents/{id}/withdraw, GET /jobs
Flow 2 endpoints: POST /ask (role-aware), GET /query-logs
Run:  uvicorn app.main:app --reload   then open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
from dataclasses import asdict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .models import ROLES
from .parser import parse_bytes
from .service import RagService

app = FastAPI(title="HR Policy RAG Assistant", version="2.0.0")
service = RagService()

_SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "policies")
if os.getenv("LOAD_SAMPLE_POLICIES", "1") == "1" and os.path.isdir(_SAMPLE_DIR):
    service.load_sample_policies(_SAMPLE_DIR)


class DocumentIn(BaseModel):
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    source: str = "manual"
    # Access rules: who may retrieve this policy (default: everyone).
    allowed_roles: list[str] = Field(default_factory=lambda: list(ROLES))


class DocumentUpdate(BaseModel):
    content: str = Field(min_length=1)
    title: str | None = None
    allowed_roles: list[str] | None = None


class QuestionIn(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=10)
    role: str = "employee"   # employee | contractor | manager | hr


def _doc_view(doc, job=None) -> dict:
    view = {k: v for k, v in asdict(doc).items() if k != "content"}
    view["status"] = doc.status.value
    view["allowed_roles"] = list(doc.allowed_roles)
    view["content_chars"] = len(doc.content)
    if job is not None:
        view["reindex_job"] = _job_view(job)
    return view


def _job_view(job) -> dict:
    view = asdict(job)
    view["status"] = job.status.value
    return view


@app.get("/health")
def health() -> dict:
    return {"status": "ok", **service.index.stats(),
            "query_logs": len(service.query_log)}


@app.get("/documents")
def list_documents() -> list[dict]:
    return [_doc_view(d) for d in service.list_documents()]


@app.post("/documents", status_code=201)
def add_document(payload: DocumentIn) -> dict:
    try:
        doc, job = service.add_document(payload.title, payload.content,
                                        payload.source, payload.allowed_roles)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _doc_view(doc, job)


@app.post("/documents/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    allowed_roles: str = Form("employee,contractor,manager,hr"),
) -> dict:
    try:
        content = parse_bytes(file.filename or "policy.txt", await file.read())
        title = (file.filename or "Policy").rsplit(".", 1)[0].replace("-", " ").replace("_", " ").title()
        doc, job = service.add_document(title, content,
                                        source=file.filename or "upload",
                                        allowed_roles=allowed_roles)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _doc_view(doc, job)


@app.put("/documents/{document_id}")
def update_document(document_id: str, payload: DocumentUpdate) -> dict:
    """Publish a new version; the old version is retired from the index."""
    try:
        doc, job = service.update_document(document_id, payload.content,
                                           payload.title, payload.allowed_roles)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _doc_view(doc, job)


@app.post("/documents/{document_id}/withdraw")
def withdraw_document(document_id: str) -> dict:
    try:
        doc, job = service.withdraw_document(document_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    return _doc_view(doc, job)


@app.get("/jobs")
def list_jobs() -> list[dict]:
    return [_job_view(j) for j in service.jobs]


@app.post("/ask")
def ask(payload: QuestionIn) -> dict:
    try:
        result = service.ask(payload.question, payload.top_k, payload.role)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return asdict(result)


@app.get("/query-logs")
def list_query_logs() -> list[dict]:
    """Part 5 log: question, role, sources used (with versions), answer."""
    return [asdict(entry) for entry in service.query_log]
