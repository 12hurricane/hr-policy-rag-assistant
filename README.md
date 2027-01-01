# HR Policy RAG Assistant

An HR policy assistant built with **Python + FastAPI** following the two-flow RAG design from the inaraX Masterclass (Parts 2 + 5): it answers employee questions using the company's **actual policies**, showing the source for every answer — and it refuses to guess when the policies don't cover a question.

**No API key required.** Retrieval uses a local TF-IDF embedding index, and answers are extractive (quoted from the policy with citations). OpenAI embeddings / LLM generation are optional, enabled only via environment variables.

## The two flows

```
FLOW 1 — Prepare the documents (when a policy is added, changed or withdrawn)

  HR uploads policy ──► reindex job ──► parser ──► chunker ──► embedding ──► search index
  (add / update /        (queued →      (.txt/.md/   (split by    (TF-IDF      (shared,
   withdraw)              running →      .pdf)       section,     vectors)     always
                          done/failed)               overlap)                  current)

FLOW 2 — Answer a question (each time an employee asks)

  Question + role ──► access-filtered ──► reranking ──► prompt ──► generation
                      search (current      (best section   builder    (extractive /
                      versions only)       first)                     optional LLM)
                                                                        │
                      query log ◄── cited answer (document, section, version)
                      (sources +    or honest "not in the policies"
                       versions)
```

Key design points:

- **One shared search index.** Flow 1 keeps it current whenever a policy changes; Flow 2 only reads it.
- **Withdrawn policies are removed from the index**, so they can never be cited again.
- **Versioning:** updating a policy publishes version N+1 and retires version N; the index holds only the current version, so a question asked right after an update gets the new rule, cited as e.g. "Leave Policy v2".
- **Access rules:** each policy declares `allowed_roles` (employee / contractor / manager / hr). Search filters by role *before* reranking and generation, so a contractor asking about the restricted Bonus Policy never retrieves it and gets an honest "could not find this" instead of a guess.
- **Reranking** re-orders the permitted passages so the section that answers the question (e.g. Leave Carryover) ranks above loosely related ones (e.g. Sick Leave).
- **Prompt builder + generation:** system instructions + question + top passages (labelled with document/section/version) feed extractive generation by default, or an optional LLM.
- **Query log:** every question is logged with role, sources used (with versions) and answer — including "no permitted source" gaps for HR to spot.
- **Every answer cites its source** (document + version + section + excerpt + scores).
- **No hallucination path:** if retrieval scores are too weak, the assistant says it could not find the answer and directs the employee to HR.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs — 5 sample policies (leave with carryover, expenses, travel, workplace safety, and a restricted bonus policy) are indexed automatically on startup.

No server needed for a quick look:

```bash
python demo.py
```

Docker:

```bash
docker build -t hr-policy-rag . && docker run -p 8000:8000 hr-policy-rag
```

## API

| Endpoint | Flow | Purpose |
|---|---|---|
| `POST /documents` | 1 | Add a policy (title, content, allowed_roles) → reindex job |
| `POST /documents/upload` | 1 | Upload a `.txt` / `.md` / `.pdf` policy |
| `PUT /documents/{id}` | 1 | Update a policy → new version, old version retired |
| `POST /documents/{id}/withdraw` | 1 | Withdraw a policy → removed from index |
| `GET /documents` | — | List policies with status, version, retired versions, allowed_roles |
| `GET /jobs` | 1 | Reindex job history (queued/running/done/failed) |
| `POST /ask` | 2 | Ask a question as a role → grounded answer + versioned citations |
| `GET /query-logs` | 2 | Query log: question, role, sources + versions, answer |
| `GET /health` | — | Index stats (documents, chunks, embedder) |

Example:

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How many days of annual leave do I get?"}'
```

```json
{
  "question": "How many leave days can I carry into next year?",
  "answer": "Employees may carry over up to 5 unused annual leave days... [1] (Leave Policy v1, section: Leave Carryover)",
  "citations": [{"document_title": "Leave Policy", "section": "Leave Carryover", "version": 1, "score": 0.42, "rerank_score": 0.9, "...": "..."}],
  "grounded": true
}
```

## Optional: OpenAI embeddings + LLM answers

```bash
export OPENAI_API_KEY=...          # never commit this
export EMBEDDING_PROVIDER=openai   # dense embeddings instead of TF-IDF
export USE_LLM=1                   # generate answers from retrieved passages only
```

The LLM is instructed to answer **only** from the retrieved passages and cite them; on any API failure the system falls back to the extractive cited answer.

## Tests

```bash
python -m pytest -q
```

34 tests cover both flows, the Part 5 scenarios, and Module 11 failures/testing (`tests/test_failures.py` + `app/evaluation.py`): one test per failure card — outdated version never cited, right document/section retrieved first, generation faithfulness (no invented numbers), garbled parser output detected, above-clearance content never reaching a contractor, and refusing to invent when nothing is found — plus a fixed eval set measuring **search quality separately from faithfulness**, which flags regressions after a policy change. Known gap the eval exposed: TF-IDF has no stemming, so 'expense' does not match 'expenses'; hybrid/keyword search is the fix. The original scenarios: indexing, section-aware chunking, version increment + retired versions, a question right after an update using only the new version, contractor excluded from the restricted bonus policy while employee/manager/hr are allowed, carryover reranked first, prompt building, query logging (including no-permitted-source), withdrawn policies never being cited, and refusing to guess.

## Project structure

```
app/
  main.py        FastAPI endpoints (Flow 1 + Flow 2)
  service.py     RagService: reindex jobs + search/rerank/prompt/generate/log
  reranker.py    lexical reranking of permitted passages
  prompt.py      prompt builder (instructions + question + passages)
  generation.py  extractive answers / optional LLM generation
  parser.py      .txt/.md/.pdf -> text
  chunker.py     section-aware chunking with overlap
  embeddings.py  TF-IDF (default) / hash / OpenAI (optional)
  index.py       shared search index
  models.py      Document (version, retired, allowed_roles), Chunk, Citation, QueryLog
  evaluation.py  failure diagnosis (symptom -> part -> fix) + eval test set
data/policies/   sample policies (leave+carryover, expenses, travel, safety, restricted bonus)
tests/           flow + API tests
demo.py          CLI demo
Dockerfile
```

## Production next steps

- Move reindex jobs to a queue (Celery/RQ) so uploads return immediately.
- Swap the in-memory index for pgvector/Qdrant behind the same `SearchIndex` interface.
- Persist documents/jobs/query log in PostgreSQL; replace the demo `role` field with real auth (SSO) and HR-only Flow 1 endpoints; swap lexical reranking for a cross-encoder.
- Grow the eval set with real employee questions before enabling LLM generation; add stemming/hybrid search (see Tests).

Built by Tariq Jameel — BS Software Engineering, CECOS University Peshawar. Sample policies are fictional demo data.


## Groq LLM (optional)
Set `USE_LLM=1`, `GROQ_API_KEY=<your key>` and optionally `GROQ_MODEL=llama-3.3-70b-versatile` in your environment (never commit the key). Without it, extractive cited answers are used.

## Used by the invoice agent (`check_policy`)

The [invoice-agent](https://github.com/12hurricane/invoice-agent) calls
`POST /ask` as role `manager` with an approval-limits/receipt question
before drafting an invoice approval. It only drafts when this service
returns `grounded: true` with citations; an ungrounded answer or an
unreachable RAG sends the invoice to a human clerk. The contract is
pinned by `tests/test_invoice_agent_integration.py` (sample Expenses
Policy, "Approval Limits" section).
