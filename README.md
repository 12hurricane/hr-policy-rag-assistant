# HR Policy RAG Assistant

An HR policy assistant built with **Python + FastAPI** following the two-flow RAG design from the inaraX Masterclass: it answers employee questions using the company's **actual policies**, showing the source for every answer — and it refuses to guess when the policies don't cover a question.

**No API key required.** Retrieval uses a local TF-IDF embedding index, and answers are extractive (quoted from the policy with citations). OpenAI embeddings / LLM generation are optional, enabled only via environment variables.

## The two flows

```
FLOW 1 — Prepare the documents (when a policy is added, changed or withdrawn)

  HR uploads policy ──► reindex job ──► parser ──► chunker ──► embedding ──► search index
  (add / update /        (queued →      (.txt/.md/   (split by    (TF-IDF      (shared,
   withdraw)              running →      .pdf)       section,     vectors)     always
                          done/failed)               overlap)                  current)

FLOW 2 — Answer a question (each time an employee asks)

  Employee question ──► search index ──► relevant passages ──► cited answer
                                            (top-k, scored)     or honest
                                                                "not in the policies"
```

Key design points:

- **One shared search index.** Flow 1 keeps it current whenever a policy changes; Flow 2 only reads it.
- **Withdrawn policies are removed from the index**, so they can never be cited again.
- **Updated policies replace their old chunks** — employees never get last year's leave allowance.
- **Every answer cites its source** (document + section + excerpt + relevance score).
- **No hallucination path:** if retrieval scores are too weak, the assistant says it could not find the answer and directs the employee to HR.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs — 4 sample policies (leave, expenses, travel, workplace safety) are indexed automatically on startup.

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
| `POST /documents` | 1 | Add a policy (JSON: title, content) → reindex job |
| `POST /documents/upload` | 1 | Upload a `.txt` / `.md` / `.pdf` policy |
| `PUT /documents/{id}` | 1 | Update a policy → old chunks replaced |
| `POST /documents/{id}/withdraw` | 1 | Withdraw a policy → removed from index |
| `GET /documents` | — | List policies with status and version |
| `GET /jobs` | 1 | Reindex job history (queued/running/done/failed) |
| `POST /ask` | 2 | Ask a question → grounded answer + citations |
| `GET /health` | — | Index stats (documents, chunks, embedder) |

Example:

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How many days of annual leave do I get?"}'
```

```json
{
  "question": "How many days of annual leave do I get?",
  "answer": "Every full-time employee receives 20 days of paid annual leave per year... [1] (Leave Policy, section: Annual Leave)",
  "citations": [{"document_title": "Leave Policy", "section": "Annual Leave", "score": 0.42, "...": "..."}],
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

13 tests cover both flows: indexing, section-aware chunking, update replacing old text, withdrawn policies never being cited, grounded cited answers, and refusing to guess on unknown topics.

## Project structure

```
app/
  main.py        FastAPI endpoints (Flow 1 + Flow 2)
  service.py     RagService: reindex jobs + cited answering
  parser.py      .txt/.md/.pdf -> text
  chunker.py     section-aware chunking with overlap
  embeddings.py  TF-IDF (default) / hash / OpenAI (optional)
  index.py       shared search index
  models.py      Document, Chunk, ReindexJob, Answer, Citation
data/policies/   sample HR policies (leave, expenses, travel, safety)
tests/           flow + API tests
demo.py          CLI demo
Dockerfile
```

## Production next steps

- Move reindex jobs to a queue (Celery/RQ) so uploads return immediately.
- Swap the in-memory index for pgvector/Qdrant behind the same `SearchIndex` interface.
- Persist documents/jobs in PostgreSQL; add HR-only auth on Flow 1 endpoints.
- Add an evaluation set of employee questions to measure retrieval quality before enabling LLM generation.

Built by Tariq Jameel — BS Software Engineering, CECOS University Peshawar. Sample policies are fictional demo data.
