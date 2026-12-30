"""Search index shared by both flows (Flow 1 writes it, Flow 2 reads it).

Part 5: the index holds only the CURRENT version of each policy, with
its access rules. Updating replaces (retires) the old version's chunks;
search filters by role so restricted passages are never retrieved.
"""
from __future__ import annotations

import threading

from .embeddings import cosine, get_embedder
from .models import Chunk


class SearchIndex:
    def __init__(self, embedder=None) -> None:
        self.embedder = embedder or get_embedder()
        self._chunks: dict[str, Chunk] = {}                 # chunk_id -> chunk
        self._vectors: dict[str, dict[str, float]] = {}     # chunk_id -> vector
        self._by_document: dict[str, set[str]] = {}         # doc_id -> chunk_ids
        self._lock = threading.RLock()

    # ---- Flow 1 writes -------------------------------------------------
    def index_document(self, chunks: list[Chunk]) -> int:
        """Replace a document's chunks (used for both add and update)."""
        if not chunks:
            return 0
        with self._lock:
            self.remove_document(chunks[0].document_id)
            for chunk in chunks:
                self._chunks[chunk.id] = chunk
                self._by_document.setdefault(chunk.document_id, set()).add(chunk.id)
            self._refit()
            return len(chunks)

    def remove_document(self, document_id: str) -> int:
        """Withdrawn policy: its passages must never be cited again."""
        with self._lock:
            ids = self._by_document.pop(document_id, set())
            for cid in ids:
                self._chunks.pop(cid, None)
                self._vectors.pop(cid, None)
            if ids:
                self._refit()
            return len(ids)

    def _refit(self) -> None:
        # TF-IDF weights depend on the whole corpus, so refit + re-embed.
        # Corpus is HR policies (small); swap in a vector DB (pgvector /
        # Qdrant) behind this same interface when it grows.
        texts = [f"{c.document_title} {c.section} {c.text}" for c in self._chunks.values()]
        self.embedder.fit(texts)
        self._vectors = {
            cid: self.embedder.embed(f"{c.document_title} {c.section} {c.text}")
            for cid, c in self._chunks.items()
        }

    # ---- Flow 2 reads --------------------------------------------------
    def search(self, query: str, top_k: int = 4,
               role: str | None = None) -> list[tuple[Chunk, float]]:
        with self._lock:
            qvec = self.embedder.embed(query)
            scored = [
                (self._chunks[cid], cosine(qvec, vec))
                for cid, vec in self._vectors.items()
                # Access rules first: a contractor never retrieves the
                # bonus policy, so reranking/generation never see it.
                if role is None or role in self._chunks[cid].allowed_roles
            ]
        scored = [(c, s) for c, s in scored if s > 0]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def stats(self) -> dict:
        with self._lock:
            return {
                "documents_indexed": len(self._by_document),
                "chunks_indexed": len(self._chunks),
                "embedder": self.embedder.name,
            }
