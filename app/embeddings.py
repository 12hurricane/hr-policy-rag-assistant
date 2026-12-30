"""Embeddings (Flow 1, step 3).

Default: local TF-IDF vectors - no API key, no network, runs anywhere.
Optional: OpenAI embeddings when OPENAI_API_KEY is set (EMBEDDING_PROVIDER=openai).
Both expose the same interface: fit(texts) / embed(text) -> sparse vector.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "for",
    "on", "with", "how", "what", "when", "can", "i", "do", "does", "my",
    "me", "if", "it", "this", "that", "be", "will", "should", "am",
}


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in TOKEN_RE.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        # light stemming so "expenses" matches "expense", "days" matches "day"
        if len(tok) > 3 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 3 and tok.endswith("es"):
            tok = tok[:-2]
        elif len(tok) > 3 and tok.endswith("s"):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


class TfidfEmbedder:
    """Classic TF-IDF: rare, specific words (e.g. 'maternity') weigh more
    than common words (e.g. 'employee'). Deterministic and testable."""

    name = "tfidf-local"

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}

    def fit(self, texts: list[str]) -> None:
        doc_freq: Counter[str] = Counter()
        for text in texts:
            doc_freq.update(set(tokenize(text)))
        n = max(len(texts), 1)
        self.idf = {t: math.log((1 + n) / (1 + df)) + 1.0 for t, df in doc_freq.items()}

    def embed(self, text: str) -> dict[str, float]:
        counts = Counter(tokenize(text))
        if not counts:
            return {}
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}


class HashEmbedder:
    """Fixed-size hashing vectors; useful fallback when corpus is tiny."""

    name = "hash-local"
    DIM = 512

    def fit(self, texts: list[str]) -> None:  # noqa: ARG002 - same interface
        pass

    def embed(self, text: str) -> dict[str, float]:
        vec: dict[str, float] = {}
        for tok in tokenize(text):
            idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.DIM
            vec[str(idx)] = vec.get(str(idx), 0.0) + 1.0
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}


class OpenAIEmbedder:  # pragma: no cover - needs a real API key
    """Optional dense embeddings. Only used if explicitly configured."""

    name = "openai"

    def __init__(self, model: str = "text-embedding-3-small") -> None:
        self.model = model
        self.api_key = os.environ["OPENAI_API_KEY"]

    def fit(self, texts: list[str]) -> None:
        pass

    def embed(self, text: str) -> dict[str, float]:
        req = urllib.request.Request(
            "https://api.openai.com/v1/embeddings",
            data=json.dumps({"model": self.model, "input": text}).encode(),
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            vec = json.load(resp)["data"][0]["embedding"]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return {str(i): v / norm for i, v in enumerate(vec)}


def get_embedder():
    provider = os.getenv("EMBEDDING_PROVIDER", "tfidf").lower()
    if provider == "openai" and os.getenv("OPENAI_API_KEY"):
        return OpenAIEmbedder()
    if provider == "hash":
        return HashEmbedder()
    return TfidfEmbedder()


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())  # vectors are L2-normalised
