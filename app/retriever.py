"""Retrieval over the policy chunks.

Two interchangeable retrievers behind the same interface:
- BM25Retriever: keyword ranking, no model needed, deterministic (used in CI)
- EmbeddingRetriever: cosine similarity on Ollama embeddings (semantic match)
"""
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

STOPWORDS = set(
    "a an the and or of to in on for is are be by with if it its this that what how do does i my "
    "me can will at from as not no any per".split()
)


def stem(word: str) -> str:
    """Very light stemming: fold plurals so "pipe" matches "pipes" and
    "policies" matches "policy". Deliberately minimal to stay predictable."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


@dataclass
class Hit:
    chunk: dict
    score: float

    @property
    def citation(self) -> str:
        return f"{self.chunk['doc']} > {self.chunk['heading']}"


class Retriever(Protocol):
    def search(self, query: str, k: int = 3, product: str | None = None) -> list[Hit]: ...


def _filter(chunks: list[dict], product: str | None) -> list[dict]:
    if not product:
        return chunks
    return [c for c in chunks if c["product"] == product.upper()]


class BM25Retriever:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tf = {c["id"]: Counter(tokenize(c["text"])) for c in chunks}
        self.len = {cid: sum(tf.values()) for cid, tf in self.tf.items()}
        self.avg_len = sum(self.len.values()) / max(len(self.len), 1)
        df = Counter(term for tf in self.tf.values() for term in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def _score(self, cid: str, terms: list[str]) -> float:
        tf, length = self.tf[cid], self.len[cid]
        score = 0.0
        for t in terms:
            f = tf.get(t, 0)
            if f:
                score += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
        return score

    def search(self, query: str, k: int = 3, product: str | None = None) -> list[Hit]:
        terms = tokenize(query)
        hits = [Hit(c, self._score(c["id"], terms)) for c in _filter(self.chunks, product)]
        hits = [h for h in hits if h.score > 0]
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]


class EmbeddingRetriever:
    def __init__(self, chunks: list[dict], embed_query):
        missing = [c["id"] for c in chunks if c.get("embedding") is None]
        if missing:
            raise ValueError("Chunks have no embeddings. Run ingest with ICA_RETRIEVER=embeddings.")
        self.chunks = chunks
        self.embed_query = embed_query

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na and nb else 0.0

    def search(self, query: str, k: int = 3, product: str | None = None) -> list[Hit]:
        q = self.embed_query(query)
        hits = [Hit(c, self._cosine(q, c["embedding"])) for c in _filter(self.chunks, product)]
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]


def build_retriever(settings, chunks: list[dict]) -> Retriever:
    if settings.retriever == "embeddings":
        from langchain_ollama import OllamaEmbeddings

        emb = OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_base_url)
        return EmbeddingRetriever(chunks, emb.embed_query)
    return BM25Retriever(chunks)
