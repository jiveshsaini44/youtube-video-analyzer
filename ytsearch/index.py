"""Retrieval: semantic (embeddings + FAISS) + keyword (BM25), fused with RRF, optional reranking.

Models run locally through fastembed (ONNX, no PyTorch), so they are free, small and light enough
for free hosting tiers. They are downloaded once and cached in ./models.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"                                  # ~130 MB, English
MULTILINGUAL_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # Hindi etc.
DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

MODES = ("hybrid", "vector", "bm25")

_TOKEN_RE = re.compile(r"[a-z0-9\u0900-\u097f]+")  # latin + digits + Devanagari (Hindi)
_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with", "is", "are",
    "was", "were", "be", "been", "it", "this", "that", "these", "those", "as", "by", "from", "so",
    "what", "which", "who", "how", "why", "when", "where", "do", "does", "did", "he", "she", "they",
    "we", "you", "i", "about", "his", "her", "their", "our", "your",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def default_cache_dir() -> str:
    return os.environ.get("MODEL_CACHE_DIR") or str(Path(__file__).resolve().parent.parent / "models")


# ----------------------------- models (lazy, cached) -----------------------------

def _l2(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


class FastEmbedder:
    """`.encode(docs)` for passages, `.encode_queries(queries)` for questions (unit-length vectors)."""

    def __init__(self, model_name: str, cache_dir: str | None = None):
        from fastembed import TextEmbedding  # lazy: keeps imports (and tests) fast

        self.model = TextEmbedding(model_name=model_name, cache_dir=cache_dir or default_cache_dir())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return _l2(np.vstack(list(self.model.passage_embed(list(texts)))))

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return _l2(np.vstack(list(self.model.query_embed(list(texts)))))


class FastReranker:
    """Cross-encoder reranker with a `.predict([(query, passage), ...]) -> scores` interface."""

    def __init__(self, model_name: str, cache_dir: str | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir or default_cache_dir())

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        query = pairs[0][0]
        return [float(s) for s in self.model.rerank(query, [p for _, p in pairs])]


@lru_cache(maxsize=4)
def get_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> FastEmbedder:
    return FastEmbedder(model_name)


@lru_cache(maxsize=2)
def get_reranker(model_name: str = DEFAULT_RERANK_MODEL) -> FastReranker:
    return FastReranker(model_name)


# ----------------------------- fusion -----------------------------

def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Merge several ranked lists of doc ids. Docs ranked high in any list float to the top."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: -kv[1])


@dataclass
class Hit:
    chunk: Chunk
    score: float
    vector_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    rerank_score: Optional[float] = None


# ----------------------------- index -----------------------------

class VideoIndex:
    """Searchable index over chunks from one or many videos."""

    def __init__(self, chunks: list[Chunk], embedder, reranker=None):
        if not chunks:
            raise ValueError("Cannot build an index with no chunks.")
        self.chunks = chunks
        self.embedder = embedder
        self.reranker = reranker

        self.embeddings = np.asarray(embedder.encode([c.text for c in chunks]), dtype="float32")
        self._faiss = None
        try:  # FAISS is optional at runtime: we fall back to plain numpy if it's missing
            import faiss

            self._faiss = faiss.IndexFlatIP(self.embeddings.shape[1])  # cosine (vectors are normalized)
            self._faiss.add(self.embeddings)
        except Exception:
            self._faiss = None

        self._bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks])

    # ---- individual retrievers ----
    def _vector_rank(self, query: str, n: int) -> list[tuple[int, float]]:
        encode_query = getattr(self.embedder, "encode_queries", self.embedder.encode)
        q = np.asarray(encode_query([query]), dtype="float32")
        n = min(n, len(self.chunks))
        if self._faiss is not None:
            scores, ids = self._faiss.search(q, n)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        sims = self.embeddings @ q[0]
        order = np.argsort(-sims)[:n]
        return [(int(i), float(sims[i])) for i in order]

    def _bm25_rank(self, query: str, n: int) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    # ---- public search ----
    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        rerank: bool = False,
        candidates: int = 20,
        dedupe_gap: float = 30.0,
    ) -> list[Hit]:
        """mode: 'vector' (meaning), 'bm25' (keywords) or 'hybrid' (both, fused with RRF).

        rerank: re-score the top candidates with a cross-encoder (slower, more accurate).
        dedupe_gap: drop results from the same video that start within this many seconds
                    of a better result (overlapping chunks are often the same moment).
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        query = query.strip()
        if not query:
            return []

        vec = self._vector_rank(query, candidates) if mode in ("vector", "hybrid") else []
        bm = self._bm25_rank(query, candidates) if mode in ("bm25", "hybrid") else []
        vec_rank = {i: r for r, (i, _) in enumerate(vec, start=1)}
        bm_rank = {i: r for r, (i, _) in enumerate(bm, start=1)}

        if mode == "vector":
            ordered = vec
        elif mode == "bm25":
            ordered = bm
        else:
            ordered = reciprocal_rank_fusion([[i for i, _ in vec], [i for i, _ in bm]])

        hits = [
            Hit(self.chunks[i], score, vec_rank.get(i), bm_rank.get(i))
            for i, score in ordered[:candidates]
        ]

        if rerank and self.reranker is not None and hits:
            scores = self.reranker.predict([(query, h.chunk.text) for h in hits])
            for h, s in zip(hits, scores):
                h.rerank_score = float(s)
            hits.sort(key=lambda h: -h.rerank_score)

        return _dedupe(hits, dedupe_gap)[:top_k]


def _dedupe(hits: list[Hit], gap: float) -> list[Hit]:
    if gap <= 0:
        return hits
    kept: list[Hit] = []
    for h in hits:
        near = any(
            k.chunk.video_id == h.chunk.video_id and abs(k.chunk.start - h.chunk.start) < gap
            for k in kept
        )
        if not near:
            kept.append(h)
    return kept
