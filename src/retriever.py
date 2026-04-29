"""Hybrid retrieval (dense + sparse) followed by cross-encoder reranking.

Why hybrid?
-----------
Dense (vector) retrieval is great for semantic similarity ("car" ~ "vehicle")
but bad at exact-token matches (model numbers, IDs, rare names). BM25 is the
opposite. Combining the two consistently outperforms either alone on real
document corpora.

Why rerank?
-----------
A bi-encoder embedding is fast but it scores query and doc *independently*.
A cross-encoder reads both together and is far more accurate at ranking,
just too slow to run on the whole corpus. The standard recipe is:
    cheap retriever -> shortlist of K -> expensive reranker -> top N.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from .config import settings
from .ingestion import get_vectorstore


# ---------------------------------------------------------------------------
# Reranker singleton
# ---------------------------------------------------------------------------

_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(settings.reranker_model, device="cpu")
    return _reranker


# ---------------------------------------------------------------------------
# Hybrid retrieval with Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

@dataclass
class RetrievalResult:
    document: Document
    score: float
    source: str  # "dense" | "sparse" | "fused" | "reranked"


def _rrf_fuse(
    dense: Sequence[Document],
    sparse: Sequence[Document],
    k: int = 60,
) -> list[Document]:
    """Reciprocal Rank Fusion. Stable, hyperparameter-light, well-studied."""
    scores: dict[str, float] = {}
    seen: dict[str, Document] = {}

    def _key(d: Document) -> str:
        # chunk_id was assigned at ingestion; fall back to content hash if missing
        return d.metadata.get("chunk_id") or str(hash(d.page_content))

    for rank, d in enumerate(dense):
        key = _key(d)
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
        seen.setdefault(key, d)
    for rank, d in enumerate(sparse):
        key = _key(d)
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
        seen.setdefault(key, d)

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [seen[k] for k, _ in ordered]


class HybridRetriever:
    """Hybrid (vector + BM25) retriever with optional cross-encoder reranking."""

    def __init__(self, use_reranker: bool = True) -> None:
        self.use_reranker = use_reranker
        self.vs = get_vectorstore()
        # BM25 is built lazily because it needs *all* docs in memory.
        self._bm25: BM25Retriever | None = None

    # --- BM25 -------------------------------------------------------------
    def _all_chunks(self) -> list[Document]:
        # Chroma exposes the raw collection; we pull every doc to seed BM25.
        raw = self.vs.get()
        docs: list[Document] = []
        for content, meta in zip(raw["documents"], raw["metadatas"]):
            docs.append(Document(page_content=content, metadata=meta or {}))
        return docs

    def _build_bm25(self) -> BM25Retriever | None:
        chunks = self._all_chunks()
        if not chunks:
            return None
        bm25 = BM25Retriever.from_documents(chunks)
        bm25.k = settings.top_k_sparse
        return bm25

    @property
    def bm25(self) -> BM25Retriever | None:
        if self._bm25 is None:
            self._bm25 = self._build_bm25()
        return self._bm25

    def refresh(self) -> None:
        """Call this after new docs are ingested so BM25 reflects them."""
        self._bm25 = None

    # --- Retrieval --------------------------------------------------------
    def retrieve(self, query: str, k: int | None = None) -> list[Document]:
        k = k or settings.top_k_final

        dense = self.vs.similarity_search(query, k=settings.top_k_dense)
        sparse = self.bm25.invoke(query) if self.bm25 else []

        fused = _rrf_fuse(dense, sparse)
        if not fused:
            return []

        if not self.use_reranker:
            return fused[:k]

        return self.rerank(query, fused, top_n=k)

    # --- Reranking --------------------------------------------------------
    def rerank(
        self,
        query: str,
        docs: list[Document],
        top_n: int | None = None,
    ) -> list[Document]:
        """Cross-encoder rerank. Cheap because the candidate set is small."""
        if not docs:
            return []
        top_n = top_n or settings.top_k_final
        pairs = [(query, d.page_content) for d in docs]
        scores = get_reranker().predict(pairs)
        scored = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        return [d for _, d in scored[:top_n]]
