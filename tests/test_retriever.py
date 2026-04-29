"""Tests for the hybrid retrieval fusion logic.

We test the pure RRF function directly so we don't need a live vector store
or a downloaded embedding model in CI.
"""
from __future__ import annotations

from langchain_core.documents import Document

from src.retriever import _rrf_fuse


def _doc(text: str, idx: int) -> Document:
    return Document(page_content=text, metadata={"chunk_id": str(idx)})


def test_rrf_prefers_documents_appearing_in_both_lists():
    a = _doc("alpha", 1)
    b = _doc("beta", 2)
    c = _doc("gamma", 3)
    # `a` ranks first in both retrievers, so it must come out on top.
    fused = _rrf_fuse(dense=[a, b, c], sparse=[a, c, b])
    assert fused[0].metadata["chunk_id"] == "1"


def test_rrf_handles_disjoint_lists():
    a = _doc("alpha", 1)
    b = _doc("beta", 2)
    c = _doc("gamma", 3)
    fused = _rrf_fuse(dense=[a], sparse=[b, c])
    ids = [d.metadata["chunk_id"] for d in fused]
    assert set(ids) == {"1", "2", "3"}


def test_rrf_empty_inputs():
    assert _rrf_fuse([], []) == []
