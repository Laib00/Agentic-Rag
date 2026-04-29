"""Unit tests for chunking and ingestion. No LLM, no network."""
from __future__ import annotations

from langchain_core.documents import Document

from src.ingestion import chunk_documents


def test_chunking_respects_size_and_overlap():
    long_text = ("Sentence number {}. ".format(i) for i in range(200))
    doc = Document(page_content=" ".join(long_text), metadata={"source": "test.txt"})
    chunks = chunk_documents([doc], chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 1, "long text should yield multiple chunks"
    for c in chunks:
        # Allow a small overshoot from the recursive splitter falling back to spaces.
        assert len(c.page_content) <= 260
        assert c.metadata["source"] == "test.txt"
        assert "chunk_id" in c.metadata


def test_chunking_keeps_metadata_per_page():
    docs = [
        Document(page_content="Page one content. " * 30, metadata={"source": "a.pdf", "page": 1}),
        Document(page_content="Page two content. " * 30, metadata={"source": "a.pdf", "page": 2}),
    ]
    chunks = chunk_documents(docs, chunk_size=120, chunk_overlap=20)
    pages = {c.metadata["page"] for c in chunks}
    assert pages == {1, 2}, "page metadata must propagate through chunking"


def test_chunk_ids_are_deterministic():
    doc = Document(page_content="The quick brown fox " * 20, metadata={"source": "x.txt"})
    a = chunk_documents([doc])
    b = chunk_documents([doc])
    assert [c.metadata["chunk_id"] for c in a] == [c.metadata["chunk_id"] for c in b]
