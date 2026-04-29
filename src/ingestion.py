"""Document loading, chunking, and indexing into ChromaDB.

Design notes
------------
- We use RecursiveCharacterTextSplitter with paragraph-aware separators.
  Pure character splitting cuts mid-sentence; recursive splitting respects
  paragraph and sentence boundaries which materially improves retrieval recall.
- Each chunk carries `source`, `page`, and `chunk_id` metadata so we can
  produce inline citations like [doc.pdf, p. 4] in the final answer.
- We persist to disk so that re-running the app does not re-embed the corpus.
"""
from __future__ import annotations

import hashlib
import logging
import shutil
from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from .config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


def _load_single(path: Path) -> list[Document]:
    """Load one file into LangChain Documents based on extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix in {".txt", ".md"}:
        loader = TextLoader(str(path), encoding="utf-8")
    elif suffix == ".docx":
        loader = Docx2txtLoader(str(path))
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    docs = loader.load()
    # Normalize source metadata so citations look clean
    for d in docs:
        d.metadata["source"] = path.name
        # PyPDFLoader uses 'page' (0-indexed). Make it 1-indexed for humans.
        if "page" in d.metadata and isinstance(d.metadata["page"], int):
            d.metadata["page"] = d.metadata["page"] + 1
    return docs


def load_documents(paths: Iterable[Path]) -> tuple[list[Document], list[str]]:
    """Load a collection of files.

    Returns a tuple of (documents, errors). ``errors`` is a list of
    human-readable strings, one per file that failed or was skipped, so the
    UI can surface them instead of failing silently.
    """
    out: list[Document] = []
    errors: list[str] = []
    for p in paths:
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            msg = f"{p.name}: unsupported file type ({p.suffix})"
            logger.warning(msg)
            errors.append(msg)
            continue
        try:
            loaded = _load_single(p)
            if not loaded:
                msg = (
                    f"{p.name}: loader returned 0 pages — most likely a scanned "
                    "or image-only PDF. PyPDF reads embedded text, not images. "
                    "Try a text-based PDF, or run OCR (e.g. with `ocrmypdf`) first."
                )
                logger.warning(msg)
                errors.append(msg)
                continue
            # Drop pages whose text extraction yielded nothing.
            non_empty = [d for d in loaded if d.page_content and d.page_content.strip()]
            if not non_empty:
                msg = (
                    f"{p.name}: pages loaded but no extractable text found — "
                    "likely an image-only / scanned PDF. Run OCR first."
                )
                logger.warning(msg)
                errors.append(msg)
                continue
            out.extend(non_empty)
        except Exception as exc:  # noqa: BLE001
            msg = f"{p.name}: failed to load ({type(exc).__name__}: {exc})"
            logger.error(msg)
            errors.append(msg)
    return out, errors


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_documents(
    docs: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split docs into overlapping chunks with stable IDs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    # Deterministic chunk IDs help with deduping and debugging.
    for i, c in enumerate(chunks):
        sig = f"{c.metadata.get('source','')}|{c.metadata.get('page','')}|{i}|{c.page_content[:64]}"
        c.metadata["chunk_id"] = hashlib.md5(sig.encode()).hexdigest()[:16]
    return chunks


# ---------------------------------------------------------------------------
# Embedding model (singleton)
# ---------------------------------------------------------------------------

_embedder: HuggingFaceEmbeddings | None = None


def get_embedder() -> HuggingFaceEmbeddings:
    """Return a singleton embedder. Loaded lazily because the model file is ~90MB."""
    global _embedder
    if _embedder is None:
        _embedder = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embedder


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

def get_vectorstore() -> Chroma:
    """Open (or create) the persistent Chroma collection."""
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=get_embedder(),
        persist_directory=settings.chroma_persist_dir,
    )


def index_chunks(chunks: list[Document]) -> Chroma:
    """Add chunks to the vector store. Returns the store handle."""
    if not chunks:
        return get_vectorstore()
    vs = get_vectorstore()
    ids = [c.metadata["chunk_id"] for c in chunks]
    vs.add_documents(chunks, ids=ids)
    return vs


def reset_index() -> None:
    """Wipe the persisted Chroma directory (used by the 'Clear' UI button)."""
    p = Path(settings.chroma_persist_dir)
    if p.exists():
        shutil.rmtree(p)


def ingest_files(paths: Iterable[Path]) -> dict:
    """End-to-end: load -> chunk -> embed -> persist. Returns stats and errors."""
    docs, errors = load_documents(paths)
    chunks = chunk_documents(docs)
    index_chunks(chunks)
    return {
        "files": len({d.metadata.get("source") for d in docs}),
        "pages_or_blocks": len(docs),
        "chunks": len(chunks),
        "errors": errors,
    }
