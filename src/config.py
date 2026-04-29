"""Centralized configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # LLM
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    llm_temperature: float = 0.0

    # Embeddings & reranker (HuggingFace, run locally for $0 cost)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Retrieval
    top_k_dense: int = 8        # vector search candidates
    top_k_sparse: int = 8       # BM25 candidates
    top_k_final: int = 4        # after reranking

    # Agent
    max_rewrites: int = 2       # max query-rewrite attempts before fallback
    grade_threshold: float = 0.5

    # Storage
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", str(ROOT_DIR / ".chroma_db"))
    chroma_collection: str = "agentic_rag"


settings = Settings()


def require_api_key() -> None:
    """Raise a friendly error if Groq is not configured."""
    if not settings.groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Get a free key at https://console.groq.com/keys "
            "and add it to your .env file."
        )
