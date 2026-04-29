"""LLM client. Single source of truth for which model + temperature we use."""
from __future__ import annotations

from functools import lru_cache

from langchain_groq import ChatGroq

from .config import settings, require_api_key


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    require_api_key()
    return ChatGroq(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        api_key=settings.groq_api_key,
    )
