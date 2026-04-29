"""DuckDuckGo web-search fallback. Free, no API key, used when local docs are insufficient."""
from __future__ import annotations

import logging
from typing import Any

from duckduckgo_search import DDGS
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def web_search(query: str, max_results: int = 4) -> list[Document]:
    """Return search results as Documents so they slot into the same pipeline."""
    docs: list[Document] = []
    try:
        with DDGS() as ddgs:
            results: list[dict[str, Any]] = list(ddgs.text(query, max_results=max_results))
    except Exception as exc:  # noqa: BLE001 - the network call is best-effort
        logger.warning("DuckDuckGo search failed: %s", exc)
        return docs

    for r in results:
        body = r.get("body") or r.get("snippet") or ""
        title = r.get("title", "")
        url = r.get("href") or r.get("url") or ""
        if not body:
            continue
        docs.append(
            Document(
                page_content=f"{title}\n{body}",
                metadata={"source": url or title, "page": "web", "chunk_id": f"web::{url}"},
            )
        )
    return docs
