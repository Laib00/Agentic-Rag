"""LangGraph-based Agentic RAG.

The graph
---------
            +---------+
   START -> | rewrite |
            +----+----+
                 |
                 v
          +------+------+        bad
          |  retrieve   +-------+
          +------+------+       |
                 |              |
                 v              |
          +------+------+ no    v
          |    grade    +--> +--+--+
          +------+------+    | web |
                 |  yes      +--+--+
                 v              |
          +------+------+       |
          |  generate   |<------+
          +------+------+
                 |
                 v
          +------+------+ no
          |  verify     +--> rewrite (loop, max N times)
          +------+------+
                 | yes
                 v
                END

Why this is "agentic" and not a chain
-------------------------------------
- The graph contains *decision points* (grade, verify) where the LLM's output
  changes routing, not just content.
- It can *self-correct*: if grading says "no", we rewrite the query and try
  again, or fall back to web search.
- It can *use tools* (vector DB + web search) and pick which one based on
  evidence quality, not a fixed pipeline.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Literal, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from .config import settings
from .llm import get_llm
from .prompts import (
    GENERATE_PROMPT,
    GRADE_PROMPT,
    HALLUCINATION_PROMPT,
    REWRITE_PROMPT,
)
from .retriever import HybridRetriever
from .web_search import web_search

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared state passed between nodes
# ---------------------------------------------------------------------------

class AgentState(TypedDict, total=False):
    question: str               # original user question
    rewritten: str              # query rewriter output
    documents: list[Document]   # current candidate context
    answer: str
    grounded: bool
    rewrites: int               # number of rewrite attempts so far
    used_web: bool
    trace: list[dict[str, Any]] # human-readable steps for the UI panel


def _trace(state: AgentState, step: str, **fields: Any) -> None:
    state.setdefault("trace", []).append({"step": step, **fields})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_context(docs: list[Document]) -> str:
    """Number context blocks so the LLM can produce inline [1] [2] citations."""
    lines = []
    for i, d in enumerate(docs, start=1):
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "")
        loc = f" p.{page}" if page else ""
        lines.append(f"[{i}] ({src}{loc}) {d.page_content.strip()}")
    return "\n\n".join(lines)


def _safe_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from the LLM, tolerating prose or fenced code."""
    text = text.strip()
    if "```" in text:
        # Strip markdown fences if the model adds them.
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Last-resort: find the first {...} block.
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
    return {}


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def rewrite_node(state: AgentState, retriever: HybridRetriever) -> AgentState:
    chain = REWRITE_PROMPT | get_llm()
    out = chain.invoke({"question": state["question"]})
    rewritten = out.content.strip()
    _trace(state, "rewrite", from_=state["question"], to=rewritten)
    return {**state, "rewritten": rewritten}


def retrieve_node(state: AgentState, retriever: HybridRetriever) -> AgentState:
    query = state.get("rewritten") or state["question"]
    docs = retriever.retrieve(query)
    _trace(
        state,
        "retrieve",
        query=query,
        n=len(docs),
        sources=[d.metadata.get("source") for d in docs],
    )
    return {**state, "documents": docs}


def grade_node(state: AgentState, retriever: HybridRetriever) -> AgentState:
    docs = state.get("documents", [])
    if not docs:
        _trace(state, "grade", relevant=False, reason="no documents retrieved")
        return {**state, "grounded": False}
    chain = GRADE_PROMPT | get_llm()
    out = chain.invoke(
        {"question": state["question"], "context": _format_context(docs)}
    )
    parsed = _safe_json(out.content)
    relevant = parsed.get("relevant", "no").lower() == "yes"
    _trace(state, "grade", relevant=relevant, reason=parsed.get("reason", ""))
    return {**state, "grounded": relevant}


def web_search_node(state: AgentState, retriever: HybridRetriever) -> AgentState:
    query = state.get("rewritten") or state["question"]
    docs = web_search(query)
    _trace(state, "web_search", query=query, n=len(docs))
    # Combine with whatever local docs we had so the LLM gets the best of both.
    combined = (state.get("documents") or []) + docs
    return {**state, "documents": combined, "used_web": True}


def generate_node(state: AgentState, retriever: HybridRetriever) -> AgentState:
    docs = state.get("documents", [])
    if not docs:
        return {
            **state,
            "answer": "I couldn't find any relevant information in the loaded documents to answer that.",
        }
    chain = GENERATE_PROMPT | get_llm()
    out = chain.invoke(
        {"question": state["question"], "context": _format_context(docs)}
    )
    _trace(state, "generate", chars=len(out.content))
    return {**state, "answer": out.content.strip()}


def verify_node(state: AgentState, retriever: HybridRetriever) -> AgentState:
    docs = state.get("documents", [])
    if not docs or not state.get("answer"):
        return {**state, "grounded": False}
    chain = HALLUCINATION_PROMPT | get_llm()
    out = chain.invoke(
        {"context": _format_context(docs), "answer": state["answer"]}
    )
    parsed = _safe_json(out.content)
    grounded = parsed.get("grounded", "no").lower() == "yes"
    _trace(state, "verify", grounded=grounded, reason=parsed.get("reason", ""))
    return {**state, "grounded": grounded}


# ---------------------------------------------------------------------------
# Edge conditions
# ---------------------------------------------------------------------------

def grade_router(state: AgentState) -> Literal["generate", "web_search"]:
    return "generate" if state.get("grounded") else "web_search"


def verify_router(state: AgentState) -> Literal["END", "rewrite"]:
    if state.get("grounded"):
        return "END"
    if state.get("rewrites", 0) >= settings.max_rewrites:
        # Out of attempts — accept the (possibly weak) answer rather than loop forever.
        return "END"
    return "rewrite"


def rewrite_with_counter(state: AgentState, retriever: HybridRetriever) -> AgentState:
    state = rewrite_node(state, retriever)
    state["rewrites"] = state.get("rewrites", 0) + 1
    return state


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph(retriever: HybridRetriever):
    """Compile the LangGraph state machine."""
    g = StateGraph(AgentState)

    # Bind retriever into nodes via closure
    g.add_node("rewrite", lambda s: rewrite_with_counter(s, retriever))
    g.add_node("retrieve", lambda s: retrieve_node(s, retriever))
    g.add_node("grade", lambda s: grade_node(s, retriever))
    g.add_node("web_search", lambda s: web_search_node(s, retriever))
    g.add_node("generate", lambda s: generate_node(s, retriever))
    g.add_node("verify", lambda s: verify_node(s, retriever))

    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges(
        "grade",
        grade_router,
        {"generate": "generate", "web_search": "web_search"},
    )
    g.add_edge("web_search", "generate")
    g.add_edge("generate", "verify")
    g.add_conditional_edges(
        "verify",
        verify_router,
        {"END": END, "rewrite": "rewrite"},
    )
    return g.compile()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class AgenticRAG:
    """Convenience wrapper used by the Streamlit app and tests."""

    def __init__(self, use_reranker: bool = True) -> None:
        self.retriever = HybridRetriever(use_reranker=use_reranker)
        self.graph = build_graph(self.retriever)

    def ask(self, question: str) -> AgentState:
        initial: AgentState = {"question": question, "rewrites": 0, "trace": []}
        final: AgentState = self.graph.invoke(initial)
        return final

    def refresh_after_ingest(self) -> None:
        self.retriever.refresh()
