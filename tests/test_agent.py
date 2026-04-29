"""Integration tests for the agentic loop using a fake LLM and a fake retriever.

We deliberately stub out the network so these tests run offline in <1s and
deterministically exercise every branch of the graph: happy path, web fallback,
and the rewrite-on-bad-grounding loop.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable

from src import agent as agent_module
from src.agent import AgenticRAG, build_graph


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeLLM(Runnable):
    """A LangChain-compatible Runnable that returns a scripted sequence.

    Inheriting from Runnable means `prompt | fake_llm` produces a real
    RunnableSequence, exactly like `prompt | ChatGroq(...)` does.
    """

    def __init__(self, scripted: list[str]) -> None:
        self.scripted = list(scripted)
        self.calls: list[Any] = []

    def invoke(self, _inputs, config=None, **_kwargs):  # noqa: D401
        self.calls.append(_inputs)
        if not self.scripted:
            raise RuntimeError("FakeLLM ran out of scripted responses")
        return AIMessage(content=self.scripted.pop(0))


class FakeRetriever:
    """Avoid loading sentence-transformers / Chroma in tests."""

    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs

    def retrieve(self, query: str, k: int | None = None) -> list[Document]:
        return self.docs

    def refresh(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Helpers to drive the graph with a scripted LLM
# ---------------------------------------------------------------------------

def _run_graph(scripted: list[str], retriever_docs: list[Document], question: str):
    fake_llm = FakeLLM(scripted)
    with patch.object(agent_module, "get_llm", return_value=fake_llm):
        graph = build_graph(FakeRetriever(retriever_docs))
        return graph.invoke({"question": question, "rewrites": 0, "trace": []})


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_happy_path_grounded_answer():
    docs = [Document(page_content="Mars has two moons: Phobos and Deimos.",
                     metadata={"source": "astro.pdf", "page": 3, "chunk_id": "x1"})]
    state = _run_graph(
        scripted=[
            "How many moons does Mars have?",                 # rewrite
            '{"relevant": "yes", "reason": "answers it"}',   # grade
            "Mars has two moons, Phobos and Deimos. [1]",    # generate
            '{"grounded": "yes", "reason": "supported"}',    # verify
        ],
        retriever_docs=docs,
        question="moons of mars?",
    )
    assert "two moons" in state["answer"].lower()
    assert state["grounded"] is True
    # Trace must contain each pipeline stage at least once.
    steps = {t["step"] for t in state["trace"]}
    assert {"rewrite", "retrieve", "grade", "generate", "verify"} <= steps


def test_web_fallback_when_local_irrelevant():
    docs = [Document(page_content="Unrelated content.",
                     metadata={"source": "unrelated.pdf", "chunk_id": "u1"})]
    fake_web = [Document(page_content="Mars has two moons.",
                         metadata={"source": "https://nasa.gov", "page": "web", "chunk_id": "w1"})]

    with patch.object(agent_module, "web_search", return_value=fake_web):
        state = _run_graph(
            scripted=[
                "rewritten",                                       # rewrite
                '{"relevant": "no", "reason": "off-topic"}',      # grade -> web
                "Mars has two moons. [1]",                         # generate (after web)
                '{"grounded": "yes", "reason": "ok"}',            # verify
            ],
            retriever_docs=docs,
            question="moons of mars?",
        )
    assert state["used_web"] is True
    assert state["grounded"] is True


def test_rewrite_loop_on_ungrounded_answer():
    docs = [Document(page_content="Mars has two moons.",
                     metadata={"source": "astro.pdf", "chunk_id": "x1"})]
    state = _run_graph(
        scripted=[
            "rewrite-1",                                       # 1st rewrite
            '{"relevant": "yes", "reason": "ok"}',            # grade
            "Hallucinated answer.",                            # 1st generate
            '{"grounded": "no", "reason": "not in facts"}',   # 1st verify -> rewrite
            "rewrite-2",                                       # 2nd rewrite
            '{"relevant": "yes", "reason": "ok"}',            # grade
            "Mars has two moons. [1]",                         # 2nd generate
            '{"grounded": "yes", "reason": "ok"}',            # 2nd verify -> END
        ],
        retriever_docs=docs,
        question="mars moons?",
    )
    assert state["rewrites"] >= 2
    assert state["grounded"] is True


def test_max_rewrites_terminates():
    """Even when verification keeps failing, the agent must not loop forever."""
    docs = [Document(page_content="Some context.",
                     metadata={"source": "a.pdf", "chunk_id": "x"})]

    # Build a script that always says ungrounded; we expect termination after max_rewrites.
    script = []
    # initial rewrite + 2 retries = 3 total passes through the pipeline
    for _ in range(3):
        script += [
            "rewrite",                                          # rewrite
            '{"relevant": "yes", "reason": "ok"}',             # grade
            "answer",                                            # generate
            '{"grounded": "no", "reason": "no"}',              # verify
        ]

    state = _run_graph(scripted=script, retriever_docs=docs, question="?")
    # Should bail out rather than ask the LLM for a 4th round.
    assert state["grounded"] is False
    assert state["rewrites"] <= 3
