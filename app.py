"""Streamlit UI for the Agentic RAG demo.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import dataclasses
import os
import tempfile
from pathlib import Path

import streamlit as st

# Pick up the API key from Streamlit Cloud secrets when deployed.
# Locally this is a no-op — `.env` still wins.
try:
    if "GROQ_API_KEY" in st.secrets and not os.getenv("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

from src import config as cfg
from src.agent import AgenticRAG
from src.ingestion import ingest_files, reset_index

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Agentic RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .stChatMessage { border-radius: 12px; }
    .citation-card {
        background: #f7f7fb; border: 1px solid #e6e6ef; border-radius: 10px;
        padding: 12px 14px; margin: 8px 0; font-size: 0.92rem;
        color: #1f2742;       /* force dark text — survives dark mode */
    }
    .citation-card * { color: #1f2742 !important; }
    .citation-card .src { color: #6b46c1 !important; font-weight: 700; font-size: 0.82rem; }
    .trace-step {
        background: #f0f4ff; border-left: 3px solid #6b8afd; padding: 8px 12px;
        margin: 6px 0; border-radius: 6px; font-family: ui-monospace, monospace;
        font-size: 0.85rem;
        color: #1f2742;       /* force dark text — survives dark mode */
    }
    .trace-step * { color: #1f2742 !important; }
    .trace-step b { color: #2746a8 !important; }
    .badge {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; margin-right: 6px;
    }
    .badge-ok { background: #e6f6ec; color: #0c7a3e; }
    .badge-warn { background: #fff4e0; color: #a55a00; }
    .badge-info { background: #e8efff; color: #2746a8; }
    .stat-card {
        background: linear-gradient(135deg, #6b8afd 0%, #9b6bfd 100%);
        color: white; border-radius: 12px; padding: 16px;
        text-align: center; margin-bottom: 8px;
    }
    .stat-num { font-size: 1.6rem; font-weight: 700; }
    .stat-label { font-size: 0.85rem; opacity: 0.9; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "stats" not in st.session_state:
    st.session_state.stats = {"files": 0, "chunks": 0}
if "rag" not in st.session_state:
    st.session_state.rag = None  # built lazily after API key is set


def get_rag() -> AgenticRAG:
    if st.session_state.rag is None:
        st.session_state.rag = AgenticRAG(use_reranker=True)
    return st.session_state.rag


# ---------------------------------------------------------------------------
# Sidebar — settings + ingestion
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🧠 Agentic RAG")
    st.caption("Hybrid retrieval · self-correcting agent · grounded answers")

    st.divider()

    # API key
    st.subheader("1. Connect your LLM")
    api_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Get a free key at https://console.groq.com/keys",
    )
    if api_key:
        os.environ["GROQ_API_KEY"] = api_key
        # Settings is a frozen dataclass; rebuild it so downstream callers
        # (and the LRU-cached LLM client) pick up the freshly entered key.
        cfg.settings = dataclasses.replace(cfg.settings, groq_api_key=api_key)
        # Drop any cached LLM client built before the key was available.
        from src.llm import get_llm
        get_llm.cache_clear()

    st.divider()

    # Document ingestion
    st.subheader("2. Add your documents")
    uploaded = st.file_uploader(
        "Upload PDF, DOCX, TXT, or MD",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    col_ingest, col_clear = st.columns(2)
    if col_ingest.button("Ingest", use_container_width=True, type="primary"):
        if not uploaded:
            st.warning("Upload at least one file first.")
        else:
            with st.spinner("Embedding & indexing…"):
                tmp = Path(tempfile.mkdtemp())
                paths = []
                for u in uploaded:
                    p = tmp / u.name
                    p.write_bytes(u.getbuffer())
                    paths.append(p)
                stats = ingest_files(paths)
                st.session_state.stats = {
                    "files": st.session_state.stats["files"] + stats["files"],
                    "chunks": st.session_state.stats["chunks"] + stats["chunks"],
                }
                if st.session_state.rag is not None:
                    st.session_state.rag.refresh_after_ingest()
            if stats["chunks"] > 0:
                st.success(f"Indexed {stats['chunks']} chunks from {stats['files']} file(s).")
            else:
                st.warning("No content was indexed. See errors below.")
            for err in stats.get("errors", []):
                st.error(err)

    if col_clear.button("Clear index", use_container_width=True):
        reset_index()
        st.session_state.stats = {"files": 0, "chunks": 0}
        st.session_state.rag = None
        st.session_state.messages = []
        st.success("Index cleared.")

    st.divider()
    # Stats cards
    s1, s2 = st.columns(2)
    s1.markdown(
        f"<div class='stat-card'><div class='stat-num'>{st.session_state.stats['files']}</div>"
        f"<div class='stat-label'>files</div></div>",
        unsafe_allow_html=True,
    )
    s2.markdown(
        f"<div class='stat-card'><div class='stat-num'>{st.session_state.stats['chunks']}</div>"
        f"<div class='stat-label'>chunks</div></div>",
        unsafe_allow_html=True,
    )

    st.divider()
    with st.expander("ℹ️ How this works"):
        st.markdown(
            "- **Hybrid retrieval**: BM25 + dense vectors fused with RRF.\n"
            "- **Reranker**: cross-encoder re-scores the top candidates.\n"
            "- **Agent loop**: rewrite → retrieve → grade → (web fallback) → "
            "generate → verify, with up to 2 retries on a bad grade.\n"
            "- **Citations**: every claim is grounded with [n] markers that map "
            "to numbered source blocks shown on the right."
        )


# ---------------------------------------------------------------------------
# Main pane — chat
# ---------------------------------------------------------------------------

st.title("Ask your documents")
st.caption(
    "Ground your answers in your own files. The agent decides when local context "
    "is enough and when to fall back to a live web search."
)

# Render history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("citations"):
                with st.expander(f"Sources ({len(msg['citations'])})"):
                    for i, c in enumerate(msg["citations"], start=1):
                        page = f" · p.{c['page']}" if c.get("page") else ""
                        st.markdown(
                            f"<div class='citation-card'>"
                            f"<div class='src'>[{i}] {c['source']}{page}</div>"
                            f"{c['snippet']}</div>",
                            unsafe_allow_html=True,
                        )
            if msg.get("trace"):
                with st.expander("Agent trace"):
                    for step in msg["trace"]:
                        kind = step["step"]
                        body = ", ".join(
                            f"{k}={v}" for k, v in step.items() if k != "step"
                        )
                        st.markdown(
                            f"<div class='trace-step'><b>{kind}</b> · {body}</div>",
                            unsafe_allow_html=True,
                        )


def _citations_from_state(state) -> list[dict]:
    docs = state.get("documents") or []
    return [
        {
            "source": d.metadata.get("source", "unknown"),
            "page": d.metadata.get("page", ""),
            "snippet": (d.page_content[:380] + "…") if len(d.page_content) > 380 else d.page_content,
        }
        for d in docs
    ]


def _badges(state) -> str:
    out = []
    if state.get("used_web"):
        out.append("<span class='badge badge-info'>web fallback</span>")
    if state.get("grounded"):
        out.append("<span class='badge badge-ok'>verified</span>")
    else:
        out.append("<span class='badge badge-warn'>unverified</span>")
    if state.get("rewrites", 0) > 0:
        out.append(f"<span class='badge badge-info'>rewrites: {state['rewrites']}</span>")
    return " ".join(out)


# Input
question = st.chat_input("Ask a question about your documents…")
if question:
    if not api_key:
        st.error("Please add your Groq API key in the sidebar.")
        st.stop()
    if st.session_state.stats["chunks"] == 0:
        st.error("Please ingest at least one document first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                state = get_rag().ask(question)
                answer = state.get("answer", "_No answer produced._")
                badges = _badges(state)
                st.markdown(f"{badges}<br/>{answer}", unsafe_allow_html=True)

                citations = _citations_from_state(state)
                if citations:
                    with st.expander(f"Sources ({len(citations)})"):
                        for i, c in enumerate(citations, start=1):
                            page = f" · p.{c['page']}" if c.get("page") else ""
                            st.markdown(
                                f"<div class='citation-card'>"
                                f"<div class='src'>[{i}] {c['source']}{page}</div>"
                                f"{c['snippet']}</div>",
                                unsafe_allow_html=True,
                            )

                if state.get("trace"):
                    with st.expander("Agent trace"):
                        for step in state["trace"]:
                            kind = step["step"]
                            body = ", ".join(
                                f"{k}={v}" for k, v in step.items() if k != "step"
                            )
                            st.markdown(
                                f"<div class='trace-step'><b>{kind}</b> · {body}</div>",
                                unsafe_allow_html=True,
                            )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "citations": citations,
                        "trace": state.get("trace", []),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Something went wrong: {exc}")
