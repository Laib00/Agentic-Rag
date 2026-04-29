# Agentic RAG

A self-correcting Retrieval-Augmented Generation system with hybrid retrieval, cross-encoder reranking, and an agentic loop that grades its own answers and falls back to live web search when local documents are insufficient. Built entirely on free, open-source tools.

## Demo

![demo screenshot placeholder](./docs/demo.png)

Live demo (Streamlit Cloud): _add link after deploy_

## What this project demonstrates

- **Agentic control flow** with LangGraph — the system makes decisions (rewrite the query? trust the retrieved context? fall back to web search? accept the answer?) instead of running a fixed pipeline.
- **Hybrid retrieval** — BM25 for exact-token matches, dense vectors for semantic similarity, fused with Reciprocal Rank Fusion. Cross-encoder reranks the shortlist for the best precision/cost trade-off.
- **Grounded answers with inline citations** that map to numbered, expandable source cards in the UI.
- **Hallucination check** — every answer is verified against its source context before being shown.
- **Quality measurement** — RAGAS evaluation script reports faithfulness, answer relevancy, context precision, and context recall, not just vibes.
- **Free stack** — Groq (free tier), local sentence-transformer embeddings, ChromaDB on disk, DuckDuckGo for web search. No paid APIs.

## Architecture

```
                    ┌────────────┐
         user ─────►│  rewrite   │   improves recall vs. raw question
                    └─────┬──────┘
                          ▼
                    ┌────────────┐    BM25 ─┐
                    │  retrieve  │           ├─► RRF fuse ─► cross-encoder rerank
                    └─────┬──────┘   dense ─┘
                          ▼
                    ┌────────────┐  no  ┌──────────────┐
                    │   grade    │─────►│  web search  │  (DuckDuckGo, free)
                    └─────┬──────┘      └──────┬───────┘
                          │ yes                │
                          ▼                    │
                    ┌────────────┐◄────────────┘
                    │  generate  │   answer with [n] citations
                    └─────┬──────┘
                          ▼
                    ┌────────────┐  ungrounded ┐
                    │   verify   │─────────────┘ rewrite & retry (≤2)
                    └─────┬──────┘
                          │ grounded
                          ▼
                         END
```

## Stack

| Concern | Choice | Why |
|---|---|---|
| Orchestration | **LangGraph** | First-class support for cyclic, stateful agents — the right primitive for self-correction |
| LLM | **Groq · Llama 3.3 70B** | Free tier, very low latency (~250 tok/s), strong reasoning |
| Embeddings | **BAAI/bge-small-en-v1.5** | Top of MTEB for its size class, runs on CPU |
| Reranker | **ms-marco-MiniLM-L-6-v2** | Standard cross-encoder; best quality-per-millisecond |
| Vector store | **ChromaDB** | Free, persistent, runs locally |
| Sparse retrieval | **rank-bm25** | Battle-tested BM25 implementation |
| Web fallback | **DuckDuckGo** | No API key, free for personal use |
| UI | **Streamlit** | Fast to build, free hosting on Streamlit Cloud |
| Evaluation | **RAGAS** | Standard RAG eval framework |

## Traditional RAG vs. Agentic RAG

| | Traditional RAG | Agentic RAG (this project) |
|---|---|---|
| Control flow | Linear chain: retrieve → generate | Graph with conditional edges and cycles |
| Query handling | Used as-is | Rewriter expands abbreviations, surfaces entities |
| Retrieval strategy | Single retriever | Hybrid (dense + sparse) + reranker |
| Failure handling | Returns whatever was retrieved | Grader can reject context and fall back to web |
| Hallucination | Hopes for the best | Explicit verification node, retries on failure |
| Tool use | None | Vector store + web search, chosen by evidence |
| Stateful reasoning | No | Yes (rewrite count, used_web flag, trace) |
| Recoverable failures | "I don't know" or wrong answer | Self-corrects up to N times, then admits limits |

The point isn't that agentic RAG is universally better — it's slower and uses more tokens. It's better when you need **reliability** and **handle edge cases gracefully**: ambiguous questions, gaps in your corpus, questions that need fresh information.

## Thought process & implementation flow

The order in which I built this matters and reflects how I'd build any RAG system in production:

1. **Start with retrieval, not generation.** A great LLM with bad context still hallucinates. I built and tested the hybrid retriever first, with deterministic chunk IDs so I could track exactly which chunk surfaced for which query.
2. **Make chunking metadata-rich.** Every chunk carries `source` + `page` so citations are trivial later. Choosing recursive paragraph-aware splitting over fixed-size character splitting was the single biggest recall win.
3. **Add reranking only after measuring.** The bi-encoder gets you ~80% of the way there. The cross-encoder rerank closes the gap on tricky queries. I kept it pluggable so it can be turned off for latency-critical use cases.
4. **Build the agent as a graph, not a chain.** I used LangGraph because cycles (retry on bad grading) and conditional edges (web fallback) are expressible directly. A LangChain LCEL chain would have forced me into ugly retry decorators.
5. **Make the agent observable.** Every node appends to a `trace` list that the UI surfaces in an expandable panel. This is what turns "magic" into "system" — for both debugging and for demoing.
6. **Verify before answering.** A separate verification node checks that the generated answer is actually entailed by the retrieved facts. This is the cheapest hallucination guard available.
7. **Cap the retries.** A self-correcting loop without a budget is a runaway loop. I cap rewrites at 2 and surface the count in the UI badges.

## Citations

The generator prompt requires bracketed `[1]`, `[2]` markers tied to numbered context blocks. The UI maps each marker back to a card showing the source filename, page, and a snippet — click-to-expand. Web-fallback citations show the URL.

## Optimised retrieval

Three independent levers, all measurable:

1. **Hybrid retrieval (dense + sparse) with RRF.** Captures both semantic and exact-token matches; consistently outperforms either alone.
2. **Cross-encoder reranking.** A small model (~22M params) re-scores the shortlist. Major precision gain at the top of the list (where it matters for answer quality) at low marginal cost.
3. **Query rewriting.** Vague chat-style questions get rewritten into retrieval-friendly queries before they ever hit the index — this fixes the "garbage in, garbage out" failure mode without touching the index.

The baseline is **dense-only** retrieval; everything above can be turned off in `config.py` to A/B test the contribution.

## Quality assurance

### Unit tests (offline, no LLM)

- `tests/test_ingestion.py` — chunking respects size and overlap, page metadata propagates, chunk IDs are deterministic.
- `tests/test_retriever.py` — RRF fusion gives higher rank to documents that appear in both retrievers, handles disjoint and empty inputs.
- `tests/test_agent.py` — drives the LangGraph state machine with a fake LLM and fake retriever to exercise every branch:
  - happy path (grounded answer on first try)
  - web fallback when grader rejects local context
  - retry loop when verifier rejects the first answer
  - termination when retries are exhausted (no infinite loops)

Run with: `pytest`

### End-to-end evaluation (online)

`evaluate.py` runs the agent over a Q&A dataset and reports RAGAS metrics:

| Metric | What it catches |
|---|---|
| `faithfulness` | Hallucination — claims not entailed by context |
| `answer_relevancy` | Answers that don't address the actual question |
| `context_precision` | Retrieved noise crowding out signal |
| `context_recall` | Missing the chunks needed to answer |

Run with: `python evaluate.py --dataset eval/sample_qa.json`

## Setup

```bash
# 1. Clone & install
pip install -r requirements.txt

# 2. Get a free Groq key at https://console.groq.com/keys
cp .env.example .env
# edit .env and paste your key

# 3. Run
streamlit run app.py
```

Then upload PDFs in the sidebar, click Ingest, and ask questions.

## Free deployment (Streamlit Cloud)

1. Push this repo to GitHub.
2. Sign in at [streamlit.io/cloud](https://streamlit.io/cloud).
3. New app → point to your repo and `app.py`.
4. In Settings → Secrets, add `GROQ_API_KEY = "..."`.
5. Deploy. You get a public URL on the free tier.

## Project structure

```
agentic-rag/
├── app.py                     # Streamlit UI
├── evaluate.py                # RAGAS evaluation runner
├── requirements.txt
├── .env.example
├── pytest.ini
├── README.md
├── eval/
│   └── sample_qa.json         # eval dataset template
├── src/
│   ├── config.py              # central settings
│   ├── ingestion.py           # loaders, chunker, vector store
│   ├── retriever.py           # hybrid retrieval + reranking
│   ├── llm.py                 # Groq client
│   ├── prompts.py             # all prompt templates
│   ├── web_search.py          # DuckDuckGo fallback
│   └── agent.py               # LangGraph agent
└── tests/
    ├── test_ingestion.py
    ├── test_retriever.py
    └── test_agent.py
```

## What I would do next

These are real production gaps, not marketing fluff:

- **Per-query latency budget.** Right now the agent will rewrite up to twice; under load this is two extra LLM round-trips. A latency budget would degrade gracefully when SLOs are at risk.
- **Streaming generation.** Current implementation returns the full answer at once. Token streaming improves perceived latency a lot.
- **Multi-vector embeddings (ColBERT-style).** Single-vector embeddings struggle with long, multi-topic chunks. Late-interaction models address this directly.
- **Caching.** A simple `(rewritten_query → docs)` cache would make repeated questions free.
- **Online evaluation harness.** Log every (question, retrieved_chunks, answer) triple and run RAGAS nightly to catch regressions.

## License

MIT.
