# Speaker notes — Agentic RAG presentation

A 10-12 minute walkthrough. Each section: **what to say**, **what to point at**, and **likely questions**. Memorize the ideas, not the exact words — say it like you built it (because you did).

---

## Slide 1 — Title

**Open with confidence.**

> "Hi, I'm Laib. I'm going to walk you through Agentic RAG — a self-correcting retrieval system I built end-to-end on free, open-source tools. Three things I want you to take away by the end: how it's different from a traditional RAG, why every design choice was made, and how I know it actually works."

Take a breath. Don't rush.

---

## Slide 2 — The problem with LLMs

**Frame the real-world pain.**

> "LLMs sound confident even when they're wrong. Studies show up to 27% of answers contain unsupported claims when the question goes outside training data. Three failure modes: hallucination, stale knowledge, no provenance. RAG solves a lot of this — but it has a ceiling, and that's the gap I wanted to close."

Point at the 27% stat — it's the visual anchor.

**If asked**: "Where's the 27% from?" → "It's a directional figure from recent benchmarks like TruthfulQA and HaluEval — exact rates depend on domain, but it's the right order of magnitude."

---

## Slide 3 — RAG, in one slide

**Quick refresher — don't dwell here.**

> "RAG in three steps: embed your documents into vectors, retrieve the closest chunks for a question, and let the LLM answer using those chunks as context. The LLM is grounded in documents you control — that's the whole pitch. But notice: this is a chain. It runs the same path every time and hopes for the best."

The phrase "chain, not a brain" is the bridge into the next slide.

---

## Slide 4 — Traditional vs. Agentic RAG

**This is the slide that earns the title.**

> "Same goal — ground the LLM in your data. Very different control flow. A traditional RAG is a linear pipeline. The agentic version I built is a graph: it can rewrite its own query, fall back to a web search when local docs are thin, verify that its answer is grounded, and retry if it isn't. It's stateful — every decision is recorded in a trace. The point isn't that agentic is universally better — it costs more tokens and is slower. It's better when you need reliability and graceful failure."

Walk down the right column row by row if they look engaged.

**If asked**: "When would you NOT use agentic RAG?" → "Latency-critical paths, simple FAQ over a tiny well-curated corpus, or when budget is tight — extra LLM calls per query add up."

---

## Slide 5 — System architecture

**The most important slide. Spend time here.**

> "This is the LangGraph state machine. Each node is a step in the pipeline; the diamonds are decisions that change routing. Walk through it: a question comes in, gets rewritten for retrieval recall — abbreviations expanded, entities surfaced. Then hybrid retrieval. The grader judges whether what we got is enough — if not, we fall back to web search via DuckDuckGo. Generate produces an answer with bracketed citations. Verify checks the answer is actually entailed by the facts. If it isn't, the dashed line takes us back to rewrite — up to two retries. Then we end."

Trace the path with your finger or cursor.

**Why LangGraph and not LangChain LCEL?**: cycles. A self-correcting loop is exactly what graphs are for. LCEL gives you chains; you'd be wrapping retry logic around it manually.

---

## Slide 6 — Tech stack

**Free is the hook — make it land.**

> "Everything is free. Groq's free tier gives me Llama 3.3 70B at ~250 tokens per second. Embeddings and reranking run locally on CPU using HuggingFace models — no per-query API cost. ChromaDB is free and persistent. DuckDuckGo for web fallback needs no API key. Streamlit deploys free. RAGAS for evaluation. The same shape as a production stack, with no credit card required."

Don't read every cell. Just hit the highlights.

**If asked**: "Would you change any of these in production?" → "Vector store and embeddings stay; I'd swap Groq for whichever LLM the org already has access to; replace DuckDuckGo with Tavily or Bing if budget allows; keep ChromaDB for prototypes but move to Pinecone or pgvector at scale."

---

## Slide 7 — Retrieval, the foundation

**The "I know my craft" slide.**

> "A great LLM with bad context still hallucinates. So I treated retrieval as the bottleneck. Three independent levers: BM25 catches exact tokens like product codes and rare names; dense vectors catch semantics — paraphrases, synonyms. I fuse them with Reciprocal Rank Fusion, which needs no per-corpus tuning. Then a cross-encoder reranks the shortlist. Cross-encoders read query and doc together — far more accurate than bi-encoders, but too slow to run on the whole corpus. So we run them on the top 16 candidates only. Best precision per millisecond."

Pause on "best precision per millisecond" — that's the engineering takeaway.

**If asked**: "Why RRF and not weighted sum?" → "RRF is robust. A weighted sum needs you to calibrate scores across two retrievers that don't even use the same metric. RRF only uses ranks — well-studied, no hyperparameter to tune."

---

## Slide 8 — The agent loop

**Connect the architecture to code.**

> "Five nodes. Three of them are decisions. Rewrite turns a vague chat-style question into a retrieval-friendly one — fixes garbage-in-garbage-out before the index ever sees it. Retrieve runs the hybrid pipeline. Grade is an LLM call that says yes or no — is this context enough? Generate produces the answer with inline citations. Verify is a separate call: do the claims in the answer actually appear in the facts? That's the cheapest hallucination guard you can build. If verification fails, we rewrite the query and try again — but at most twice. An agent without a budget is a runaway loop."

This is the concrete-to-abstract bridge.

---

## Slide 9 — Citations

**Show, don't tell. Open the actual app and click a Sources card if possible.**

> "Every claim in the answer carries a bracketed marker — [1], [2], [3]. Each marker maps to a numbered source card showing the filename, page number, and the exact snippet that backed the claim. The user can verify the system end to end. Web-fallback sources show the URL instead. The trick is in the prompt — I number the context blocks before the LLM sees them, so the LLM treats citation as just one more required field, not a creative task."

If you have a live demo, switch to the app here and expand a Sources panel.

---

## Slide 10 — How I know it works

**This is the slide that separates "demo" from "system".**

> "Two layers of quality assurance. Unit tests run offline with a fake LLM — they exercise every branch of the agent: happy path, web fallback when grading fails, retry loop when verification fails, and termination when retries are exhausted. No infinite loops. Then I have a RAGAS evaluation harness that runs on a real Q&A dataset and reports four metrics: faithfulness for hallucination, answer relevancy for did-it-actually-answer, context precision and recall for retrieval quality. So I can answer 'does it work?' with numbers, not vibes."

Hit "vibes" with a small smile — it's the human moment that makes the slide land.

**If asked**: "What scores did you get?" → "I'd run RAGAS on a corpus before quoting numbers — the eval is plumbed in, the dataset depends on the domain. On the sample doc, faithfulness was solid; recall is the lever I'd tune most."

---

## Slide 11 — Live demo

**Switch to the app. Pre-load the sample document. Two questions ready.**

Demo script:

1. **Show ingestion**: drop a PDF, click Ingest. Stats card updates.
2. **Question 1 — easy**: "What are the five ideas behind this system?" — should retrieve cleanly, expand Sources, expand Agent trace. Point at the rewrite step and the verify step in the trace.
3. **Question 2 — web fallback trigger**: ask something not in the doc, e.g. "What's the latest LangGraph release?" Watch the trace fall through to web_search.
4. **Sources panel**: click into card [1], read out the snippet.
5. **Agent trace**: open it, walk top to bottom — rewrite, retrieve, grade, generate, verify.

Tip: have the app already running and the doc already ingested before you start the slide. Cold demos kill momentum.

---

## Slide 12 — Design decisions worth defending

**Pre-empt their questions.**

> "Five questions you might ask, with the short answers I'd give. LangGraph for cycles. Hybrid retrieval because dense alone fails on rare tokens. A separate verify node because it's the cheapest hallucination guard. Cap rewrites at two because budget matters. Groq because money is a constraint and demo quality isn't."

This slide is bait — it tells the interviewer "I've thought about every choice; ask me anything."

---

## Slide 13 — What I would build next

**Show seniority. Talk about what's missing, not what's done.**

> "Five real production gaps. Streaming generation — a perceived-latency win. A latency budget so the agent skips extra rewrites under load. ColBERT-style late-interaction embeddings for long, multi-topic chunks. A cache for repeated queries — they're free with one. And an online evaluation harness that logs every (question, context, answer) triple and runs RAGAS nightly to catch regressions. None of these are blocked on research. They're all 'next sprint'."

This is the slide that signals: I think about systems, not features.

---

## Slide 14 — Thank you

**Close clean.**

> "That's Agentic RAG: a graph, not a chain; verified, not hopeful; free to run, but production-shaped. Code is on GitHub. Happy to take questions."

Don't sit down right away — wait for the first question.

---

## Likely questions and quick answers

**"How long did this take you?"**
→ "About a week of evenings. Two days for retrieval, two for the agent, one for the UI, one for tests, one for polish."

**"What was the hardest part?"**
→ "Getting the agent to terminate cleanly when it can't ground an answer. The temptation is to keep retrying; the right move is to surface the failure honestly."

**"Why not use LlamaIndex?"**
→ "LlamaIndex is great for the retrieval side. I picked LangGraph because the agent loop — graphs with cycles — is its first-class abstraction. Could combine both in production."

**"How do you handle very large documents?"**
→ "Chunking with paragraph-aware splits and per-chunk metadata. For very large corpora, I'd add a hierarchical retriever — first retrieve documents, then chunks within them — to avoid one chunk crowding out competitors from other docs."

**"What about prompt injection?"**
→ "Real risk. Mitigations I'd add: separate system from user content with strong delimiters, sanitize document content before it enters the prompt, and consider a guard model that scans retrieved chunks for instruction-like text before they reach the generator."

**"Have you deployed this?"**
→ "Streamlit Cloud free tier — push to GitHub, point Streamlit at the repo, paste the Groq key into Secrets, done. Live URL in about 90 seconds."

**"What's a weak spot?"**
→ "The verifier is itself an LLM call — if the same model that hallucinated also verifies, you can get false confidence. Mitigation in production would be to use a different model for verification, or augment with a retrieval-grounded fact-checker."

---

## Timing cheatsheet

| Slide | Minutes |
|---|---|
| 1 — Title | 0:30 |
| 2 — Problem | 0:45 |
| 3 — RAG refresher | 0:30 |
| 4 — Traditional vs Agentic | 1:30 |
| 5 — Architecture | 2:00 |
| 6 — Stack | 1:00 |
| 7 — Retrieval | 1:30 |
| 8 — Agent loop | 1:30 |
| 9 — Citations | 0:45 |
| 10 — QA | 1:00 |
| 11 — Demo | 2:00–3:00 |
| 12 — Design decisions | 1:00 |
| 13 — Future work | 0:45 |
| 14 — Close | 0:15 |

Total: ~14 minutes without questions. If you have only 10 minutes, skip slide 6 (cover the stack inline on slide 5) and trim demo to 2 minutes.
