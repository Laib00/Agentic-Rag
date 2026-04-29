"""All prompt templates live here so they're easy to iterate on."""
from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# 1. Query rewriter — turns vague user questions into retrieval-friendly queries.
# ---------------------------------------------------------------------------
REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rewrite user questions to maximise retrieval recall against a "
            "vector database. Expand abbreviations, surface key entities, and "
            "remove conversational filler. Output ONLY the rewritten query — no "
            "preamble, no quotes.",
        ),
        ("human", "Original question:\n{question}\n\nRewritten query:"),
    ]
)


# ---------------------------------------------------------------------------
# 2. Retrieval grader — does the retrieved context actually answer the question?
#    A binary classifier prompt; we parse "yes"/"no" plus a short reason.
# ---------------------------------------------------------------------------
GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance grader for a RAG system. Decide whether "
            "the provided CONTEXT contains enough information to answer the "
            "QUESTION. Respond with a JSON object: "
            '{{"relevant": "yes"|"no", "reason": "<one short sentence>"}}. '
            "Be conservative — answer 'no' if the context is only tangentially related.",
        ),
        ("human", "QUESTION:\n{question}\n\nCONTEXT:\n{context}"),
    ]
)


# ---------------------------------------------------------------------------
# 3. Generator — produces the final grounded answer with inline citations.
# ---------------------------------------------------------------------------
GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a careful research assistant. Answer the user's question "
            "USING ONLY the provided CONTEXT. Rules:\n"
            "1. Cite every factual claim with bracketed markers like [1], [2] "
            "matching the numbered context blocks below.\n"
            "2. If the context is insufficient, say so explicitly — do NOT invent facts.\n"
            "3. Keep the answer concise but complete.\n"
            "4. Do not mention 'the context' — speak directly to the user.",
        ),
        (
            "human",
            "QUESTION: {question}\n\nNUMBERED CONTEXT:\n{context}\n\n"
            "Answer with inline citations:",
        ),
    ]
)


# ---------------------------------------------------------------------------
# 4. Hallucination check — is the generated answer actually supported?
# ---------------------------------------------------------------------------
HALLUCINATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You verify whether an ANSWER is supported by the provided FACTS. "
            'Respond with JSON: {{"grounded": "yes"|"no", "reason": "<short>"}}. '
            "An answer is grounded only if every non-trivial claim is "
            "directly entailed by the facts.",
        ),
        ("human", "FACTS:\n{context}\n\nANSWER:\n{answer}"),
    ]
)
