"""End-to-end quality evaluation with RAGAS.

Why this script exists
----------------------
Unit tests check that the *plumbing* is correct. They cannot tell us whether
the system actually answers questions well. RAGAS gives us four reference
metrics that, together, cover both retrieval and generation quality:

    - faithfulness        : is the answer entailed by the retrieved context?
                            (catches hallucination)
    - answer_relevancy    : does the answer actually address the question?
    - context_precision   : are the retrieved chunks the right ones?
                            (catches over-retrieval)
    - context_recall      : did we retrieve everything needed for the answer?
                            (catches under-retrieval)

Run:
    python evaluate.py --dataset eval/sample_qa.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from datasets import Dataset

from src.agent import AgenticRAG


def _build_eval_rows(rag: AgenticRAG, qa: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in qa:
        state = rag.ask(item["question"])
        rows.append(
            {
                "question": item["question"],
                "answer": state.get("answer", ""),
                "contexts": [d.page_content for d in (state.get("documents") or [])],
                "ground_truth": item.get("ground_truth", ""),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="eval/sample_qa.json",
        help="JSON file with [{question, ground_truth}, ...]",
    )
    parser.add_argument("--out", default="eval/results.json")
    args = parser.parse_args()

    path = Path(args.dataset)
    if not path.exists():
        raise SystemExit(f"Dataset not found: {path}")
    qa = json.loads(path.read_text())

    rag = AgenticRAG(use_reranker=True)
    rows = _build_eval_rows(rag, qa)
    ds = Dataset.from_list(rows)

    # Import lazily so unit tests don't require ragas.
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    )

    result = evaluate(
        ds,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    print("\n=== RAGAS scores ===")
    print(result)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result.to_pandas().to_dict(), indent=2))
    print(f"\nWrote per-question scores to {args.out}")


if __name__ == "__main__":
    main()
