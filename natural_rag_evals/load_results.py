"""Load saved evaluation reports into Natural RAG data models."""

from __future__ import annotations

import json
from pathlib import Path

from natural_rag.data import ChecklistEvaluated, RAGAnswerAndEvals


def load_eval_results(path: str | Path) -> dict[int, RAGAnswerAndEvals]:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    return parse_eval_results(report)


def parse_eval_results(report: dict) -> dict[int, RAGAnswerAndEvals]:
    results = {}
    for row in report["rows"]:
        q_idx = row["q_idx"]
        if q_idx in results:
            raise ValueError(f"Duplicate question index in evaluation report: {q_idx}")
        evals = None
        if "checks" in row:
            evals = ChecklistEvaluated.model_validate({"checks": row["checks"]}, strict=True)
        elif row.get("status") == "empty_answer" and row.get("method") == "rubric":
            evals = ChecklistEvaluated.for_empty_answer(row["eval_rules"]["checks"])
        results[q_idx] = RAGAnswerAndEvals(answer=row["answer"], evals=evals)
    return results
