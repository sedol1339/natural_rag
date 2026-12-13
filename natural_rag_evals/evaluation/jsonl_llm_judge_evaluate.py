"""Evaluate a previously consolidated answers JSON with the shared LLM judge."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from natural_rag_evals.evaluation.judge_answers import add_evaluation_arguments, evaluate

logger = logging.getLogger(__name__)


def _read_answers_file(path: Path) -> dict[str, str]:
    json_answers = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(json_answers, list):
        raise ValueError(f"Answers file must contain a JSON list: {path}")

    answers_by_question: dict[str, str] = {}
    for item in json_answers:
        if not isinstance(item, dict):
            continue
        question_text = item["question"]
        rag_answer = item.get("rag_answer", "")
        if not isinstance(rag_answer, str):
            if rag_answer is None:
                logger.warning("RAG answer for question %s is None", question_text)
            else:
                logger.error(
                    "RAG answer for question %s is not a string: %r (type %s)",
                    question_text, rag_answer, type(rag_answer),
                )
            rag_answer = ""
        if question_text in answers_by_question:
            logger.warning("Duplicate question in answers file, keeping first occurrence: %s", question_text)
            continue
        answers_by_question[question_text] = rag_answer
    return answers_by_question


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--answers-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-base-url")
    parser.add_argument("--judge-api-key")
    args = parser.parse_args()
    answers = _read_answers_file(args.answers_file)

    shared = argparse.ArgumentParser()
    add_evaluation_arguments(shared)
    flags = [
        "--dataset-path", str(args.dataset_path),
        "--answers-dir", str(args.answers_file.parent),
        "--out", str(args.out),
    ]
    for flag, value in [("--judge-model", args.judge_model), ("--base-url", args.judge_base_url),
                        ("--api-key", args.judge_api_key)]:
        if value is not None:
            flags.extend([flag, value])
    return evaluate(shared.parse_args(flags), answers_by_question=answers)


if __name__ == "__main__":
    raise SystemExit(main())
