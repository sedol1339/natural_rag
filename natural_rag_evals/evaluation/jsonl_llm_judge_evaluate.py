"""Evaluate a previously consolidated answers JSON with the shared LLM judge."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from natural_rag_evals.evaluation.judge_answers import add_evaluation_arguments, evaluate

logger = logging.getLogger(__name__)


def _read_answers_file(answers_dir: Path, answers_pattern: str) -> dict[str, str]:
    answer_files = sorted(answers_dir.glob(answers_pattern))
    if len(answer_files) != 1:
        raise FileNotFoundError(
            f"Found {len(answer_files)} files matching {answers_pattern} in {answers_dir}, expected 1"
        )
    json_answers = json.loads(answer_files[0].read_text(encoding="utf-8"))
    if not isinstance(json_answers, list):
        raise ValueError(f"Answers file must contain a JSON list: {answer_files[0]}")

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
    parser.add_argument("--dataset-name", default=os.environ.get("DATASET_NAME"))
    parser.add_argument("--answers-dir", type=Path, default=os.environ.get("ANSWERS_DIR"))
    parser.add_argument("--answers-pattern", help="Glob for the consolidated JSON (default <dataset>_*.json).")
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-base-url")
    parser.add_argument("--judge-api-key")
    args = parser.parse_args()
    if not args.dataset_name:
        parser.error("--dataset-name is required (or set DATASET_NAME)")
    engine = os.environ.get("RAG_ENGINE", "ragu")
    answers_dir = args.answers_dir or Path(f"generated/{engine}_{args.dataset_name}/answers")
    answers = _read_answers_file(answers_dir, args.answers_pattern or f"{args.dataset_name}_*.json")

    shared = argparse.ArgumentParser()
    add_evaluation_arguments(shared)
    flags = ["--dataset-path", f"datasets/{args.dataset_name}", "--answers-dir", str(answers_dir)]
    for flag, value in [("--judge-model", args.judge_model), ("--base-url", args.judge_base_url),
                        ("--api-key", args.judge_api_key)]:
        if value is not None:
            flags.extend([flag, value])
    return evaluate(shared.parse_args(flags), answers_by_question=answers)


if __name__ == "__main__":
    raise SystemExit(main())
