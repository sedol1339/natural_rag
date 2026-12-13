"""Consolidate per-question answer files into a single JSON.

Engines write one ``<q_idx>.txt`` file per question. This script joins
those files with the dataset questions and writes a JSON answer list.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from natural_rag.dataset import RAGDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Consolidate <q_idx>.txt answers into one JSON.")
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--answers-dir", type=Path, required=True)
    parser.add_argument("--answers-json-file", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = RAGDataset.load_from_dir(args.dataset_path)

    answers_json = []
    for q_idx, question in enumerate(dataset.questions):
        answer_path = args.answers_dir / f"{q_idx}.txt"
        if answer_path.exists():
            answers_json.append({
                "question": question.text,
                "rag_answer": answer_path.read_text(encoding="utf-8"),
            })
        else:
            print(f"Warning: answer for question {q_idx} not found")

    json_path = args.answers_json_file
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(answers_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(answers_json)} answers to {json_path}")


if __name__ == "__main__":
    main()
