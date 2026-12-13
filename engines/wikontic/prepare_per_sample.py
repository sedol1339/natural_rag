"""Prepare HTTP parameters for a Wikontic per-sample index and its questions."""

import argparse
import json
from pathlib import Path

from sample_documents import select_sample_documents, validate_samples


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-sample-docs", type=int, default=20)
    parser.add_argument("--mode", choices=("dynamic", "structured"), default="dynamic")
    parser.add_argument("--language", choices=("en", "ru"), default="en")
    args = parser.parse_args()
    if args.per_sample_docs < 0:
        parser.error("--per-sample-docs must be zero or positive")

    from natural_rag.dataset import RAGDataset

    dataset = RAGDataset.load_from_dir(args.dataset_path)
    samples = []
    question_params = {}
    for index, (sample_id, document_ids) in enumerate(
        select_sample_documents(dataset, args.per_sample_docs)
    ):
        samples.append({"sample_id": sample_id, "document_ids": document_ids})
        question_params[str(index)] = {"sample_id": sample_id}

    validate_samples(samples, list(dataset.documents))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "index_params.json", {
        "scope": "per_sample",
        "samples": samples,
        "mode": args.mode,
        "language": args.language,
    })
    write_json(args.output_dir / "question_params.json", question_params)
    print(f"Prepared {len(samples)} samples in {args.output_dir}")


if __name__ == "__main__":
    main()
