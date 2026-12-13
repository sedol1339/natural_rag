from __future__ import annotations

import argparse
import os
from pathlib import Path

from natural_rag.dataset import RAGDataset
from nano_graphrag_runtime import DEFAULT_QUERY_MODE, ModelSettings, add_model_arguments, open_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NanoGraphRAG on a dataset.")
    dataset_path = os.environ.get("DATASET_PATH") or None
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=dataset_path,
        required=dataset_path is None,
        help="Path to dataset directory or file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", "generated/nano_graphrag")),
        help="Output directory for index and answers.",
    )
    parser.add_argument(
        "--build-index",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--answer",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--force",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--query-mode",
        default=os.environ.get("QUERY_MODE", DEFAULT_QUERY_MODE),
    )
    add_model_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = ModelSettings.from_args(args)

    dataset = RAGDataset.load_from_dir(args.dataset_path)
    dataset_name = args.dataset_path.stem if args.dataset_path.is_file() else args.dataset_path.name
    index_dir = args.output_dir / dataset_name / "index"
    answers_dir = args.output_dir / dataset_name / "answers"
    index_dir.mkdir(parents=True, exist_ok=True)
    answers_dir.mkdir(parents=True, exist_ok=True)

    with open_pipeline(index_dir, settings, query_mode=args.query_mode) as pipeline:
        if args.build_index:
            pipeline.build_index(documents=list(dataset.documents.values()))

        if args.answer:
            for q_idx, question in enumerate(dataset.questions):
                answer_path = answers_dir / f"{q_idx}.txt"
                if not answer_path.exists() or args.force:
                    answer, _ = pipeline.generate_answer(question.text)
                    answer_path.write_text(answer, encoding="utf-8")


if __name__ == "__main__":
    main()
