from __future__ import annotations

import argparse
import os
from pathlib import Path

from natural_rag.dataset import RAGDataset
from natural_rag_evals.run_layout import resolve_run_dirs
from lightrag_runtime import ModelSettings, add_model_arguments, open_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LightRAG on a dataset.")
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
        default=Path(os.environ.get("OUTPUT_DIR", "generated/lightrag")),
        help="Output directory for index and answers.",
    )
    parser.add_argument(
        "--index-model",
        default=os.environ.get("INDEX_MODEL"),
        help="Label of the model that BUILT the graph (e.g. gpt-oss-20b). "
             "When set, inserted into the index/answers path as a subdirectory.",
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
        "--limit-docs",
        type=int,
        default=int(os.environ.get("LIMIT_DOCS", "0")) or None,
        help="Index only the first N documents (smoke tests).",
    )
    parser.add_argument(
        "--limit-questions",
        type=int,
        default=int(os.environ.get("LIMIT_QUESTIONS", "0")) or None,
        help="Answer only the first N questions (smoke tests).",
    )
    add_model_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = ModelSettings.from_args(args)

    dataset = RAGDataset.load_from_dir(args.dataset_path)
    if args.limit_docs is not None or args.limit_questions is not None:
        documents = (
            dict(list(dataset.documents.items())[: args.limit_docs])
            if args.limit_docs is not None
            else dataset.documents
        )
        questions = dataset.questions
        if args.limit_docs is not None:
            if args.limit_questions is not None:
                # Порядок корпуса не связан с вопросами: первые попавшиеся
                # доки может не касаться ни один вопрос. Поэтому срез для
                # смоука собираем из доков, на которые ссылаются первые N
                # вопросов, и только потом добираем корпусом до лимита.
                wanted: list[str] = []
                seen_ids: set[str] = set()
                for q in questions[: args.limit_questions]:
                    for source in q.relevant or []:
                        if source.doc_id in dataset.documents and source.doc_id not in seen_ids:
                            seen_ids.add(source.doc_id)
                            wanted.append(source.doc_id)
                rest = [i for i in dataset.documents if i not in seen_ids]
                keep_ids = (wanted + rest)[: args.limit_docs]
                documents = {i: dataset.documents[i] for i in keep_ids}
            # Вопросы, чьи relevant-источники выпали при обрезке корпуса,
            # невалидны (check_ids_exist упадёт). Фильтруем по всему списку
            # и только потом берём первые N — иначе на датасетах, где первые
            # вопросы ссылаются на отрезанные доки, смоук остался бы без
            # ни одного ответимого вопроса.
            answerable = [
                q for q in questions
                if q.relevant is None
                or all(s.doc_id in documents for s in q.relevant)
            ]
            dropped = len(questions) - len(answerable)
            if dropped:
                print(
                    f"--limit-docs: {dropped} of {len(questions)} question(s) "
                    "reference docs outside the kept corpus slice"
                )
            if args.limit_questions is not None:
                questions = answerable[: args.limit_questions]
            else:
                questions = answerable
        elif args.limit_questions is not None:
            questions = questions[: args.limit_questions]
        dataset = RAGDataset(documents=documents, questions=questions)

    index_dir, answers_dir, _ = resolve_run_dirs(
        args.output_dir, args.dataset_path, args.index_model
    )
    index_dir.mkdir(parents=True, exist_ok=True)
    answers_dir.mkdir(parents=True, exist_ok=True)

    with open_pipeline(index_dir, settings) as pipeline:
        if args.build_index:
            pipeline.build_index(documents=list(dataset.documents.values()))

        if args.answer:
            for q_idx, question in enumerate(dataset.questions):
                answer_path = answers_dir / f'{q_idx}.txt'
                if not answer_path.exists() or args.force:
                    answer, _ = pipeline.generate_answer(question.text)
                    answer_path.write_text(answer)


if __name__ == "__main__":
    main()
