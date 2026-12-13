from __future__ import annotations

import argparse
import os
from pathlib import Path

from natural_rag.dataset import RAGDataset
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
    index_dir = os.environ.get("INDEX_DIR") or None
    answers_dir = os.environ.get("ANSWERS_DIR") or None
    parser.add_argument("--index-dir", type=Path, default=index_dir, required=index_dir is None)
    parser.add_argument("--answers-dir", type=Path, default=answers_dir)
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
    args = parser.parse_args()
    if args.answer and args.answers_dir is None:
        parser.error("--answers-dir is required when generating answers")
    return args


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

    index_dir, answers_dir = args.index_dir, args.answers_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    if args.answer:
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
