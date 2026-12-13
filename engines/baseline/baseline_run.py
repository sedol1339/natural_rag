from __future__ import annotations

import argparse
import asyncio
import json
import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

from answer import generate_answer
from tree import TreeKnowledgeBase
from trusted_index import load_trusted_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline on a dataset.")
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
        default=Path(os.environ.get("OUTPUT_DIR", "generated/baseline")),
        help="Output directory for index and answers.",
    )
    parser.add_argument(
        "--build-index",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Build a new index. With --no-build-index, only open a trusted local entries.pkl.",
    )
    parser.add_argument(
        "--answer",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--openai-base-url",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )
    parser.add_argument(
        "--openai-api-key",
        default=os.environ.get("OPENAI_API_KEY"),
    )
    parser.add_argument(
        "--openai-rate-min-delay",
        type=float,
        default=float(os.environ.get("OPENAI_RATE_MIN_DELAY", "2")),
    )
    parser.add_argument(
        "--openai-rate-max-simultaneous",
        type=int,
        default=int(os.environ.get("OPENAI_RATE_MAX_SIMULTANEOUS", "10")),
    )
    parser.add_argument(
        "--llm-cache",
        default=os.environ.get("LLM_CACHE", "tmp/llm_cache"),
    )
    parser.add_argument(
        "--llm-debug-cache",
        default=os.environ.get("LLM_DEBUG_CACHE", "tmp/llm_debug_cache"),
    )
    parser.add_argument(
        "--max-completion-tokens",
        type=int,
        default=int(os.environ.get("MAX_COMPLETION_TOKENS", "100000")),
    )
    parser.add_argument(
        "--llm-model",
        default=os.environ.get("LLM_MODEL", "mistralai/mistral-medium-3"),
    )
    return parser.parse_args()


async def run(args: argparse.Namespace) -> None:
    if not (args.build_index or args.answer):
        return
    if not args.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required")

    from ragu.models.llm import LLMOpenAI
    from ragu.models.openai import CachedAsyncOpenAI
    from natural_rag.dataset import RAGDataset

    dataset = RAGDataset.load_from_dir(args.dataset_path)
    dataset_name = args.dataset_path.stem if args.dataset_path.is_file() else args.dataset_path.name

    index_dir = args.output_dir / dataset_name / "index"
    answers_dir = args.output_dir / dataset_name / "answers"
    index_path = index_dir / "entries.pkl"

    client = CachedAsyncOpenAI(
        base_url=args.openai_base_url,
        api_key=args.openai_api_key,
        rate_min_delay=args.openai_rate_min_delay,
        rate_max_simultaneous=args.openai_rate_max_simultaneous,
        retry_times_sec=(2, 2, 2, 2, 2),
        cache=args.llm_cache,
        debug_errors_storage=args.llm_debug_cache,
        max_completion_tokens=args.max_completion_tokens,
    )

    llm = LLMOpenAI(client=client, model_name=args.llm_model)

    if args.build_index:
        from build import build_base_from_docs

        base = TreeKnowledgeBase()
        await build_base_from_docs(llm, base, list(dataset.documents.values()), dump_stages_dir=answers_dir)
        base.check_if_entry_tree_valid()
        index_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=index_dir, delete=False) as file:
            temporary_path = Path(file.name)
        try:
            with temporary_path.open("wb") as file:
                pickle.dump(base.entries(), file)
            temporary_path.replace(index_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    else:
        base = load_trusted_index(index_path)

    if args.answer:
        answers_dir.mkdir(parents=True, exist_ok=True)
        for index, question in enumerate(dataset.questions):
            answer, context = await generate_answer(llm, base, question.text)
            (answers_dir / f"{index}.context.json").write_text(
                json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8",
            )
            (answers_dir / f"{index}.txt").write_text(answer, encoding="utf-8")


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
