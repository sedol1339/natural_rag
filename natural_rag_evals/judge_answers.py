"""Evaluate saved answers from any engine with an OpenAI-compatible LLM judge."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

from natural_rag.data import Question, RAGAnswerAndEvals, RubricsEvaluated
from natural_rag.dataset import RAGDataset
from natural_rag_evals.cli_arguments import add_answers_argument, add_dataset_arguments
from natural_rag_evals.llm_http_proxy.client import (
    JUDGE_QUESTION_HEADER,
    recording,
    register_openrouter_model,
    set_directory,
)
from natural_rag_evals.load_results import load_answer
from natural_rag_evals.utils import atomic_write, lock_output


class JudgeError(RuntimeError):
    """The judge request or verdict failed for a question."""


async def judge_all(
    answers: dict[int, RAGAnswerAndEvals], questions: Sequence[Question],
    model: str, base_url: str, api_key: str, concurrency: int, *, through_llm_proxy: bool = False,
) -> None:
    from openai import AsyncOpenAI, OpenAIError

    total = len(answers)
    judged = 0
    failed = False
    interactive = sys.stderr.isatty()
    semaphore = asyncio.Semaphore(concurrency)

    def show_progress(done: int) -> None:
        bar = ""
        if interactive and total:
            filled = 20 * done // total
            bar = f"[{'#' * filled}{'-' * (20 - filled)}] "
        print(
            f"Judge {bar}{done}/{total} (judged: {judged}, failed: {done - judged})",
            file=sys.stderr, end="\r" if interactive else "\n", flush=True,
        )

    client_options = {}
    if through_llm_proxy:
        from openai import DefaultAsyncHttpxClient

        client_options["http_client"] = DefaultAsyncHttpxClient(trust_env=False)
    async with AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0, **client_options) as client:
        async def evaluate_one(index: int, entry: RAGAnswerAndEvals) -> None:
            nonlocal judged, failed
            async with semaphore:
                if failed:
                    return
                try:
                    if through_llm_proxy:
                        await entry.evaluate(
                            questions[index], model=model, require_parameters=True,
                            client=client.with_options(default_headers={JUDGE_QUESTION_HEADER: str(index)}),
                        )
                    else:
                        await entry.evaluate(questions[index], client=client, model=model)
                except (OpenAIError, ValueError, IndexError) as exc:
                    if failed:
                        return
                    failed = True
                    show_progress(judged + 1)
                    detail = str(exc)
                    if api_key:
                        detail = detail.replace(api_key, "[redacted]")
                    raise JudgeError(f"Question {index}: {type(exc).__name__}: {detail}") from exc
                if not failed:
                    judged += 1
                    show_progress(judged)

        show_progress(0)
        tasks = [asyncio.create_task(evaluate_one(index, entry)) for index, entry in answers.items()]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if interactive:
                print(file=sys.stderr, flush=True)


def add_evaluation_arguments(p: argparse.ArgumentParser) -> None:
    add_dataset_arguments(p)
    add_answers_argument(p)
    p.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL_NAME", "gpt-4o-mini"))
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                   help="Base URL of the judge provider")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "token-abc123"))
    p.add_argument("--through-llm-proxy", action="store_true",
                   help="Use the running experiment proxy's OpenRouter URL and key and log each judge request")
    p.add_argument("--concurrency", type=int, default=os.environ.get("JUDGE_CONCURRENCY", "8"))
    p.add_argument("--out", type=Path, required=True, help="Directory for numbered rubric verdicts.")


def evaluate(args: argparse.Namespace) -> int:
    if args.concurrency < 1:
        raise ValueError("--concurrency must be positive")
    if args.through_llm_proxy:
        for name in ("LLM_PROXY_URL", "LLM_PROXY_KEY", "LLM_PROXY_ADMIN_KEY", "LLM_PROXY_ROOT"):
            if not os.getenv(name):
                raise ValueError(f"--through-llm-proxy requires {name}; start run_rest_api first")
    out = args.out
    if out.resolve() in (args.answers_dir.resolve(), args.dataset_path.resolve()):
        raise ValueError("--out must be separate from the answers and dataset directories")
    if out.exists() and not out.is_dir():
        raise ValueError(f"--out must be a directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with lock_output(out.with_name(out.name + ".lock")):
        return _evaluate_run(args)


def _evaluate_run(args: argparse.Namespace) -> int:
    out = args.out
    flag = out / ".done"
    if out.exists():
        flag.unlink(missing_ok=True)
    dataset = RAGDataset.load_from_dir(args.dataset_path, load_texts=False)
    questions = dataset.questions
    eval_class = dataset.eval_class

    answers: dict[int, RAGAnswerAndEvals] = {}
    missing: list[int] = []
    for index, question in enumerate(questions):
        rules = question.eval_rules
        if not rules or not rules.rubrics:
            continue
        saved = load_answer(args.answers_dir, index)
        if saved is None or (not saved.answer and not saved.is_empty_completion):
            missing.append(index)
            continue
        answers[index] = eval_class(
            answer=saved.answer,
            rubric_evals=None if saved.answer else RubricsEvaluated.for_empty_answer(rules.rubrics),
        )
    if missing:
        examples = ", ".join(str(index) for index in missing[:10])
        suffix = ", …" if len(missing) > 10 else ""
        raise ValueError(
            f"{len(answers)}/{len(answers) + len(missing)} answers to rubric questions in {args.answers_dir}. "
            f"Missing or empty answer files for question indices: {examples}{suffix}. Finish inference first."
        )
    if not answers:
        raise ValueError("The dataset has no questions with evaluation rubrics")

    pending = {index: entry for index, entry in answers.items() if entry.rubric_evals is None}
    with recording("evaluate") if args.through_llm_proxy else nullcontext():
        if pending:
            base_url, api_key = args.base_url, args.api_key
            if args.through_llm_proxy:
                register_openrouter_model(args.judge_model)
                set_directory("evaluate")
                base_url = os.environ["LLM_PROXY_URL"] + "/v1"
                api_key = os.environ["LLM_PROXY_KEY"]
            print(f"Judging with {args.judge_model} at {base_url}")
            try:
                asyncio.run(judge_all(
                    pending, questions, args.judge_model, base_url, api_key, args.concurrency,
                    through_llm_proxy=args.through_llm_proxy,
                ))
            except JudgeError as exc:
                print(f"evaluate: {exc}", file=sys.stderr, flush=True)
                return 1

    out.mkdir(exist_ok=True)
    for index, entry in answers.items():
        assert entry.rubric_evals is not None
        atomic_write(out / f"{index}.json", entry.model_dump_json(indent=2) + "\n")
    for path in out.glob("*.json"):
        if path.stem.isascii() and path.stem.isdecimal() and int(path.stem) not in answers:
            path.unlink()
    flag.touch()
    print(f"Wrote {len(answers)} verdicts to {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_arguments(parser)
    try:
        return evaluate(parser.parse_args())
    except (OSError, ValueError) as exc:
        print(f"evaluate: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
