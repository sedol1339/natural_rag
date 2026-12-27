"""Evaluate saved answers from any engine with an OpenAI-compatible LLM judge."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import urlsplit

from natural_rag.datasets.data import HAIKU_5_5, Question, RAGAnswerAndEvals, RubricsEvaluated
from natural_rag.datasets.dataset import EVAL_CLASSES, RAGDataset
from natural_rag.cli_arguments import add_answers_argument, add_dataset_arguments
from natural_rag import QUESTION_INDEX_HEADER
from natural_rag.serve_models.client import recording
from natural_rag.judge_presets import DEFAULT_JUDGE, JUDGE_PRESETS
from natural_rag.load_results import load_answer
from natural_rag.utils import atomic_write


class JudgeError(RuntimeError):
    """The judge request or verdict failed for a question."""


MAX_JUDGE_RETRIES = 5


def retry_delay(exc: Exception, attempt: int) -> float | None:
    """Only retry transient API failures. OpenRouter also reports limits in the error body."""
    from openai import APIConnectionError

    if attempt >= MAX_JUDGE_RETRIES:
        return None
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else {}
    metadata = error.get("metadata") if isinstance(error, dict) else None
    metadata = metadata if isinstance(metadata, dict) else {}
    budget = status == 402 and metadata.get("reason") == "in_flight_budget_exhausted"
    if not (budget or isinstance(exc, APIConnectionError) or status in (408, 409, 429, 500, 502, 503, 504)):
        return None
    delay = 2 ** (attempt + 1)
    for headers in (getattr(getattr(exc, "response", None), "headers", {}), metadata.get("headers")):
        if not hasattr(headers, "get"):
            continue
        value = headers.get("Retry-After") or headers.get("retry-after")
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            continue
        if 0 < seconds <= 3600:
            return max(delay, seconds)
    return 120 if budget else delay


async def judge_all(
    answers: dict[int, RAGAnswerAndEvals], questions: Sequence[Question],
    model: str, base_url: str, api_key: str, concurrency: int,
    max_completion_tokens: int | None = None, *, agent_description: str | None = None,
    reasoning: str | None = None,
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
    if urlsplit(base_url).hostname in {"localhost", "127.0.0.1", "::1"}:
        from openai import DefaultAsyncHttpxClient

        client_options["http_client"] = DefaultAsyncHttpxClient(trust_env=False)
    async with AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0, **client_options) as client:
        async def evaluate_one(index: int, entry: RAGAnswerAndEvals) -> None:
            nonlocal judged, failed
            async with semaphore:
                if failed:
                    return
                try:
                    for attempt in range(MAX_JUDGE_RETRIES + 1):
                        try:
                            await entry.evaluate(
                                questions[index], model=model, agent_description=agent_description,
                                client=client.with_options(default_headers={QUESTION_INDEX_HEADER: str(index)}),
                                max_completion_tokens=max_completion_tokens, reasoning=reasoning,
                            )
                            break
                        except OpenAIError as exc:
                            delay = retry_delay(exc, attempt)
                            if delay is None:
                                raise
                            reason = getattr(exc, "status_code", None) or type(exc).__name__
                            print(f"Judge question {index}: {reason}, retry {attempt + 1}/{MAX_JUDGE_RETRIES}"
                                  f" in {delay:g}s", file=sys.stderr, flush=True)
                            await asyncio.sleep(delay)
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
    p.add_argument("--judge-preset", choices=JUDGE_PRESETS,
                   help=f"Judge model and class (default: {DEFAULT_JUDGE})")
    p.add_argument("--eval-class", choices=sorted(EVAL_CLASSES),
                   help="Override the dataset's evaluation class for this run")
    p.add_argument("--judge-model", help="Custom model for a standalone evaluation")
    base_url = os.getenv("OPENAI_BASE_URL")
    p.add_argument("--base-url", default=base_url, required=not base_url,
                   help="OpenAI-compatible judge endpoint (or set OPENAI_BASE_URL)")
    p.add_argument("--api-key",
                   help="API key for the judge endpoint (or set OPENAI_API_KEY)")
    p.add_argument("--concurrency", type=int, default=os.environ.get("JUDGE_CONCURRENCY", "8"))
    p.add_argument("--max-completion-tokens", type=int, help="Token limit per judge completion")
    p.add_argument("--out", type=Path, required=True, help="Evaluation root. Presets write to a subdirectory named after the preset.")


def evaluate(args: argparse.Namespace) -> int:
    if args.concurrency < 1:
        raise ValueError("--concurrency must be positive")
    if args.max_completion_tokens is not None and args.max_completion_tokens < 1:
        raise ValueError("--max-completion-tokens must be positive")
    custom = args.judge_model or args.eval_class
    if args.judge_preset and custom:
        raise ValueError("--judge-preset cannot be combined with --judge-model or --eval-class")
    name = None if custom else args.judge_preset or DEFAULT_JUDGE
    preset = JUDGE_PRESETS[name] if name else None
    model = preset.llm if preset else args.judge_model or os.getenv("JUDGE_MODEL_NAME", HAIKU_5_5)
    out = args.out / name if name else args.out
    if args.out.is_symlink() or out.is_symlink():
        raise ValueError("Evaluation directories must not be symlinks")
    if {args.out.resolve(), out.resolve()} & {args.answers_dir.resolve(), args.dataset_path.resolve()}:
        raise ValueError("--out must be separate from the answers and dataset directories")
    if out.exists() and not out.is_dir():
        raise ValueError(f"--out must be a directory: {out}")
    flag = out / ".done"
    if out.exists():
        flag.unlink(missing_ok=True)
    dataset = RAGDataset.load_from_dir(
        args.dataset_path, load_texts=False, include_agent_description=args.include_agent_description,
    )
    questions = dataset.questions
    if preset:
        eval_class = preset.resolve_class(dataset)
    else:
        eval_class = EVAL_CLASSES[args.eval_class] if args.eval_class else dataset.eval_class

    answers: dict[int, RAGAnswerAndEvals] = {}
    missing: list[int] = []
    for index, question in enumerate(questions):
        rules = question.eval_rules
        if not rules or not rules.rubrics:
            continue
        saved = load_answer(args.answers_dir, index)
        if saved is None or (not saved.answer and not (saved.is_empty_completion or saved.is_failed_answer)):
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
    proxy_url = os.getenv("LLM_PROXY_URL")
    api_key = args.api_key
    logs = nullcontext()
    if proxy_url and args.base_url.rstrip("/") == proxy_url.rstrip("/") + "/v1":
        api_key = api_key or "local"
        stage = f"evaluate/{name or '.custom'}"
        log_dir = Path(os.environ["LLM_PROXY_ROOT"]).resolve() / stage
        if log_dir.parent.is_symlink() or log_dir.is_symlink():
            raise ValueError("Evaluation log directories must not be symlinks")
        for path in (args.answers_dir, args.dataset_path, out):
            if path.resolve().is_relative_to(log_dir):
                raise ValueError(f"{path} must be outside the evaluation log directory {log_dir}")
        logs = recording(stage, directory=f"{stage}/{{header:{QUESTION_INDEX_HEADER}}}/raw")
    elif api_key is None:
        api_key = os.environ.get("OPENAI_API_KEY", "token-abc123")
    with logs:
        if pending:
            print(f"Judging with {model} at {args.base_url}")
            try:
                asyncio.run(judge_all(
                    pending, questions, model, args.base_url, api_key, args.concurrency,
                    max_completion_tokens=args.max_completion_tokens, agent_description=dataset.agent_description,
                    reasoning=preset.reasoning if preset else ("medium" if model == HAIKU_5_5 else None),
                ))
            except JudgeError as exc:
                print(f"evaluate: {exc}", file=sys.stderr, flush=True)
                return 1

    out.mkdir(parents=True, exist_ok=True)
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
