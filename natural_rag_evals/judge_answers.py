"""Evaluate saved answers from any engine with an OpenAI-compatible LLM judge."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from natural_rag.data import ChecklistEvaluated, LLMJudgeEvalChecklist, Question, RAGAnswerAndEvals
from natural_rag.dataset import RAGDataset
from natural_rag_evals.cli_arguments import add_answers_argument, add_dataset_arguments
from natural_rag_evals.load_results import load_answer
from natural_rag_evals.utils import atomic_write, lock_output

RUBRIC_PROMPT = """Evaluate the system answer using the checklist below.
Use the reference answers as background. For each check, decide whether its text
applies to the system answer. A penalty check gets decision=true if the answer
contains the mistake described in that check. The scores will be calculated separately.

Question: {question}
Reference answer(s): {references}
System answer: {answer}

Checklist: {rules}

Reply with a JSON object with a "checks" field keyed by the exact checklist IDs.
Return one object per ID with "decision" (boolean), "reasoning" (short explanation)
and "confidence" ("low", "moderate", or "high"). Include every ID exactly once."""


class JudgeError(RuntimeError):
    """The judge request or verdict failed for a question."""


def parse_verdict(content: str, rules: LLMJudgeEvalChecklist) -> ChecklistEvaluated:
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        raise ValueError("Judge reply did not contain a JSON object")
    evaluated = ChecklistEvaluated.model_validate_json(match[0], strict=True)
    if evaluated.checks.keys() != rules.checks.keys():
        raise ValueError("Judge reply did not match the checklist IDs")
    return evaluated


async def judge_all(
    answers: dict[int, RAGAnswerAndEvals], questions: Sequence[Question],
    model: str, base_url: str, api_key: str, concurrency: int,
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

    async with AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0) as client:
        async def judge(index: int, entry: RAGAnswerAndEvals) -> None:
            nonlocal judged, failed
            question = questions[index]
            rules = question.eval_rules
            assert rules is not None
            references = [str(ref) for ref in [
                *question.reference_answers, *(question.metadata.get("answer_aliases") or []),
            ] if str(ref).strip()]
            prompt = RUBRIC_PROMPT.format(
                question=question.text,
                references=json.dumps(references, ensure_ascii=False),
                answer=entry.answer,
                rules=rules.model_dump_json(),
            )
            async with semaphore:
                if failed:
                    return
                try:
                    response = await client.chat.completions.create(
                        model=model, messages=[{"role": "user", "content": prompt}], temperature=0,
                    )
                    if failed:
                        return
                    verdict = parse_verdict(response.choices[0].message.content or "", rules)
                except (OpenAIError, ValueError, IndexError) as exc:
                    if failed:
                        return
                    failed = True
                    show_progress(judged + 1)
                    detail = str(exc)
                    if api_key:
                        detail = detail.replace(api_key, "[redacted]")
                    raise JudgeError(f"Question {index}: {type(exc).__name__}: {detail}") from exc
                entry.evals = verdict
                judged += 1
                show_progress(judged)

        show_progress(0)
        tasks = [asyncio.create_task(judge(index, entry)) for index, entry in answers.items()]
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
    p.add_argument("--concurrency", type=int, default=os.environ.get("JUDGE_CONCURRENCY", "8"))
    p.add_argument("--out", type=Path, required=True, help="Directory for numbered checklist verdicts.")


def evaluate(args: argparse.Namespace) -> int:
    if args.concurrency < 1:
        raise ValueError("--concurrency must be positive")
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
    questions = RAGDataset.load_from_dir(args.dataset_path, load_texts=False).questions

    answers: dict[int, RAGAnswerAndEvals] = {}
    missing: list[int] = []
    for index, question in enumerate(questions):
        rules = question.eval_rules
        if not rules or not rules.checks:
            continue
        saved = load_answer(args.answers_dir, index)
        if saved is None or (not saved.answer and not saved.is_empty_completion):
            missing.append(index)
            continue
        answers[index] = RAGAnswerAndEvals(
            answer=saved.answer,
            evals=None if saved.answer else ChecklistEvaluated.for_empty_answer(rules.checks),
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

    pending = {index: entry for index, entry in answers.items() if entry.evals is None}
    if pending:
        print(f"Judging with {args.judge_model} at {args.base_url}")
        try:
            asyncio.run(judge_all(
                pending, questions, args.judge_model, args.base_url, args.api_key, args.concurrency,
            ))
        except JudgeError as exc:
            print(f"evaluate: {exc}", file=sys.stderr, flush=True)
            return 1

    out.mkdir(exist_ok=True)
    for index, entry in answers.items():
        assert entry.evals is not None
        atomic_write(out / f"{index}.json", entry.evals.model_dump_json(indent=2) + "\n")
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
