"""Evaluate saved answers from any engine with an OpenAI-compatible LLM judge."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from natural_rag.data import ChecklistEvaluated
from natural_rag.dataset import RAGDataset
from natural_rag_evals.utils import atomic_write

REFERENCE_PROMPT = """You are grading a question-answering system.

Question: {question}
Reference answer(s): {references}
System answer: {answer}

Is the system answer factually correct with respect to the reference answer(s)?
Ignore differences in wording, length and formatting; judge only the facts.
An answer that is missing part of a required list is incorrect.

Reply with JSON only: {{"correct": true or false, "reason": "<one short sentence>"}}"""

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


def parse_verdict(content: str, rules: dict | None) -> dict[str, Any]:
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        raise ValueError("Judge reply did not contain a JSON object")
    data = json.loads(match.group(0))
    if rules is None:
        if type(data.get("correct")) is not bool or not isinstance(data.get("reason"), str):
            raise ValueError("Expected a boolean correct and a text reason")
        return {"judge_correct": data["correct"], "judge_reason": data["reason"]}

    evaluated = ChecklistEvaluated.model_validate(data, strict=True)
    if evaluated.checks.keys() != rules["checks"].keys():
        raise ValueError("Judge reply did not match the checklist IDs")
    actual_score = sum(rules["checks"][key]["score"] for key, check in evaluated.checks.items()
                       if check.decision)
    max_score = sum(check["score"] for check in rules["checks"].values() if check["score"] > 0)
    return {
        "checks": evaluated.model_dump()["checks"],
        "actual_score": actual_score,
        "max_score": max_score,
        "score_ratio": actual_score / max_score if max_score else None,
    }


async def judge_all(
    rows: list[dict[str, Any]], model: str, base_url: str, api_key: str, concurrency: int,
) -> None:
    from openai import AsyncOpenAI, OpenAIError

    total = len(rows)
    judged = 0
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

    async with AsyncOpenAI(base_url=base_url, api_key=api_key) as client:
        async def judge(row: dict[str, Any]) -> bool:
            rules = row.get("eval_rules")
            prompt = (RUBRIC_PROMPT if rules else REFERENCE_PROMPT).format(
                question=row["question"],
                references=json.dumps(row["references"], ensure_ascii=False),
                answer=row["answer"],
                rules=json.dumps(rules, ensure_ascii=False),
            )
            for attempt in range(3):
                try:
                    async with semaphore:
                        response = await client.chat.completions.create(
                            model=model, messages=[{"role": "user", "content": prompt}], temperature=0,
                        )
                    row.update(parse_verdict(response.choices[0].message.content or "", rules))
                    row["status"] = "judged"
                    return True
                except (OpenAIError, ValueError, IndexError) as exc:
                    if attempt == 2:
                        row["status"] = "failed"
                        row["judge_error"] = f"{type(exc).__name__}: {exc}"
                    else:
                        await asyncio.sleep(2)
            return False

        show_progress(0)
        try:
            for done, task in enumerate(asyncio.as_completed(judge(row) for row in rows), start=1):
                judged += await task
                show_progress(done)
        finally:
            if interactive:
                print(file=sys.stderr, flush=True)


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    judged = [row for row in rows if row["status"] == "judged"]
    compared = [row for row in judged if row["method"] == "reference"]
    rubric = [row for row in judged if row["method"] == "rubric"]
    ratios = [row["score_ratio"] for row in rubric if row["score_ratio"] is not None]
    return {
        "n": len(rows),
        "n_judged": len(judged),
        "n_unscorable": sum(row["status"] == "unscorable" for row in rows),
        "n_failed": sum(row["status"] == "failed" for row in rows),
        "n_rubric": len(rubric),
        "n_reference": len(compared),
        "rubric_score_ratio": round(sum(ratios) / len(ratios), 4) if ratios else None,
        "judge_accuracy": (
            round(sum(row["judge_correct"] for row in compared) / len(compared), 4)
            if compared else None
        ),
    }


def add_evaluation_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset-path", type=Path, required=True)
    p.add_argument("--answers-dir", type=Path, required=True, help="Directory with numbered answer files.")
    p.add_argument("--require-complete", action="store_true", help="Require a non-empty answer to every question.")
    p.add_argument("--judge", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL_NAME", "gpt-4o-mini"))
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                   help="Base URL of the judge provider")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "token-abc123"))
    p.add_argument("--concurrency", type=int, default=os.environ.get("JUDGE_CONCURRENCY", "8"))
    p.add_argument("--group-by", default="question_type",
                   help="Question metadata field used to group scores. Pass '' to disable.")
    p.add_argument("--out", type=Path, required=True, help="Path to the JSON evaluation report.")


def evaluate(args: argparse.Namespace) -> int:
    if args.concurrency < 1:
        raise ValueError("--concurrency must be positive")
    dataset = RAGDataset.load_from_dir(args.dataset_path, load_texts=False)
    answers_dir = args.answers_dir

    rows: list[dict[str, Any]] = []
    missing_indices = []
    for q_idx, question in enumerate(dataset.questions):
        answer_path = answers_dir / f"{q_idx}.txt"
        if not answer_path.exists():
            missing_indices.append(q_idx)
            continue
        answer = answer_path.read_text(encoding="utf-8").strip()
        if args.require_complete and not answer:
            missing_indices.append(q_idx)
            continue

        references = [str(ref) for ref in [
            *question.reference_answers, *(question.metadata.get("answer_aliases") or [])
        ] if str(ref).strip()]
        group = question.metadata.get(args.group_by) if args.group_by else None
        row = {
            "q_idx": q_idx,
            "group": str(group) if group is not None else None,
            "question": question.text,
            "references": references,
            "answer": answer,
        }
        if question.eval_rules and question.eval_rules.checks:
            row.update(method="rubric", status="pending", eval_rules=question.eval_rules.model_dump(mode="json"))
        elif references:
            row.update(method="reference", status="pending")
        else:
            row.update(method=None, status="unscorable")
        rows.append(row)

    if args.require_complete and missing_indices:
        examples = ", ".join(str(index) for index in missing_indices[:10])
        if len(missing_indices) > 10:
            examples += ", …"
        print(
            f"evaluate: {len(rows)}/{len(dataset.questions)} non-empty answers in {answers_dir}. "
            f"Missing or empty answer files for question indices: {examples}. Finish inference first.",
            file=sys.stderr,
        )
        return 1
    if not rows:
        print(f"No answers found in {answers_dir}")
        return 1
    missing = len(missing_indices)
    print(f"{len(rows)} answers, {missing} missing")

    pending = [row for row in rows if row["status"] == "pending"]
    if pending:
        print(f"Judging with {args.judge_model} at {args.base_url}")
        asyncio.run(judge_all(pending, args.judge_model, args.base_url, args.api_key, args.concurrency))

    summary = {
        "n_questions": len(dataset.questions),
        "n_answers": len(rows),
        "n_missing": missing,
        **aggregate(rows),
        "judge_model": args.judge_model if pending else None,
    }
    groups = sorted({row["group"] for row in rows if row["group"] is not None})
    if groups:
        summary["group_by"] = args.group_by
        summary["by_group"] = {
            group: aggregate([row for row in rows if row["group"] == group]) for group in groups
        }

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(out_path, json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {out_path}")
    return int(summary["n_failed"] > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_arguments(parser)
    return evaluate(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
