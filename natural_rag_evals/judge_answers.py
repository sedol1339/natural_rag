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
from natural_rag_evals.cli_arguments import add_answers_argument, add_dataset_arguments
from natural_rag_evals.utils import lock_output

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


class JudgeError(RuntimeError):
    """The judge request or verdict failed for a question."""


def max_rubric_score(rules: dict) -> int:
    return sum(check["score"] for check in rules["checks"].values() if check["score"] > 0)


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
    max_score = max_rubric_score(rules)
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
        async def judge(row: dict[str, Any]) -> None:
            nonlocal judged, failed
            rules = row.get("eval_rules")
            prompt = (RUBRIC_PROMPT if rules else REFERENCE_PROMPT).format(
                question=row["question"],
                references=json.dumps(row["references"], ensure_ascii=False),
                answer=row["answer"],
                rules=json.dumps(rules, ensure_ascii=False),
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
                    raise JudgeError(f"Question {row['q_idx']}: {type(exc).__name__}: {detail}") from exc
                row.update(verdict, status="judged")
                judged += 1
                show_progress(judged)

        show_progress(0)
        tasks = [asyncio.create_task(judge(row)) for row in rows]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if interactive:
                print(file=sys.stderr, flush=True)


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [row for row in rows if row["status"] in ("judged", "empty_answer")]
    compared = [row for row in scored if row["method"] == "reference"]
    rubric = [row for row in scored if row["method"] == "rubric"]
    ratios = [row["score_ratio"] for row in rubric if row["score_ratio"] is not None]
    return {
        "n": len(rows),
        "n_judged": sum(row["status"] == "judged" for row in rows),
        "n_empty_answers": sum("empty_answer_reason" in row for row in rows),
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
    add_dataset_arguments(p)
    add_answers_argument(p)
    p.add_argument("--require-complete", action="store_true", help=argparse.SUPPRESS)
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
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    flag = out.with_name(out.name + ".done")
    staging = out.with_name(out.name + ".tmp")
    with lock_output(out.with_name(out.name + ".lock")):
        flag.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
        staging.unlink(missing_ok=True)
        try:
            status = write_report(args, staging)
            if status == 0:
                staging.replace(out)
                flag.touch(exist_ok=False)
                print(f"Wrote {out}")
            return status
        finally:
            staging.unlink(missing_ok=True)


def empty_answer_reason(extra: Any) -> str | None:
    reason = extra.get("empty_completion") if isinstance(extra, dict) else None
    return reason if reason in ("length", "stop") else None


def write_report(args: argparse.Namespace, staging: Path) -> int:
    dataset = RAGDataset.load_from_dir(args.dataset_path, load_texts=False)
    answers_dir = args.answers_dir

    rows: list[dict[str, Any]] = []
    missing_indices = []
    for q_idx, question in enumerate(dataset.questions):
        answer_path = answers_dir / f"{q_idx}.json"
        legacy_path = answers_dir / f"{q_idx}.txt"
        if answer_path.exists():
            record = json.loads(answer_path.read_text(encoding="utf-8"))
            answer = record["answer"].strip()
            extra = record.get("extra")
        elif legacy_path.exists():
            answer = legacy_path.read_text(encoding="utf-8").strip()
            debug_path = answers_dir / f"{q_idx}.debug.json"
            extra = json.loads(debug_path.read_text(encoding="utf-8")) if not answer and debug_path.is_file() else None
        else:
            missing_indices.append(q_idx)
            continue
        empty_reason = empty_answer_reason(extra) if not answer else None
        if not answer and empty_reason is None:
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
        if empty_reason is not None:
            row["empty_answer_reason"] = empty_reason
            if row["method"] == "rubric":
                max_score = max_rubric_score(row["eval_rules"])
                checks = ChecklistEvaluated.for_empty_answer(row["eval_rules"]["checks"])
                row.update(status="empty_answer", actual_score=0, max_score=max_score,
                           score_ratio=0.0 if max_score else None, checks=checks.model_dump()["checks"])
            elif row["method"] == "reference":
                row.update(status="empty_answer", judge_correct=False)
        rows.append(row)

    if missing_indices:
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
        try:
            asyncio.run(judge_all(pending, args.judge_model, args.base_url, args.api_key, args.concurrency))
        except JudgeError as exc:
            print(f"evaluate: {exc}", file=sys.stderr, flush=True)
            return 1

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

    staging.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_arguments(parser)
    return evaluate(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
