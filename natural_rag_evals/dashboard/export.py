"""Write a self-contained snapshot from an explicit selection of public fields."""

import hashlib
import html
import json
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from natural_rag.data import RAGAnswerAndEvalsWithTrimmedAnswer
from natural_rag_evals.dashboard.discovery import Results, Run


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                    encoding="utf-8")


def export_log(run: Run, relative: str, target: Path) -> bool:
    source = run.directory / relative
    if not source.is_file() or source.resolve() != run.directory.resolve() / relative:
        return False
    text = source.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"(?im)\b((?:proxy-)?authorization[\x22']?\s*[:=]).*", r"\1 [redacted]", text)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return True


def request_count(directory: Path) -> int:
    raw = directory / "raw"
    if raw.resolve() != raw:
        return 0
    return sum(1 for path in raw.glob("*.json.gz") if not path.is_symlink() and path.is_file())


def answer_card(run: Run, index: int) -> dict:
    saved = run.answers.get(index)
    entry = run.evaluations.get(index)
    answer = saved.answer if saved else None
    tail = None
    if entry:
        if answer is None:
            answer = entry.answer
        elif isinstance(entry, RAGAnswerAndEvalsWithTrimmedAnswer):
            limit = entry.TRIM_ANSWER_SYMBOLS
            if len(answer) > limit and entry.answer == answer[:limit] + entry.TRIM_ANSWER_NOTE:
                tail = answer[limit:]
                answer = answer[:limit]
    return {
        "answer": answer,
        "unevaluated_tail": tail,
        "prompt": entry.prompt if entry else None,
        "verdicts": entry.rubric_evals.model_dump(mode="json")["rubrics"]
                    if entry and entry.rubric_evals else None,
        "timing": asdict(run.timings[index]) if saved else None,
    }


def export_run(run: Run, target: Path) -> dict:
    requests = run.directory.resolve() / "requests"
    cells = {}
    for i in sorted(run.answers.keys() | run.evaluations.keys()):
        write_json(target / f"{i}.json", answer_card(run, i))
        cells[i] = {
            "has_answer": i in run.answers,
            "score": asdict(run.scores[i]) if i in run.scores else None,
            "has_log": export_log(run, f"answers/{i}/infer.log", target / f"{i}.txt"),
            "inference": request_count(requests / "infer" / str(i)),
            "evaluation": request_count(requests / "evaluate" / str(i)),
        }
    return {
        "config": run.directory.name,
        "index_done": run.index_done,
        "answers_done": run.answers_done,
        "evals_done": run.evals_done,
        "index": {
            **asdict(run.index_timing),
            "has_log": export_log(run, "index.log", target / "index.txt"),
            "requests": request_count(requests / "index"),
        },
        "mean": run.mean,
        "cells": cells,
    }


def write_snapshot(results: Results, root: Path) -> None:
    version = uuid4().hex
    data = root / version
    indices = results.question_indices
    for i in indices:
        question = results.dataset.questions[i]
        card = question.model_dump(mode="json", exclude={"eval_rules"})
        card["rules"] = {
            key: {"rubric": rule.rubric, "score": rule.score, "comment": rule.metadata.get("comment")}
            for key, rule in question.eval_rules.rubrics.items()
        } if question.eval_rules else {}
        write_json(data / "questions" / f"{i}.json", card)
    runs = [export_run(run, data / "runs" / str(n)) for n, run in enumerate(results.runs.values())]
    write_json(root / "summary.json", {
        "schema_version": 1, "build": version, "dataset": results.name, "questions": indices, "runs": runs,
    })
    # Temporary landing page until the Vue bundle is integrated.
    title = html.escape(results.name)
    (root / "index.html").write_text(
        f'<!doctype html><meta charset="utf-8"><title>{title}</title><h1>{title}</h1>'
        f'<p>{len(runs)} pipelines, {len(indices)} questions</p><a href="summary.json">Summary</a>',
        encoding="utf-8",
    )


MARKER = ".natural-rag-dashboard"


def fingerprint(root: Path) -> str:
    """Detect unrelated files and local edits before replacing a previous snapshot."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in output: {path}")
        if path == root / MARKER:
            continue
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        if not path.is_dir():
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def build(results: Results, out: Path) -> None:
    if out.is_symlink() or not out.name or out.name == "..":
        raise ValueError(f"Expected a dedicated dashboard directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "new"
        stage.mkdir()
        write_snapshot(results, stage)
        (stage / MARKER).write_text(fingerprint(stage))
        previous = Path(tmp) / "previous"
        if out.exists():
            marker = out / MARKER
            if any(out.iterdir()) and (
                not marker.is_file() or marker.is_symlink() or marker.read_text() != fingerprint(out)
            ):
                raise ValueError(f"Output is not an unmodified dashboard build: {out}")
            out.rename(previous)
        try:
            stage.rename(out)
        except OSError:
            if previous.exists():
                previous.rename(out)
            raise
