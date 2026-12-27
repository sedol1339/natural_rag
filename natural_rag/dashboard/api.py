"""Public dashboard fields, computed from run artifacts on demand."""

import json
import logging
import re
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import yaml

from natural_rag.datasets.data import Question, RAGAnswerAndEvalsWithTrimmedAnswer, RubricsEvaluated
from natural_rag.dashboard.discovery import PROJECT_ROOT, Results, Run, index_artifacts, local_file
from natural_rag.dashboard.graph_stats import graph_stats
from natural_rag.dashboard.timings import inference_timing, timestamp_ms
from natural_rag.dashboard.ttft_calculation import FinalRequestMetrics, final_request_metrics, ttft_batch
from natural_rag.judge_presets import JUDGE_PRESETS, JudgePreset
from natural_rag.model_presets import MODEL_PRESETS, config_roles, models_for
from natural_rag.load_results import SavedAnswer, load_answer


def read_log(path: Path) -> str:
    if not local_file(path):
        raise FileNotFoundError
    text = path.read_text(encoding="utf-8", errors="replace")
    return re.sub(r"(?im)\b((?:proxy-)?authorization[\x22']?\s*[:=]).*", r"\1 [redacted]", text)


def index_log(directory: Path) -> str:
    paths = index_artifacts(directory, "index.log")
    if len(paths) == 1:
        return read_log(paths[0])
    logs = [f"=== {p.parent.name} ===\n{read_log(p)}" for p in paths if local_file(p)]
    if not logs:
        raise FileNotFoundError
    return "\n".join(logs)


def question_card(question: Question) -> dict:
    card = question.model_dump(mode="json", exclude={"eval_rules"})
    card["rules"] = {
        key: {"rubric": rule.rubric, "score": rule.score, "comment": rule.metadata.get("comment")}
        for key, rule in question.eval_rules.rubrics.items()
    } if question.eval_rules else {}
    return card


def answer_card(results: Results, run: Run, index: int) -> dict:
    saved = None
    entry = None
    if index in run.answers:
        directory = run.directory / "answers"
        if not local_file(directory / ".done") or not local_file(directory / f"{index}.json"):
            raise FileNotFoundError
        saved = load_answer(directory, index)
    if index in run.scores:
        path = run.evals_dir / f"{index}.json"
        if not local_file(path.parent / ".done") or not local_file(path):
            raise FileNotFoundError
        payload = json.loads(path.read_bytes())
        if not isinstance(payload, dict):
            raise ValueError("Expected an evaluation object")
        cls = (JUDGE_PRESETS[run.judge_preset].resolve_class(results.dataset)
               if run.judge_preset else results.dataset.eval_class)
        if "rubrics" in payload and "answer" not in payload:
            verdicts = RubricsEvaluated.model_validate(payload, strict=True)
            entry = cls(answer=saved.answer if saved else "", rubric_evals=verdicts)
        else:
            entry = cls.model_validate(payload, strict=True)
    answer = saved.answer if saved else None
    tail = None
    if entry:
        if answer is None:
            answer = entry.answer
        elif answer != entry.answer and isinstance(entry, RAGAnswerAndEvalsWithTrimmedAnswer):
            limit = entry.TRIM_ANSWER_SYMBOLS
            if len(answer) > limit and entry.answer == answer[:limit] + entry.TRIM_ANSWER_NOTE:
                tail = answer[limit:]
                answer = answer[:limit]
    metrics = final_request_metrics(run.directory, index, saved) if saved else FinalRequestMetrics()
    return {
        "answer": answer,
        "unevaluated_tail": tail,
        "prompt": entry.prompt if entry else None,
        "verdicts": entry.rubric_evals.model_dump(mode="json")["rubrics"]
                    if entry and entry.rubric_evals else None,
        "started_at_ms": timestamp_ms(saved.started_at) if saved else None,
        "timing": asdict(inference_timing(saved, metrics.ttft_ms)) if saved else None,
        "usage": {"input_tokens": metrics.input_tokens, "output_tokens": metrics.output_tokens},
    }


def config_metadata(configs: set[str]) -> tuple[dict[str, str], dict[str, frozenset[str]]]:
    descriptions = {}
    roles = {}
    for path in (PROJECT_ROOT / "engines").glob("*/configs/*.sh"):
        if path.stem not in configs:
            continue
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            logging.warning("Cannot read config %s", path, exc_info=True)
            continue
        roles[path.stem] = config_roles(source)
        match = re.search(r"^CONFIG_DESCRIPTION='([^']*)'[ \t]*$", source, re.MULTILINE)
        if match:
            descriptions[path.stem] = match[1]
    return descriptions, roles


def run_summary(run: Run, description: str | None = None, judge: JudgePreset | None = None) -> dict:
    cells = {}
    for i in sorted(run.answers | run.scores.keys()):
        cells[i] = {
            "has_answer": i in run.answers,
            "score": asdict(run.scores[i]) if i in run.scores else None,
            "has_log": run.inference[i].has_log,
            "inference": run.inference[i].requests,
            "evaluation": run.evaluation[i].requests,
        }
    return {
        "description": description,
        "judge": judge.display_name_short if judge else None,
        "judge_description": judge.display_description if judge else None,
        "index_done": run.index_done,
        "answers_done": run.answers_done,
        "evals_done": run.evals_done,
        "index": {
            **asdict(run.index_timing),
            "graph": graph_stats(run),
            "has_log": run.index_has_log,
            "requests": run.index_requests,
        },
        "mean": run.mean,
        "cells": cells,
    }


def summary(results: Results) -> dict:
    path = PROJECT_ROOT / "engines/dashboard_metainfo.yaml"
    metainfo = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
    by_config: dict[str, list[str]] = {}
    for key, run in results.runs.items():
        by_config.setdefault(run.directory.name, []).append(key)
    groups = {
        name: [key for config in dict.fromkeys(configs) for key in by_config.get(config, [])]
        for name, configs in metainfo.get("config_groups", {}).items()
    }
    descriptions, roles = config_metadata(set(by_config))
    descriptions.update(metainfo.get("descriptions", {}))
    runs = []
    for key, run in results.runs.items():
        base = run.directory.name
        judge_key = run.judge_preset or metainfo.get("default_judge")
        judge = JUDGE_PRESETS[judge_key] if judge_key else None
        preset = key.partition("/")[0] if "/" in key else "Legacy"
        description = descriptions.get(base)
        models = models_for(preset, roles.get(base, frozenset())) if preset in MODEL_PRESETS else {}
        runs.append(dict(run_summary(run, description, judge),
                         config=key, config_name=base, preset=preset, models=models,
                         run_path=key.partition("@")[0], judge_preset=run.judge_preset,
                         custom_judge=bool(judge_key and judge_key != metainfo.get("default_judge"))))
    grouped = {config for configs in groups.values() for config in configs}
    for config in results.runs:
        if config not in grouped:
            groups.setdefault("Ungrouped", []).append(config)
    return {
        "schema_version": 2, "dataset": results.name, "questions": results.question_indices,
        "question_count": len(results.dataset.questions), "rubric_questions": results.rubric_questions,
        "runs": runs,
        "tooltip_labels": metainfo.get("tooltip_labels", {}),
        "config_groups": groups,
        "pareto_group_colors": metainfo.get("pareto_group_colors", {}),
        "pareto_excluded_groups": metainfo.get("pareto_excluded_groups", []),
    }


def _timing_answers(run: Run) -> Iterator[tuple[int, SavedAnswer]]:
    directory = run.directory / "answers"
    if not local_file(directory / ".done"):
        return
    for index in sorted(run.answers):
        if not local_file(directory / f"{index}.json"):
            continue
        try:
            answer = load_answer(directory, index)
        except (OSError, ValueError) as exc:
            logging.warning("Cannot read answer %s/%s.json: %s", directory, index, exc)
            continue
        if answer is not None:
            yield index, answer


def timing_summary(results: Results) -> dict:
    timings = {}
    by_directory = {}
    for key, run in results.runs.items():
        if run.answers:
            if run.directory not in by_directory:
                by_directory[run.directory] = ttft_batch(run.directory, run.answers, _timing_answers(run))
            timings[key] = by_directory[run.directory]
    return {"runs": timings}


def _matches(text: str, loc: str | tuple[int, int]) -> Iterator[tuple[int, int]]:
    if isinstance(loc, tuple):
        if 0 <= loc[0] < loc[1] <= len(text):
            yield loc
        return
    if not loc.strip():
        return
    if "<...>" in loc:
        if loc.count("<...>") != 1 or re.search(r"[\r\n]|\\[rn]", loc):
            return
        left, sep, right = loc.partition(" <...> ")
        if not sep or not left.strip() or not right.strip():
            return
        # Both anchors are literal. The omitted text may cross line boundaries.
        # A standalone heading takes precedence over its table-of-contents entry.
        starts = list(re.finditer("^" + re.escape(left) + "$", text, re.M))
        for start in starts or re.finditer(re.escape(left), text):
            end = text.find(right, start.end())
            if end >= 0:
                yield start.start(), end + len(right)
        return
    # Heading references in the benchmarks use <Title> or [Title].
    if (loc[0], loc[-1]) in {("<", ">"), ("[", "]")}:
        title = re.escape(loc[1:-1])
        heading = re.compile(
            rf"^(?:#{{1,6}}[ \t]+|Infobox: |(?=[^\n]+\n[-=]+$))\*{{0,2}}({title})\*{{0,2}}[ \t]*$", re.M,
        )
        matches = [match.span(1) for match in heading.finditer(text)]
        if matches:
            yield from matches
            return
    # Match whitespace and emphasis around words without altering displayed text.
    tokens = re.findall(r"\s+|\w+|[^\s\w]", loc.strip())
    separator = "" if "*" in loc else r"\*{0,2}+"
    pattern = separator.join(r"\s+" if token.isspace() else re.escape(token) for token in tokens)
    for match in re.finditer(r"(?=(" + pattern + r"))", text):
        yield match.span(1)


def document_card(doc_id: str, text: str, question: Question | None) -> dict:
    spans = []
    missing = []
    sources = question.relevant if question else None
    for source in sources or []:
        if source.doc_id != doc_id:
            continue
        for loc in source.loc or []:
            matches = list(_matches(text, loc))
            if not matches:
                missing.append(loc)
            spans.extend(matches)

    # Merge overlaps before slicing by Python character offsets (including non-BMP text).
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    parts = []
    cursor = 0
    for start, end in merged:
        parts.append({"before": text[cursor:start], "match": text[start:end]})
        cursor = end
    return {"id": doc_id, "parts": parts, "tail": text[cursor:], "missing": missing}
