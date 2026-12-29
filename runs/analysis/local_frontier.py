"""Recompute the non-graph local-inference frontier from saved benchmark results."""

import argparse
from dataclasses import asdict, dataclass, field
import json
import logging
import math
from pathlib import Path
from random import Random
from statistics import fmean, median
import zlib

import yaml

from natural_rag.dashboard.discovery import PROJECT_ROOT, load_dataset, read_score
from natural_rag.dashboard.logs import archives, read_record
from natural_rag.dashboard.scores import mean_score
from natural_rag.dashboard.summary_cache import local_file
from natural_rag.dashboard.timings import elapsed_ms
from natural_rag.dashboard.ttft_calculation import record_metrics
from natural_rag.datasets.data import RAGAnswerAndEvalsWithTrimmedAnswer
from natural_rag.datasets.dataset import RAGDataset
from natural_rag.judge_presets import DEFAULT_JUDGE, JUDGE_PRESETS
from natural_rag.load_results import load_answer
from natural_rag.model_presets import MODEL_PRESETS
from natural_rag.serve_models.presets import PRESETS


LOCAL_MODELS = {preset.model for preset in PRESETS.values() if preset.role == "LLM"}
ARCHIVE_ERRORS = (OSError, EOFError, ValueError, zlib.error)


@dataclass
class JudgeCost:
    recorded_usd: float = 0.0
    priced_requests: int = 0
    unpriced_requests: int = 0
    proxy_cache_hits: int = 0
    unreadable_archives: int = 0
    questions_without_archives: int = 0

    def add(self, record: dict) -> None:
        if record.get("cache_hit"):
            self.proxy_cache_hits += 1
            return
        usage = record
        for field in ("response", "body", "usage", "cost"):
            usage = usage.get(field) if isinstance(usage, dict) else None
        if type(usage) in (float, int) and math.isfinite(usage) and usage >= 0:
            self.recorded_usd += usage
            self.priced_requests += 1
        else:
            self.unpriced_requests += 1


@dataclass
class Run:
    name: str
    expected: int
    mean_quality: float | None = None
    quality: dict[int, float] = field(default_factory=dict)
    ttft_seconds: dict[int, float] = field(default_factory=dict)
    duration_seconds: dict[int, float] = field(default_factory=dict)
    issues: dict[str, list[int]] = field(default_factory=dict)
    judge_cost: JudgeCost = field(default_factory=JudgeCost)

    def flag(self, issue: str, index: int) -> None:
        self.issues.setdefault(issue, []).append(index)

    @property
    def median_ttft(self) -> float | None:
        if self.expected and len(self.ttft_seconds) * 10 >= self.expected * 9:
            return median(self.ttft_seconds.values())
        return None

    @property
    def eligible(self) -> bool:
        return (self.mean_quality is not None and self.median_ttft is not None
                and "nonlocal_inference" not in self.issues)


def percentile(values, proportion: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * proportion
    left = math.floor(position)
    right = math.ceil(position)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def saved_eval_matches(path: Path, answer: str, dataset: RAGDataset) -> bool:
    payload = json.loads(path.read_bytes())
    if "answer" not in payload:
        return True
    cls = JUDGE_PRESETS[DEFAULT_JUDGE].resolve_class(dataset)
    if issubclass(cls, RAGAnswerAndEvalsWithTrimmedAnswer) and len(answer) > cls.TRIM_ANSWER_SYMBOLS:
        answer = answer[:cls.TRIM_ANSWER_SYMBOLS] + cls.TRIM_ANSWER_NOTE
    return isinstance(payload["answer"], str) and payload["answer"].strip() == answer.strip()


def read_run(directory: Path, dataset: RAGDataset, rubric_questions: list[int]) -> Run:
    run = Run(f"{directory.parent.name}/{directory.name}", len(rubric_questions))
    answers = directory / "answers"
    evals = directory / "evals" / DEFAULT_JUDGE
    answers_done = local_file(answers / ".done")
    evals_done = local_file(evals / ".done")
    score_objects = []
    for i in rubric_questions:
        question = dataset.questions[i]
        eval_path = evals / f"{i}.json"
        answer = None
        try:
            if answers_done and local_file(answers / f"{i}.json"):
                answer = load_answer(answers, i)
        except (OSError, ValueError) as exc:
            logging.warning("Cannot read %s/%d.json: %s", answers, i, exc)
        if evals_done:
            try:
                score = read_score(eval_path, question.eval_rules)
                if score is not None:
                    score_objects.append(score)
                    if score.maximum > 0:
                        run.quality[i] = score.actual / score.maximum
                    if answer and not saved_eval_matches(eval_path, answer.answer, dataset):
                        run.flag("evaluated_answer_mismatch", i)
            except (OSError, ValueError) as exc:
                run.flag("invalid_evaluation", i)
                logging.warning("Cannot read %s: %s", eval_path, exc)
            eval_archives = archives(directory / "requests/evaluate" / DEFAULT_JUDGE / str(i))
            if not eval_archives:
                run.judge_cost.questions_without_archives += 1
            for path in eval_archives:
                try:
                    run.judge_cost.add(read_record(path))
                except ARCHIVE_ERRORS as exc:
                    run.judge_cost.unreadable_archives += 1
                    logging.warning("Cannot read %s: %s", path, exc)
        if answer is None:
            run.flag("missing_answer", i)
            continue
        if answer.is_empty_completion or answer.is_failed_answer:
            run.flag("failed_or_empty_answer", i)
        if (duration := elapsed_ms(answer.started_at, answer.finished_at)) is not None:
            run.duration_seconds[i] = duration / 1000
        infer_archives = archives(directory / "requests/infer" / str(i))
        if not infer_archives:
            run.flag("missing_inference_archive", i)
            continue
        try:
            record = read_record(infer_archives[-1])
        except ARCHIVE_ERRORS as exc:
            run.flag("invalid_inference_archive", i)
            logging.warning("Cannot read %s: %s", infer_archives[-1], exc)
            continue
        if record.get("backend") not in (None, "local", "llama"):
            run.flag("nonlocal_inference", i)
        if (ttft := record_metrics(record, answer).ttft_ms) is not None:
            run.ttft_seconds[i] = ttft / 1000
        else:
            reason = "proxy_cache_hit" if record.get("cache_hit") else "missing_or_invalid_ttft"
            run.flag(reason, i)
    run.mean_quality = mean_score(score_objects, run.expected)
    return run


def collect_runs(dataset_name: str, dataset: RAGDataset, generated: Path, presets: list[str]) -> list[Run]:
    root = generated.resolve() / dataset_name
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a local dataset results directory: {root}")
    metainfo = yaml.safe_load((PROJECT_ROOT / "engines/dashboard_metainfo.yaml").read_text())
    excluded = set(metainfo.get("pareto_excluded_groups", []))
    omit = {config for group, members in metainfo["config_groups"].items()
            if group.startswith("Graph") or group in excluded for config in members}
    rubric_questions = [i for i, q in enumerate(dataset.questions) if q.eval_rules and q.eval_rules.rubrics]
    runs = []
    for preset in presets:
        if MODEL_PRESETS[preset]["INFERENCE_LLM"] not in LOCAL_MODELS:
            raise ValueError(f"{preset!r} is not a local inference preset")
        parent = root / preset
        if parent.is_symlink() or not parent.is_dir():
            continue
        for directory in sorted(parent.iterdir()):
            if directory.name.startswith(".") or directory.name in omit:
                continue
            if (not directory.is_symlink() and directory.is_dir()
                    and any((directory / stage).is_dir() for stage in ("answers", "evals"))):
                run = read_run(directory, dataset, rubric_questions)
                if "nonlocal_inference" in run.issues:
                    logging.warning("Excluding %s because final inference archives report a remote backend", run.name)
                else:
                    runs.append(run)
    return runs


def frontier(runs: list[Run]) -> list[Run]:
    eligible = [(ttft, -quality, run.name, run) for run in runs if run.eligible
                and (ttft := run.median_ttft) is not None and (quality := run.mean_quality) is not None]
    best = []
    best_quality = -math.inf
    for _, negative_quality, _, run in sorted(eligible):
        if -negative_quality > best_quality:
            best_quality = -negative_quality
            best.append(run)
    return best


def paired_delta(left: dict[int, float], right: dict[int, float], statistic, count: int, rng: Random) -> dict:
    pairs = [(left[i], right[i]) for i in sorted(left.keys() & right.keys())]
    if not pairs:
        raise ValueError("No paired questions")
    a, b = zip(*pairs)
    deltas = []
    for _ in range(count):
        x, y = zip(*rng.choices(pairs, k=len(pairs)))
        deltas.append(statistic(x) - statistic(y))
    return {"questions": len(pairs), "delta": statistic(a) - statistic(b),
            "ci95": [percentile(deltas, .025), percentile(deltas, .975)]}


def compare(left: Run, right: Run, count: int, seed: int) -> dict:
    if not (left.eligible and right.eligible):
        raise ValueError("Paired comparisons require two eligible runs")
    rng = Random(seed)
    return {
        "candidate": left.name, "baseline": right.name, "replicates": count, "seed": seed,
        "mean_quality": paired_delta(left.quality, right.quality, fmean, count, rng),
        "median_ttft_seconds": paired_delta(left.ttft_seconds, right.ttft_seconds, median, count, rng),
    }


def make_report(dataset_name: str, dataset: RAGDataset, runs: list[Run], comparisons: list[dict]) -> dict:
    judge = JUDGE_PRESETS[DEFAULT_JUDGE]
    return {
        "dataset": dataset_name,
        "questions": len(dataset.questions),
        "rubric_questions": sum(bool(q.eval_rules and q.eval_rules.rubrics) for q in dataset.questions),
        "judge": {"preset": DEFAULT_JUDGE, "model": judge.llm, "reasoning": judge.reasoning,
                  "eval_class": judge.resolve_class(dataset).__name__},
        "frontier": [run.name for run in frontier(runs)],
        "runs": {run.name: dict(asdict(run), eligible=run.eligible, median_ttft=run.median_ttft,
                               p90_ttft=percentile(run.ttft_seconds.values(), .9),
                               p90_duration=percentile(run.duration_seconds.values(), .9)) for run in runs},
        "comparisons": comparisons,
    }


def print_report(report: dict) -> None:
    print(f"{report['dataset']} · {report['rubric_questions']} of {report['questions']} questions have rubrics"
          f" · {report['judge']['model']} ({report['judge']['reasoning']})")
    n = sum(run["eligible"] for run in report["runs"].values())
    print(f"\n{n} of {len(report['runs'])} local non-graph runs are eligible.\n")
    if report["frontier"]:
        print("| Pareto point | Quality | Median TTFT | P90 TTFT | TTFT samples | Recorded judge cost |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for name in report["frontier"]:
            run = report["runs"][name]
            cost = run["judge_cost"]
            usd = f"${cost['recorded_usd']:.4f}" if cost["priced_requests"] else "—"
            print(f"| {name} | {run['mean_quality']:.2%} | {run['median_ttft']:.3f} s | "
                  f"{run['p90_ttft']:.3f} s | {len(run['ttft_seconds'])}/{run['expected']} | {usd} |")
    for result in report["comparisons"]:
        print(f"\n{result['candidate']} vs {result['baseline']}")
        for key, label, factor, unit in (
            ("mean_quality", "Mean quality", 100, "pp"),
            ("median_ttft_seconds", "Median TTFT", 1, "s"),
        ):
            data = result[key]
            lower, upper = data["ci95"]
            print(f"- {label} {data['delta'] * factor:+.3f} {unit}, "
                  f"95% CI [{lower * factor:+.3f}, {upper * factor:+.3f}], n={data['questions']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="bl")
    parser.add_argument("--generated", type=Path, default=PROJECT_ROOT / "generated")
    local_presets = [name for name, models in MODEL_PRESETS.items() if models["INFERENCE_LLM"] in LOCAL_MODELS]
    parser.add_argument("--preset", action="append", choices=local_presets, help="Local preset to include, repeatable.")
    parser.add_argument("--compare", action="append", nargs=2, default=[], metavar=("CANDIDATE", "BASELINE"),
                        help="Paired comparison of preset/config runs, repeatable.")
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args()
    if args.bootstrap_replicates < 1:
        parser.error("--bootstrap-replicates must be positive")
    try:
        dataset = load_dataset(args.dataset)
        runs = collect_runs(args.dataset, dataset, args.generated, list(dict.fromkeys(args.preset or local_presets)))
        by_name = {run.name: run for run in runs}
        comparisons = []
        for candidate, baseline in args.compare:
            for name in (candidate, baseline):
                if name not in by_name:
                    raise ValueError(f"No included run {name!r}")
            comparisons.append(compare(by_name[candidate], by_name[baseline], args.bootstrap_replicates, args.seed))
        report = make_report(args.dataset, dataset, runs, comparisons)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print_report(report)


if __name__ == "__main__":
    main()
