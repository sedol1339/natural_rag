"""Read a single dataset and its runs, keeping stage completion independent."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from natural_rag.datasets.data import LLMJudgeEvalRubrics, RubricsEvaluated
from natural_rag.datasets.dataset import RAGDataset
from natural_rag.dashboard.scores import Score, calculate_score, mean_score
from natural_rag.dashboard.summary_cache import (
    Answer, Evaluation, EvaluationStage, Index, InferenceStage, SummaryCache,
    count_archives, local_file, revision, rubrics_hash,
)
from natural_rag.dashboard.timings import IndexTiming, load_index_timing
from natural_rag.index_sources import manifest_path, owner_path, owners
from natural_rag.model_presets import MODEL_PRESETS
from natural_rag.judge_presets import DEFAULT_JUDGE, JUDGE_PRESETS


# Editable installs use the checkout. Wheels contain the UI but no datasets.
_CHECKOUT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = _CHECKOUT if (_CHECKOUT / "pyproject.toml").is_file() else Path.cwd()


def index_artifact(run: Path, name: str) -> Path:
    """Allow shared index artifacts at the same relative path in a sibling run."""
    path = run / name
    resolved = path.resolve()
    root = run.parent
    if resolved.is_relative_to(root):
        relative = resolved.relative_to(root)
        if relative.parts[1:] == Path(name).parts:
            return resolved
    return path


def index_runs(run: Path) -> list[Path]:
    try:
        names = owners(run)
    except (OSError, ValueError) as exc:
        logging.warning("Invalid index sources: %s", exc)
        return []
    return [owner_path(run, name) for name in names] or [run]


def index_artifacts(run: Path, name: str) -> list[Path]:
    return [index_artifact(source, name) for source in index_runs(run)]


def combined_timing(paths: list[Path]) -> IndexTiming:
    timings = [load_index_timing(p.parent) if local_file(p) else IndexTiming() for p in paths]
    if len(timings) == 1:
        return timings[0]
    if not timings or any(t.duration_ms is None for t in timings):
        return IndexTiming()
    statuses = {t.status for t in timings}
    return IndexTiming(status=statuses.pop() if len(statuses) == 1 else "mixed",
                       duration_ms=sum(t.duration_ms for t in timings))


def pipeline_timing(owners: list[Path], presets: list[Path]) -> IndexTiming:
    """Include build-only inputs without making them required for inference."""
    paths: set[Path] = set()
    visiting: set[Path] = set()

    def include(run: Path, expected_id: str | None = None) -> None:
        if run in visiting:
            raise ValueError(f"Cyclic index sources at {run}")
        file = manifest_path(run)
        manifest = json.loads(file.read_bytes()) if local_file(file) else {}
        if not isinstance(manifest, dict):
            raise ValueError(f"Invalid manifest at {run}")
        if expected_id is not None and manifest.get("index_id") != expected_id:
            raise ValueError(f"Missing or replaced index at {run}")
        timing = index_artifact(run, "index_timing.json")
        if timing in paths:
            return
        sources = manifest.get("index_sources", {})
        if not isinstance(sources, dict):
            raise ValueError(f"Invalid index sources at {run}")
        visiting.add(run)
        for name, index_id in sources.items():
            if (not name or Path(name).name != name or name == ".." or "\x00" in name
                    or not isinstance(index_id, str) or not index_id):
                raise ValueError(f"Invalid index source at {run}")
            # Build manifests store a logical config and the exact index revision.
            for parent in dict.fromkeys([run.parent, *presets]):
                candidate = parent / name
                file = manifest_path(candidate)
                if candidate.is_symlink() or not local_file(file):
                    continue
                metadata = json.loads(file.read_bytes())
                if isinstance(metadata, dict) and metadata.get("index_id") == index_id:
                    include(candidate, index_id)
                    break
            else:
                raise ValueError(f"Missing or replaced index {name} at {run}")
        visiting.remove(run)
        paths.add(timing)

    try:
        for owner in owners:
            include(owner)
    except (OSError, ValueError) as exc:
        logging.warning("Cannot calculate pipeline timing: %s", exc)
        return IndexTiming()
    return combined_timing(sorted(paths))


@dataclass(frozen=True)
class Run:
    directory: Path
    index_done: bool
    answers_done: bool
    evals_done: bool
    index_timing: IndexTiming
    answers: set[int]
    scores: dict[int, Score]
    mean: float | None
    index_requests: int
    index_has_log: bool
    inference: dict[int, Answer]
    evaluation: dict[int, Evaluation]
    judge_preset: str | None

    @property
    def evals_dir(self) -> Path:
        return self.directory / "evals" / (self.judge_preset or "")

    @property
    def evaluation_logs(self) -> Path:
        return self.directory / "requests/evaluate" / (self.judge_preset or "")


@dataclass(frozen=True)
class Results:
    name: str
    dataset: RAGDataset
    runs: dict[str, Run]
    rubric_questions: list[int]

    @property
    def question_indices(self) -> list[int]:
        return sorted({i for run in self.runs.values() for i in run.answers | run.scores.keys()})


def read_score(path: Path, rules: LLMJudgeEvalRubrics | None) -> Score | None:
    if not rules or not rules.rubrics or not local_file(path):
        return None
    payload = json.loads(path.read_bytes())
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    verdict = RubricsEvaluated.model_validate(payload.get("rubric_evals", payload), strict=True)
    if verdict.rubrics.keys() != rules.rubrics.keys():
        raise ValueError(f"Rubric IDs in {path} do not match the dataset")
    return calculate_score(rules, verdict)


class Scan:
    """Share each owner's cache across all its consumers during one refresh."""

    def __init__(self, dataset: RAGDataset):
        self.dataset = dataset
        self.presets: list[Path] = []
        self.rubric_questions = [i for i, q in enumerate(dataset.questions) if q.eval_rules and q.eval_rules.rubrics]
        self.rules = rubrics_hash(dataset)
        self.caches: dict[Path, SummaryCache] = {}
        self.changed: set[Path] = set()

    def cache(self, directory: Path) -> SummaryCache:
        if directory not in self.caches:
            self.caches[directory] = SummaryCache.load(directory)
        return self.caches[directory]

    def save(self) -> None:
        for directory in self.changed:
            self.caches[directory].save(directory)

    def index(self, owner: Path) -> tuple[bool, int, bool]:
        marker = index_artifact(owner, "index/.done")
        requests = index_artifact(owner, "requests/index")
        log = index_artifact(owner, "index.log")
        stamp = revision(marker)
        if stamp is None:
            return False, count_archives(requests), local_file(log)
        # Legacy runs may link all three artifacts to the same sibling.
        if marker.parent.parent == requests.parent.parent == log.parent:
            owner = log.parent
        sources = [str(p.relative_to(owner.parent)) for p in (marker, requests, log)]
        cache = self.cache(owner)
        entry = cache.index
        if entry is None or entry.done_mtime_ns != stamp or entry.sources != sources:
            entry = Index(done_mtime_ns=stamp, requests=count_archives(requests),
                          has_log=local_file(log), sources=sources)
            cache.index = entry
            self.changed.add(owner)
        return True, entry.requests, entry.has_log

    def load(self, directory: Path, judge: str | None = None) -> Run:
        cache = self.cache(directory)
        answers_dir = directory / "answers"
        evals_dir = directory / "evals" / (judge or "")
        logs = directory / "requests/evaluate" / (judge or "")
        requests = directory / "requests"
        answer_stamp = revision(answers_dir / ".done")
        eval_stamp = revision(evals_dir / ".done")
        questions = self.dataset.questions
        inf, ev = cache.inference, cache.evaluations.get(judge or "")
        if answer_stamp is not None and (
            inf is None or inf.done_mtime_ns != answer_stamp or len(inf.questions) != len(questions)
        ):
            cache.inference = inf = InferenceStage(done_mtime_ns=answer_stamp, questions=[
                Answer(has_answer=local_file(answers_dir / f"{i}.json"),
                       has_log=local_file(answers_dir / f"{i}/infer.log"),
                       requests=count_archives(requests / "infer" / str(i)))
                for i in range(len(questions))
            ])
            self.changed.add(directory)
        if eval_stamp is not None and (
            ev is None or ev.done_mtime_ns != eval_stamp or ev.rubrics_hash != self.rules
            or len(ev.questions) != len(questions)
        ):
            cache.evaluations[judge or ""] = ev = EvaluationStage(done_mtime_ns=eval_stamp, rubrics_hash=self.rules, questions=[
                Evaluation(score=read_score(evals_dir / f"{i}.json", q.eval_rules),
                           requests=count_archives(logs / str(i)))
                for i, q in enumerate(questions)
            ])
            self.changed.add(directory)

        inference = dict(enumerate(inf.questions)) if answer_stamp is not None else {}
        evaluation = dict(enumerate(ev.questions)) if eval_stamp is not None else {}
        answers = {i for i, item in inference.items() if item.has_answer}
        scores = {i: item.score for i, item in evaluation.items() if item.score is not None}
        # A visible cell can have live logs from the other, unfinished stage.
        for i in answers | scores.keys():
            if i not in inference:
                inference[i] = Answer(has_answer=False, has_log=local_file(answers_dir / f"{i}/infer.log"),
                                      requests=count_archives(requests / "infer" / str(i)))
            if i not in evaluation:
                evaluation[i] = Evaluation(score=None, requests=count_archives(logs / str(i)))

        owners = index_runs(directory)
        indexes = [self.index(owner) for owner in owners]
        return Run(
            directory=directory, judge_preset=judge,
            index_done=bool(indexes) and all(done for done, _, _ in indexes),
            index_requests=sum(count for _, count, _ in indexes),
            index_has_log=any(has_log for _, _, has_log in indexes),
            answers_done=answer_stamp is not None,
            evals_done=eval_stamp is not None,
            index_timing=pipeline_timing(owners, self.presets),
            answers=answers, scores=scores, mean=mean_score(scores.values(), len(self.rubric_questions)),
            inference=inference, evaluation=evaluation,
        )


def judge_folders(directory: Path) -> list[str | None]:
    """Include in-progress evaluations with logs and runs without verdicts."""
    roots = (directory / "evals", directory / "requests/evaluate")
    folders = {
        child.name for root in roots if root.resolve() == root and root.is_dir()
        for child in root.iterdir()
        if child.name in JUDGE_PRESETS and not child.is_symlink() and child.is_dir()
    }
    variants = [name for name in JUDGE_PRESETS if name in folders and name != DEFAULT_JUDGE]
    if DEFAULT_JUDGE in folders:
        return [DEFAULT_JUDGE, *variants]
    if not variants or local_file(directory / "evals/.done"):
        return [None, *variants]
    return variants


def load_run(directory: Path, dataset: RAGDataset) -> Run:
    current = Scan(dataset)
    run = current.load(directory, judge_folders(directory)[0])
    current.save()
    return run


def load_dataset(name: str, dataset_root: Path = PROJECT_ROOT / "datasets") -> RAGDataset:
    if not name or Path(name).name != name or name == "..":
        raise ValueError(f"Expected a dataset name, got {name!r}")
    return RAGDataset.load_from_dir(dataset_root / name, load_texts=False)


def discover(
    name: str, *, dataset_root: Path = PROJECT_ROOT / "datasets", generated: Path = PROJECT_ROOT / "generated",
) -> Results:
    return scan(name, load_dataset(name, dataset_root), generated)


def scan(name: str, dataset: RAGDataset, generated: Path) -> Results:
    root = generated.resolve() / name
    runs = {}
    current = Scan(dataset)
    if root.is_symlink():
        raise ValueError(f"Unexpected dataset symlink: {root}")

    def directories(parent: Path):
        return sorted(p for p in parent.iterdir()
                      if not p.name.startswith(".") and not p.is_symlink() and p.is_dir())

    def has_artifacts(directory: Path) -> bool:
        return any((directory / item).exists() for item in (
            "use_index.txt", "index", "answers", "evals", "index.log", "index_timing.json", "requests",
        ))

    def add_runs(directory: Path) -> None:
        base = str(directory.relative_to(root))
        for judge in judge_folders(directory):
            # @ is excluded from config and preset names.
            key = base if judge in (None, DEFAULT_JUDGE) else f"{base}@{judge}"
            runs[key] = current.load(directory, judge)

    if root.is_dir():
        folders = directories(root)
        # Keep flat archives readable, without scanning inside their index or answers.
        legacy = [p for p in folders if has_artifacts(p)]
        order = {preset: i for i, preset in enumerate(MODEL_PRESETS)}
        current.presets = sorted((p for p in folders if p not in legacy),
                                 key=lambda p: order.get(p.name, len(order)))
        for preset in current.presets:
            for directory in directories(preset):
                if has_artifacts(directory):
                    add_runs(directory)
        for directory in legacy:
            add_runs(directory)
    current.save()
    return Results(name, dataset, runs, current.rubric_questions)
