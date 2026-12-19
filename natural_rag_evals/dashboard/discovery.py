"""Read a single dataset and its runs, keeping stage completion independent."""

import json
from dataclasses import dataclass
from pathlib import Path

from natural_rag.data import RubricsEvaluated
from natural_rag.dataset import RAGDataset
from natural_rag_evals.dashboard.scores import Score, calculate_score, mean_score
from natural_rag_evals.dashboard.timings import IndexTiming, load_index_timing


# Editable installs use the checkout. Wheels contain the UI but no datasets.
_CHECKOUT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = _CHECKOUT if (_CHECKOUT / "pyproject.toml").is_file() else Path.cwd()


def local_file(path: Path) -> bool:
    return path.resolve() == path and path.is_file()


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


@dataclass(frozen=True)
class Results:
    name: str
    dataset: RAGDataset
    runs: dict[str, Run]

    @property
    def question_indices(self) -> list[int]:
        return sorted({i for run in self.runs.values() for i in run.answers | run.scores.keys()})


def load_run(directory: Path, dataset: RAGDataset) -> Run:
    answers_dir = directory / "answers"
    evals_dir = directory / "evals"
    answers_done = local_file(answers_dir / ".done")
    evals_done = local_file(evals_dir / ".done")
    answers = set()
    scores = {}
    for index, question in enumerate(dataset.questions):
        if answers_done and local_file(answers_dir / f"{index}.json"):
            answers.add(index)
        rules = question.eval_rules
        path = evals_dir / f"{index}.json"
        if not evals_done or not rules or not rules.rubrics or not local_file(path):
            continue
        payload = json.loads(path.read_bytes())
        if not isinstance(payload, dict):
            raise ValueError(f"Expected a JSON object in {path}")
        verdict = RubricsEvaluated.model_validate(payload.get("rubric_evals", payload), strict=True)
        if verdict.rubrics.keys() != rules.rubrics.keys():
            raise ValueError(f"Rubric IDs in {path} do not match the dataset")
        scores[index] = calculate_score(rules, verdict)
    timing_path = index_artifact(directory, "index_timing.json")
    return Run(
        directory=directory,
        index_done=local_file(index_artifact(directory, "index/.done")),
        answers_done=answers_done,
        evals_done=evals_done,
        index_timing=load_index_timing(timing_path.parent) if local_file(timing_path) else IndexTiming(),
        answers=answers,
        scores=scores,
        mean=mean_score(scores.values()),
    )


def discover(
    name: str, *, dataset_root: Path = PROJECT_ROOT / "datasets", generated: Path = PROJECT_ROOT / "generated",
) -> Results:
    if not name or Path(name).name != name or name == "..":
        raise ValueError(f"Expected a dataset name, got {name!r}")
    dataset = RAGDataset.load_from_dir(dataset_root / name, load_texts=False)
    return scan(name, dataset, generated)


def scan(name: str, dataset: RAGDataset, generated: Path) -> Results:
    root = generated.resolve() / name
    runs = {}
    if root.is_symlink():
        raise ValueError(f"Unexpected dataset symlink: {root}")
    if root.is_dir():
        for directory in sorted(root.iterdir()):
            if directory.is_symlink() or not directory.is_dir():
                continue
            if any((directory / item).exists() for item in (
                "index", "answers", "evals", "index.log", "index_timing.json", "requests",
            )):
                runs[directory.name] = load_run(directory, dataset)
    return Results(name, dataset, runs)
