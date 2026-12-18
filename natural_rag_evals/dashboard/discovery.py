"""Read a single dataset and its runs, keeping stage completion independent."""

from dataclasses import dataclass
from pathlib import Path

from natural_rag.benchmarks import DATASET_ROOT
from natural_rag.data import RAGAnswerAndEvals
from natural_rag.dataset import RAGDataset
from natural_rag_evals.dashboard.scores import Score, calculate_score, mean_score
from natural_rag_evals.dashboard.timings import (
    IndexTiming, InferenceTiming, inference_timing, load_index_timing,
)
from natural_rag_evals.load_results import SavedAnswer, load_answer, load_eval_results


@dataclass(frozen=True)
class Run:
    directory: Path
    index_done: bool
    answers_done: bool
    evals_done: bool
    index_timing: IndexTiming
    answers: dict[int, SavedAnswer]
    timings: dict[int, InferenceTiming]
    evaluations: dict[int, RAGAnswerAndEvals]
    scores: dict[int, Score]
    mean: float | None


@dataclass(frozen=True)
class Results:
    name: str
    dataset: RAGDataset
    runs: dict[str, Run]

    @property
    def question_indices(self) -> list[int]:
        return sorted({i for run in self.runs.values() for i in run.answers.keys() | run.evaluations.keys()})


def load_run(directory: Path, dataset: RAGDataset) -> Run:
    answers_dir = directory / "answers"
    evals_dir = directory / "evals"
    # Reject redirected inputs before the shared loaders can read another run.
    for path in (answers_dir, evals_dir, directory / "index_timing.json"):
        if path.is_symlink():
            raise ValueError(f"Unexpected result symlink: {path}")
    for stage in (answers_dir, evals_dir):
        for path in stage.glob("*.json"):
            if path.is_symlink():
                raise ValueError(f"Unexpected result symlink: {path}")
    answers_done = (answers_dir / ".done").is_file()
    evals_done = (evals_dir / ".done").is_file()
    answers = {}
    if answers_done:
        for index in range(len(dataset.questions)):
            answer = load_answer(answers_dir, index)
            if answer is not None:
                answers[index] = answer
    evaluations = load_eval_results(evals_dir, answers_dir, dataset, allow_missing=True) if evals_done else {}
    scores = {}
    for index, entry in evaluations.items():
        rules = dataset.questions[index].eval_rules
        if rules and entry.rubric_evals:
            scores[index] = calculate_score(rules, entry.rubric_evals)
    return Run(
        directory=directory,
        index_done=(directory / "index" / ".done").is_file(),
        answers_done=answers_done,
        evals_done=evals_done,
        index_timing=load_index_timing(directory),
        answers=answers,
        timings={i: inference_timing(answer) for i, answer in answers.items()},
        evaluations=evaluations,
        scores=scores,
        mean=mean_score(scores.values()),
    )


def discover(
    name: str, *, dataset_root: Path = DATASET_ROOT, generated: Path = DATASET_ROOT.parent / "generated",
) -> Results:
    if not name or Path(name).name != name or name == "..":
        raise ValueError(f"Expected a dataset name, got {name!r}")
    dataset = RAGDataset.load_from_dir(dataset_root / name, load_texts=False)
    root = generated / name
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
