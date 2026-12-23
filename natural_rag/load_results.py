"""Load saved answers and rubric verdicts into Natural RAG data models."""

import json
from pathlib import Path

from pydantic import BaseModel, JsonValue

from natural_rag.datasets.data import RAGAnswerAndEvals, RubricsEvaluated
from natural_rag.datasets.dataset import RAGDataset


class SavedAnswer(BaseModel):
    answer: str
    extra: JsonValue = None
    started_at: str | None = None
    finished_at: str | None = None
    answer_ready_at: str | None = None
    first_token_at: str | None = None

    @property
    def is_empty_completion(self) -> bool:
        return isinstance(self.extra, dict) and self.extra.get("empty_completion") in ("length", "stop")

    @property
    def is_failed_answer(self) -> bool:
        error = self.extra.get("answer_error") if isinstance(self.extra, dict) else None
        return isinstance(error, dict) and type(error.get("status")) is int and 500 <= error["status"] < 600


def load_answer(answers_dir: Path, index: int) -> SavedAnswer | None:
    try:
        data = (answers_dir / f"{index}.json").read_bytes()
    except FileNotFoundError:
        return None
    saved = SavedAnswer.model_validate_json(data, strict=True)
    saved.answer = saved.answer.strip()
    return saved


def load_eval_results(
    evals_dir: Path, answers_dir: Path, dataset: RAGDataset, *, allow_missing: bool = False,
) -> dict[int, RAGAnswerAndEvals]:
    results = {}
    eval_class = dataset.eval_class
    for index, question in enumerate(dataset.questions):
        rules = question.eval_rules
        if not rules or not rules.rubrics:
            continue
        path = evals_dir / f"{index}.json"
        if allow_missing and not path.is_file():
            continue
        data = path.read_bytes()
        payload = json.loads(data)
        if isinstance(payload, dict) and "rubrics" in payload and "answer" not in payload:
            saved = load_answer(answers_dir, index)
            if saved is None:
                raise ValueError(f"Missing answer for question {index}")
            entry = eval_class(
                answer=saved.answer, rubric_evals=RubricsEvaluated.model_validate(payload, strict=True),
            )
        else:
            entry = eval_class.model_validate_json(data, strict=True)
        if entry.rubric_evals is None or entry.rubric_evals.rubrics.keys() != rules.rubrics.keys():
            raise ValueError(f"Rubric IDs for question {index} do not match the dataset")
        results[index] = entry
    return results
