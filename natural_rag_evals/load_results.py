"""Load saved answers and rubric verdicts into Natural RAG data models."""

from pathlib import Path

from pydantic import BaseModel, JsonValue

from natural_rag.data import RAGAnswerAndEvals, RubricsEvaluated
from natural_rag.dataset import RAGDataset


class SavedAnswer(BaseModel):
    answer: str
    extra: JsonValue = None

    @property
    def is_empty_completion(self) -> bool:
        return isinstance(self.extra, dict) and self.extra.get("empty_completion") in ("length", "stop")


def load_answer(answers_dir: Path, index: int) -> SavedAnswer | None:
    try:
        data = (answers_dir / f"{index}.json").read_bytes()
    except FileNotFoundError:
        return None
    saved = SavedAnswer.model_validate_json(data, strict=True)
    saved.answer = saved.answer.strip()
    return saved


def load_eval_results(
    evals_dir: Path, answers_dir: Path, dataset: RAGDataset,
) -> dict[int, RAGAnswerAndEvals]:
    results = {}
    for index, question in enumerate(dataset.questions):
        rules = question.eval_rules
        if not rules or not rules.rubrics:
            continue
        saved = load_answer(answers_dir, index)
        if saved is None:
            raise ValueError(f"Missing answer for question {index}")
        data = (evals_dir / f"{index}.json").read_bytes()
        evaluated = RubricsEvaluated.model_validate_json(data, strict=True)
        if evaluated.rubrics.keys() != rules.rubrics.keys():
            raise ValueError(f"Rubric IDs for question {index} do not match the dataset")
        results[index] = RAGAnswerAndEvals(answer=saved.answer, rubric_evals=evaluated)
    return results
