from collections.abc import Iterable
from dataclasses import dataclass

from natural_rag.datasets.data import LLMJudgeEvalRubrics, RubricsEvaluated


@dataclass(frozen=True)
class Score:
    actual: int
    maximum: int


def calculate_score(rules: LLMJudgeEvalRubrics, verdict: RubricsEvaluated) -> Score:
    return Score(
        actual=max(0, sum(rule.score for key, rule in rules.rubrics.items() if verdict.rubrics[key].decision)),
        maximum=sum(rule.score for rule in rules.rubrics.values() if rule.score > 0),
    )


def mean_score(scores: Iterable[Score], question_count: int) -> float | None:
    ratios = [score.actual / score.maximum for score in scores if score.maximum > 0]
    return sum(ratios) / len(ratios) if ratios and len(ratios) == question_count else None
