from collections.abc import Iterable
from dataclasses import dataclass

from natural_rag.data import LLMJudgeEvalRubrics, RubricsEvaluated


@dataclass(frozen=True)
class Score:
    actual: int
    maximum: int


def calculate_score(rules: LLMJudgeEvalRubrics, verdict: RubricsEvaluated) -> Score:
    return Score(
        actual=sum(rule.score for key, rule in rules.rubrics.items() if verdict.rubrics[key].decision),
        maximum=sum(rule.score for rule in rules.rubrics.values() if rule.score > 0),
    )


def mean_score(scores: Iterable[Score]) -> float | None:
    ratios = [score.actual / score.maximum for score in scores if score.maximum > 0]
    return sum(ratios) / len(ratios) if ratios else None
