"""Per-run dashboard data. Only completed stages are persisted."""

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, NonNegativeInt

from natural_rag.dataset import RAGDataset
from natural_rag_evals.dashboard.scores import Score
from natural_rag_evals.utils import atomic_write


def local_file(path: Path) -> bool:
    return path.resolve() == path and path.is_file()


def revision(marker: Path) -> int | None:
    try:
        return marker.stat().st_mtime_ns if local_file(marker) else None
    except FileNotFoundError:
        return None


def rubrics_hash(dataset: RAGDataset) -> str:
    rules = [q.eval_rules.model_dump(mode="json") if q.eval_rules else None for q in dataset.questions]
    return hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()


def count_archives(directory: Path) -> int:
    raw = directory / "raw"
    if raw.resolve() != raw:
        return 0
    try:
        with os.scandir(raw) as files:
            return sum(f.name.endswith(".json.gz") and f.is_file(follow_symlinks=False) for f in files)
    except (FileNotFoundError, NotADirectoryError):
        return 0


class Index(BaseModel):
    done_mtime_ns: int
    requests: NonNegativeInt
    has_log: bool
    sources: list[str]


class Answer(BaseModel):
    has_answer: bool
    has_log: bool
    requests: NonNegativeInt


class Evaluation(BaseModel):
    score: Score | None
    requests: NonNegativeInt


class InferenceStage(BaseModel):
    done_mtime_ns: int
    questions: list[Answer]


class EvaluationStage(BaseModel):
    done_mtime_ns: int
    rubrics_hash: str
    questions: list[Evaluation]


class SummaryCache(BaseModel):
    version: Literal[2]
    index: Index | None = None
    inference: InferenceStage | None = None
    evaluation: EvaluationStage | None = None

    @classmethod
    def load(cls, run: Path) -> "SummaryCache":
        path = run / "dashboard_summary.json"
        try:
            if local_file(path):
                return cls.model_validate_json(path.read_bytes(), strict=True)
        except (OSError, ValueError) as exc:
            logging.warning("Cannot read %s: %s", path, exc)
        return cls(version=2)

    def save(self, run: Path) -> None:
        path = run / "dashboard_summary.json"
        if path.is_symlink():
            return
        try:
            atomic_write(path, self.model_dump_json() + "\n")
        except OSError as exc:
            logging.warning("Cannot write %s: %s", path, exc)
