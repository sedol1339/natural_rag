import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from natural_rag_evals.load_results import SavedAnswer


def elapsed_ms(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    try:
        begin = datetime.fromisoformat(start)
        finish = datetime.fromisoformat(end)
    except (TypeError, ValueError):
        return None
    if begin.tzinfo is None or finish.tzinfo is None or finish < begin:
        return None
    return (finish - begin).total_seconds() * 1000


@dataclass(frozen=True)
class IndexTiming:
    status: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    duration_ms: float | None = None


def load_index_timing(run: Path) -> IndexTiming:
    path = run / "index_timing.json"
    try:
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict):
            raise ValueError("expected an object")
    except FileNotFoundError:
        return IndexTiming()
    except (OSError, ValueError) as exc:
        logging.warning("Cannot read %s: %s", path, exc)
        return IndexTiming()
    start, end = data.get("started_at"), data.get("finished_at")
    return IndexTiming(data.get("status"), start, end, elapsed_ms(start, end))


@dataclass(frozen=True)
class InferenceTiming:
    duration_ms: float | None
    answer_ready_offset_ms: float | None
    first_token_offset_ms: float | None


def inference_timing(answer: SavedAnswer) -> InferenceTiming:
    # Legacy files used first_token_at for the complete answer.
    legacy = "answer_ready_at" not in answer.model_fields_set
    ready = answer.first_token_at if legacy else answer.answer_ready_at
    duration = elapsed_ms(answer.started_at, answer.finished_at)
    offset = None if legacy else elapsed_ms(answer.started_at, answer.first_token_at)
    ready_offset = elapsed_ms(answer.started_at, ready)
    if offset is not None and any(offset > end for end in (duration, ready_offset) if end is not None):
        offset = None
    return InferenceTiming(duration, ready_offset, offset)
