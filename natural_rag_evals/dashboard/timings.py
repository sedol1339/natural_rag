import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from natural_rag_evals.load_results import SavedAnswer


def timestamp_ms(stamp: str | None) -> float | None:
    try:
        value = datetime.fromisoformat(stamp)
        return value.timestamp() * 1000 if value.tzinfo is not None else None
    except (TypeError, ValueError, OverflowError, OSError):
        return None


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


def inference_timing(answer: SavedAnswer, first_token_offset_ms: float | None) -> InferenceTiming:
    return InferenceTiming(
        duration_ms=elapsed_ms(answer.started_at, answer.finished_at),
        answer_ready_offset_ms=elapsed_ms(answer.started_at, answer.answer_ready_at),
        first_token_offset_ms=first_token_offset_ms,
    )
