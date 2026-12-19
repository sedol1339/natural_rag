"""TTFT and token usage from the last recorded inference request per question."""

import json
import logging
import math
import zlib
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

from natural_rag_evals.dashboard.discovery import local_file
from natural_rag_evals.dashboard.logs import archives, read_record, token_usage
from natural_rag_evals.dashboard.timings import elapsed_ms
from natural_rag_evals.load_results import SavedAnswer
from natural_rag_evals.utils import atomic_write

_cache_lock = Lock()


def _load_cache(path: Path) -> dict:
    if local_file(path):
        try:
            data = json.loads(path.read_bytes())
            if isinstance(data, dict):
                return data
        except (OSError, ValueError) as exc:
            logging.warning("Cannot read %s: %s", path, exc)
    return {}


@dataclass(frozen=True)
class FinalRequestMetrics:
    ttft_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


def _measure(run: Path, index: int, answer: SavedAnswer, cache: dict) -> FinalRequestMetrics:
    files = archives(run / "requests" / "infer" / str(index))
    if not files:
        return FinalRequestMetrics()
    last = files[-1]
    try:
        stat = last.stat()
    except OSError:
        return FinalRequestMetrics()
    source = [answer.started_at, answer.answer_ready_at, answer.finished_at,
              last.name, stat.st_mtime_ns, stat.st_size]
    key = str(index)
    entry = cache.get(key)
    if isinstance(entry, dict) and entry.get("source") == source:
        value = entry.get("ttft_ms")
        if value is None or (type(value) in (float, int) and 0 <= value < math.inf):
            # Entries written before token usage was added need one fresh read.
            usage = [entry.get(key) for key in ("input_tokens", "output_tokens")]
            if all(key in entry for key in ("input_tokens", "output_tokens")) and all(
                count is None or (type(count) is int and count >= 0) for count in usage
            ):
                return FinalRequestMetrics(value, *usage)

    try:
        record = read_record(last)
    except (OSError, EOFError, ValueError, zlib.error) as exc:
        logging.warning("Cannot read %s: %s", last, exc)
        return FinalRequestMetrics()
    stamp = None if record.get("cache_hit") else record
    for field in ("response", "body", "metrics", "first_token_at"):
        stamp = stamp.get(field) if isinstance(stamp, dict) else None
    value = elapsed_ms(answer.started_at, stamp)
    for end in (answer.answer_ready_at, answer.finished_at):
        limit = elapsed_ms(answer.started_at, end)
        if value is not None and limit is not None and value > limit:
            value = None
    metrics = FinalRequestMetrics(value, **token_usage(record))
    cache[key] = {"source": source, **asdict(metrics)}
    return metrics


def _measure_batch(
    run: Path, answers: Iterable[tuple[int, SavedAnswer]],
) -> dict[int, FinalRequestMetrics]:
    """Validate cached entries and write any changes once per run."""
    path = run / "infer_ttft.json"
    with _cache_lock:
        previous = _load_cache(path)
        cache = previous.copy()
        values = {index: _measure(run, index, answer, cache) for index, answer in answers}
        if cache != previous:
            try:
                atomic_write(path, json.dumps(cache, indent=2, allow_nan=False) + "\n")
            except (OSError, ValueError) as exc:
                logging.warning("Cannot write %s: %s", path, exc)
        return values


def ttft_batch(run: Path, answers: Iterable[tuple[int, SavedAnswer]]) -> dict[int, float | None]:
    return {index: metrics.ttft_ms for index, metrics in _measure_batch(run, answers).items()}


def final_request_metrics(run: Path, index: int, answer: SavedAnswer) -> FinalRequestMetrics:
    return _measure_batch(run, [(index, answer)])[index]


def ttft_ms(run: Path, index: int, answer: SavedAnswer) -> float | None:
    return final_request_metrics(run, index, answer).ttft_ms
