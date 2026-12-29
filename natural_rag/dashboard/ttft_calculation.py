"""TTFT and token usage from the last recorded inference request per question."""

import json
import logging
import math
import zlib
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

from natural_rag.dashboard.logs import archives, read_record, token_usage
from natural_rag.dashboard.summary_cache import local_file, revision
from natural_rag.dashboard.timings import elapsed_ms
from natural_rag.load_results import SavedAnswer
from natural_rag.utils import atomic_write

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


def _cached_metrics(entry: object) -> FinalRequestMetrics | None:
    if not isinstance(entry, dict) or "source" not in entry or "ttft_ms" not in entry:
        return None
    value = entry["ttft_ms"]
    if value is not None and not (type(value) in (float, int) and 0 <= value < math.inf):
        return None
    # Entries written before token usage was added need one fresh read.
    for key in ("input_tokens", "output_tokens"):
        count = entry.get(key)
        if key not in entry or (count is not None and (type(count) is not int or count < 0)):
            return None
    return FinalRequestMetrics(value, entry["input_tokens"], entry["output_tokens"])


def record_metrics(record: dict, answer: SavedAnswer) -> FinalRequestMetrics:
    """Measure TTFT and token usage from an answer's final proxy request."""
    stamp = None if record.get("cache_hit") else record
    for field in ("response", "body", "metrics", "first_token_at"):
        stamp = stamp.get(field) if isinstance(stamp, dict) else None
    value = elapsed_ms(answer.started_at, stamp)
    for end in (answer.answer_ready_at, answer.finished_at):
        limit = elapsed_ms(answer.started_at, end)
        if value is not None and limit is not None and value > limit:
            value = None
    return FinalRequestMetrics(value, **token_usage(record))


def _measure(run: Path, index: int, answer: SavedAnswer, cache: dict) -> FinalRequestMetrics:
    key = str(index)
    entry = cache.pop(key, None)  # A failed read must not leave a stale value.
    files = archives(run / "requests" / "infer" / key)
    if not files:
        metrics = FinalRequestMetrics()
        cache[key] = {"source": None, **asdict(metrics)}
        return metrics
    last = files[-1]
    try:
        stat = last.stat()
    except OSError:
        return FinalRequestMetrics()
    source = [answer.started_at, answer.answer_ready_at, answer.finished_at,
              last.name, stat.st_mtime_ns, stat.st_size]
    cached = _cached_metrics(entry)
    if cached is not None and entry["source"] == source:
        cache[key] = entry
        return cached

    try:
        record = read_record(last)
    except (OSError, EOFError, ValueError, zlib.error) as exc:
        logging.warning("Cannot read %s: %s", last, exc)
        return FinalRequestMetrics()
    metrics = record_metrics(record, answer)
    cache[key] = {"source": source, **asdict(metrics)}
    return metrics


def _measure_batch(
    run: Path, answers: Iterable[tuple[int, SavedAnswer]], *, indices: set[int] | None = None,
) -> dict[int, FinalRequestMetrics]:
    """Only a complete Timings request may certify the whole run."""
    path = run / "infer_ttft.json"
    with _cache_lock:
        marker = run / "answers/.done"
        stamp = revision(marker) if indices is not None else None
        if indices is not None and stamp is None:
            return {}
        previous = _load_cache(path)
        if indices is not None:
            batch = {"version": 1, "done_mtime_ns": stamp, "indices": sorted(indices)}
            if previous.get("_batch") == batch:
                values = {}
                for index in batch["indices"]:
                    metrics = _cached_metrics(previous.get(str(index)))
                    if metrics is None:
                        break
                    values[index] = metrics
                else:
                    return values

        cache = previous.copy()
        values = {index: _measure(run, index, answer, cache) for index, answer in answers}
        if indices is not None:
            cache.pop("_batch", None)
            if (values.keys() == indices and all(str(i) in cache for i in indices)
                    and revision(marker) == stamp):
                cache["_batch"] = batch
        elif cache != previous:
            # A card refreshed one question independently of the table.
            cache.pop("_batch", None)
        if cache != previous:
            try:
                atomic_write(path, json.dumps(cache, indent=2, allow_nan=False) + "\n")
            except (OSError, ValueError) as exc:
                logging.warning("Cannot write %s: %s", path, exc)
        return values


def ttft_batch(run: Path, indices: set[int], answers: Iterable[tuple[int, SavedAnswer]]) -> dict[int, float | None]:
    return {index: metrics.ttft_ms for index, metrics in _measure_batch(run, answers, indices=indices).items()}


def final_request_metrics(run: Path, index: int, answer: SavedAnswer) -> FinalRequestMetrics:
    return _measure_batch(run, [(index, answer)])[index]


def ttft_ms(run: Path, index: int, answer: SavedAnswer) -> float | None:
    return final_request_metrics(run, index, answer).ttft_ms
