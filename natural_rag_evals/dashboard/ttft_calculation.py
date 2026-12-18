"""End-to-end TTFT from the last recorded inference request per question."""

import json
import logging
import math
import zlib
from collections.abc import Iterable
from pathlib import Path
from threading import Lock

from natural_rag_evals.dashboard.discovery import local_file
from natural_rag_evals.dashboard.logs import archives, read_record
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


def _measure(run: Path, index: int, answer: SavedAnswer, cache: dict) -> float | None:
    files = archives(run / "requests" / "infer" / str(index))
    if not files or not answer.started_at:
        return None
    last = files[-1]
    try:
        stat = last.stat()
    except OSError:
        return None
    source = [answer.started_at, answer.answer_ready_at, answer.finished_at,
              last.name, stat.st_mtime_ns, stat.st_size]
    key = str(index)
    entry = cache.get(key)
    if isinstance(entry, dict) and entry.get("source") == source:
        value = entry.get("ttft_ms")
        if value is None or (type(value) in (float, int) and 0 <= value < math.inf):
            return value

    try:
        record = read_record(last)
    except (OSError, EOFError, ValueError, zlib.error) as exc:
        logging.warning("Cannot read %s: %s", last, exc)
        return None
    stamp = record
    for field in ("response", "body", "metrics", "first_token_at"):
        stamp = stamp.get(field) if isinstance(stamp, dict) else None
    value = elapsed_ms(answer.started_at, stamp)
    for end in (answer.answer_ready_at, answer.finished_at):
        limit = elapsed_ms(answer.started_at, end)
        if value is not None and limit is not None and value > limit:
            value = None
    cache[key] = {"source": source, "ttft_ms": value}
    return value


def ttft_batch(run: Path, answers: Iterable[tuple[int, SavedAnswer]]) -> dict[int, float | None]:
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


def ttft_ms(run: Path, index: int, answer: SavedAnswer) -> float | None:
    return ttft_batch(run, [(index, answer)])[index]
