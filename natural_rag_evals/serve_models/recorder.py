"""Bounded background compression and atomic publication of completed exchanges."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import logging
from pathlib import Path
import re
from threading import BoundedSemaphore, Condition
from uuid import uuid4

from .cache import ResponseCache


HEADER_SEGMENT = re.compile(r"\{header:([A-Za-z0-9!#$%&'*+.^_`|~-]+)\}")
SAFE_SEGMENT = re.compile(r"[A-Za-z0-9_-]+")


def write_record(directory: Path, record: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    filename = f"{record['sequence']:06d}-{record['request_id']}.json.gz"
    temporary = directory / (filename + ".tmp")
    try:
        with gzip.open(temporary, "xt", encoding="utf-8", compresslevel=1) as output:
            json.dump(record, output, ensure_ascii=True, separators=(",", ":"))
        temporary.replace(directory / filename)
    finally:
        temporary.unlink(missing_ok=True)


class Recorder:
    def __init__(self, root: Path | None):
        self.root = root.resolve() if root is not None else None
        self.directory = None
        self.cache = None
        self.sequences: dict[Path, int] = {}
        self.active = 0
        self.condition = Condition()
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.slots = BoundedSemaphore(16)
        self.failed = False

    def resolve(self, parts):
        if self.root is None:
            raise ValueError("log root is not configured")
        directory = self.root.joinpath(*parts).resolve()
        if self.root not in directory.parents:
            raise ValueError("invalid log directory")
        return directory

    def switch(self, relative: str | None, *, cache_index: bool = False, root: str | None = None):
        if not isinstance(cache_index, bool) or (cache_index and relative != "index/raw"):
            raise ValueError("cache_index requires the index/raw log directory")
        directory = None
        if relative is not None:
            if not isinstance(relative, str) or Path(relative).is_absolute():
                raise ValueError("expected relative directory")
            directory = Path(relative).parts
            for part in directory:
                if part == ".." or (("{" in part or "}" in part) and not HEADER_SEGMENT.fullmatch(part)):
                    raise ValueError("invalid log directory component")
        with self.condition:
            self.condition.wait_for(lambda: self.active == 0)
            if root and str(self.root) != root:
                raise ValueError("Прокси обслуживает другой каталог запросов")
            if self.failed:
                raise OSError("request logging failed, see proxy log")
            if directory is not None:
                if self.root is None:
                    raise ValueError("log root is not configured")
                if not any(HEADER_SEGMENT.fullmatch(part) for part in directory):
                    self.resolve(directory).mkdir(parents=True, exist_ok=True)
            cache = ResponseCache(self.resolve(("index-cache.sqlite3",))) if cache_index else None
            self.directory = directory
            self.cache = cache
            self.sequences.clear()

    def set_root(self, root: str):
        if not isinstance(root, str) or not Path(root).is_absolute():
            raise ValueError("expected absolute log root")
        with self.condition:
            self.condition.wait_for(lambda: self.active == 0)
            if self.failed:
                raise OSError("request logging failed, see proxy log")
            self.root = Path(root).resolve()
            self.directory = None
            self.cache = None
            self.sequences.clear()

    def begin(self, record, headers, *, log_request):
        with self.condition:
            cache = self.cache
            if self.directory is None or not log_request:
                if cache is not None:
                    self.active += 1
                return None, cache
            parts = []
            for part in self.directory:
                header = HEADER_SEGMENT.fullmatch(part)
                if header is None:
                    parts.append(part)
                elif SAFE_SEGMENT.fullmatch(value := headers.get(header[1], "")):
                    parts.append(value)
            if not parts:
                return None, None
            directory = self.resolve(parts)
            sequence = self.sequences.get(directory, 0) + 1
            self.sequences[directory] = sequence
            self.active += 1
            record.update(sequence=sequence, request_id=str(uuid4()))
            return directory, cache

    def complete(self):
        with self.condition:
            self.active -= 1
            self.condition.notify_all()

    def submit(self, directory, record):
        self.slots.acquire()
        self.pool.submit(self._save, directory, record)

    def _save(self, directory, record):
        try:
            write_record(directory, record)
        except Exception:
            logging.exception("Cannot save request %s", record["request_id"])
            with self.condition:
                self.failed = True
        finally:
            self.slots.release()
            self.complete()
