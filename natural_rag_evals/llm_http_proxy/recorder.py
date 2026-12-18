"""Bounded background compression and atomic publication of completed exchanges."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import logging
from pathlib import Path
from threading import BoundedSemaphore, Condition
from uuid import uuid4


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
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.directory = None
        self.sequences: dict[Path, int] = {}
        self.recording_evaluations = False
        self.active = 0
        self.condition = Condition()
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.slots = BoundedSemaphore(16)
        self.failed = False

    def switch(self, relative: str | None):
        directory = None
        if relative is not None:
            if not isinstance(relative, str) or Path(relative).is_absolute():
                raise ValueError("expected relative directory")
            directory = (self.root / relative).resolve()
            if self.root not in directory.parents:
                raise ValueError("invalid log directory")
            directory.mkdir(parents=True, exist_ok=True)
        with self.condition:
            self.condition.wait_for(lambda: self.active == 0)
            if self.failed:
                raise OSError("request logging failed, see proxy log")
            self.directory = directory
            self.sequences.clear()
            self.recording_evaluations = relative == "evaluate"

    def begin(self, record, judge_question: str | None = None):
        with self.condition:
            directory = self.directory
            if directory is None:
                return None
            if self.recording_evaluations:
                if not judge_question or not judge_question.isascii() or not judge_question.isdecimal():
                    return None
                directory = directory / judge_question / "raw"
            sequence = self.sequences.get(directory, 0) + 1
            self.sequences[directory] = sequence
            self.active += 1
            record.update(sequence=sequence, request_id=str(uuid4()))
            return directory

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
            with self.condition:
                self.active -= 1
                self.condition.notify_all()
