"""Endpoint URL validation and atomic text writes."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from natural_rag_evals.rest_api_rag.client import assert_http_url as assert_http_url


@contextmanager
def lock_output(path: Path):
    with path.open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Cannot lock output {path}: {exc}") from exc
        yield


def atomic_write(path: Path, text: str) -> None:
    with NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as file:
        staging = Path(file.name)
        try:
            file.write(text)
            file.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
