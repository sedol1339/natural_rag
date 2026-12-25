"""Shared manifest and disk state operations for engine indexes."""

from collections.abc import Mapping
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
from typing import Any, Literal
from uuid import uuid4

from natural_rag.rest_api_rag.protocol import fingerprint, json_bytes
PUBLIC_FIELDS = ("index_id", "engine_version", "params", "corpus_fingerprint")
INDEX_DONE = ".done"
INDEX_RESETTING = ".resetting"


def create_manifest(
    engine_version: str, params: dict[str, Any], documents: list[dict[str, Any]],
    **extra_fields: Any,
) -> dict[str, Any]:
    return {
        "index_id": uuid4().hex,
        "engine_version": engine_version,
        "params": params,
        "corpus_fingerprint": fingerprint(documents),
        **extra_fields,
    }


@contextmanager
def lock_index_dir(index_dir: Path):
    """Hold an exclusive, nonblocking directory lock across index rebuilds."""
    import fcntl

    index_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def reset_index_dir(index_dir: Path, *, preserve: tuple[str, ...] = ()) -> None:
    if Path.cwd().is_relative_to(index_dir.resolve()):
        raise ValueError("the index must be in a dedicated directory")
    resetting = index_dir / INDEX_RESETTING
    if not resetting.exists():
        resetting.touch(exist_ok=False)
    (index_dir / INDEX_DONE).unlink(missing_ok=True)
    for path in index_dir.iterdir():
        if path == resetting or path.name in preserve:
            continue
        if not path.is_symlink() and path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    resetting.unlink()


def can_open_index(index_path: Path, staging_path: Path) -> bool:
    return index_path.exists() and not (
        staging_path.exists() or (index_path.parent / INDEX_RESETTING).exists()
    )


def index_health(engine: str, manifest: Mapping[str, Any] | None) -> dict[str, Any]:
    if manifest is None:
        return {"engine": engine, "state": "empty"}
    return {
        "engine": engine,
        "state": "ready",
        **{name: manifest[name] for name in PUBLIC_FIELDS},
    }


def write_staging_json(
    path: Path, value: Any, *, mode: Literal["wb", "xb"] = "wb", sync: bool = True,
) -> None:
    """Write the staging file and leave it in place until the engine publishes it."""
    with path.open(mode) as file:
        file.write(json_bytes(value))
        if sync:
            file.flush()
            os.fsync(file.fileno())
