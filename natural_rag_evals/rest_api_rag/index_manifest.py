"""Shared manifest and disk state operations for engine indexes."""

from collections.abc import Iterable, Mapping
from hashlib import file_digest
import os
from pathlib import Path
import re
import shutil
from typing import Any, Literal
from uuid import uuid4

from natural_rag_evals.rest_api_rag.protocol import fingerprint, json_bytes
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


def validate_manifest_identifiers(manifest: Mapping[str, Any]) -> None:
    for field, size in (("index_id", 32), ("corpus_fingerprint", 64)):
        value = manifest.get(field)
        if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{size}}}", value):
            raise ValueError(f"invalid index manifest field: {field}")


def validate_manifest_document_ids(
    ids: object, *, error: str = "invalid index manifest document IDs",
) -> None:
    if (
        not isinstance(ids, list) or not ids
        or any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(error)


def index_file_checksums(
    storage_dir: Path, names: Iterable[str], *, invalid_file: str, reject_symlinks: bool = False,
) -> dict[str, str]:
    checksums = {}
    for name in names:
        path = storage_dir / name
        if (reject_symlinks and path.is_symlink()) or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"{invalid_file}: {name}")
        with path.open("rb") as file:
            checksums[name] = file_digest(file, "sha256").hexdigest()
    return checksums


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
