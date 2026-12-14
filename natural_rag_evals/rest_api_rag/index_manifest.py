"""Shared manifest and disk state operations for engine indexes."""

from collections.abc import Iterable, Mapping
from hashlib import file_digest
import os
from pathlib import Path
import re
from typing import Any, Literal
from uuid import uuid4

from natural_rag_evals.rest_api_rag.protocol import fingerprint, json_bytes
from natural_rag_evals.rest_api_rag.server import APIError


PUBLIC_FIELDS = ("index_id", "engine_version", "params", "corpus_fingerprint")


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


def ensure_index_empty(index_dir: Path, *, has_index: bool) -> None:
    if has_index or any(index_dir.iterdir()):
        raise APIError(409, "index directory already contains data")


def index_health(
    engine: str, manifest: Mapping[str, Any] | None, staging_path: Path, *, display_name: str,
) -> dict[str, Any]:
    if manifest is None:
        if staging_path.exists():
            raise APIError(409, f"{display_name} index build is incomplete")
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
