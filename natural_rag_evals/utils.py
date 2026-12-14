"""Endpoint URL validation and atomic text writes."""
from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

from natural_rag_evals.rest_api_rag.client import assert_http_url as assert_http_url


def atomic_write(path: Path, text: str) -> None:
    with NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as file:
        staging = Path(file.name)
        try:
            file.write(text)
            file.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
