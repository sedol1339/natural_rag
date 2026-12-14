"""Per-document indexing timings for Wikontic HTTP builds."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator


class DocumentTimings:
    """Collect per-document timing rows for a single HTTP build."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def record_skipped(self) -> None:
        # HTTP builds always start from an empty index.
        pass

    @contextmanager
    def measure(self, doc_id: str, chars: int) -> Iterator[None]:
        started = time.perf_counter()
        ok = False
        try:
            yield
            ok = True
        finally:
            self.rows.append({
                "doc_id": doc_id,
                "chars": chars,
                "seconds": time.perf_counter() - started,
                "ok": ok,
            })
