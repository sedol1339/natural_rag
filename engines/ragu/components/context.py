from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from components.ragu_pipelines import RAGUPipeline


def context_payload(pipeline: RAGUPipeline, context: Any, seconds: float | None) -> dict[str, Any]:
    """Serialize the context an answer was generated from, as the answer prompt saw it.

    The text is passed through the engine's own truncation, so ``context_tokens``
    is the size of what the answering LLM actually read.
    """
    text = str(context) if context is not None else ""
    truncation = getattr(pipeline.search_engine, "truncation", None) or getattr(
        getattr(pipeline, "graph_engine", None), "truncation", None
    )
    tokens: int | None = None
    if truncation is not None and text:
        text = truncation(text)
        encoder = getattr(truncation, "encoder", None)
        tokens = len(encoder.encode(text)) if encoder is not None else None
    metrics = getattr(context, "metrics", None)
    payload = {
        "context": [text] if text else [],
        "context_tokens": tokens,
        "answer_seconds": seconds,
        "metrics": json.loads(json.dumps(metrics, default=str)) if metrics else None,
    }
    raw_answer = getattr(pipeline, "last_raw_answer", None)
    if raw_answer is not None:
        payload["raw_answer"] = raw_answer
    if pipeline.last_search_query is not None:
        payload["search_query"] = pipeline.last_search_query
    return payload


def write_context(path: Path, pipeline: RAGUPipeline, context: Any, seconds: float | None) -> None:
    path.write_text(json.dumps(context_payload(pipeline, context, seconds), ensure_ascii=False), encoding="utf-8")
