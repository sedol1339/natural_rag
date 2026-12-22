import asyncio
from collections.abc import Iterable
from contextlib import redirect_stdout
import logging
from pathlib import Path
import re
import sys
from typing import Any, Callable, Protocol


LOG = logging.getLogger("nano-graphrag")
GLOBAL_MAP_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "global_map_points",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "points": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "description": {"type": "string"},
                            "score": {"type": "integer", "minimum": 0, "maximum": 100},
                        },
                        "required": ["description", "score"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["points"],
            "additionalProperties": False,
        },
    },
}


class IndexProgress(logging.Filter):
    """Turn NanoGraphRAG's terminal counters into line-oriented server logs."""

    def __init__(self, stream):
        super().__init__()
        self.stream = stream
        self.totals = {}

    def filter(self, record):
        message = record.getMessage()
        if match := re.fullmatch(r"\[New Chunks\] inserting (\d+) chunks", message):
            self.totals["chunks"] = int(match[1])
        elif message.startswith("Each level has communities: "):
            self.totals["communities"] = sum(map(int, re.findall(r": (\d+)", message)))
        return True

    def write(self, text):
        match = re.search(r" Processed (\d+) (chunks|communities)\b", text)
        if match and (total := self.totals.get(match[2], 0)):
            done = int(match[1])
            LOG.info("Indexing progress: %d/%d %s (%d%%)", done, total, match[2], 100 * done // total)
            return len(text)
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()


class Document(Protocol):
    @property
    def text(self) -> str | None: ...


class NanoGraphRAGPipeline:
    def __init__(
        self,
        working_dir: str | Path,
        best_model_func: Callable,
        cheap_model_func: Callable | None = None,
        embedding_func: Callable | None = None,
        embedding_dim: int | None = None,
        max_token_size: int = 8192,
        query_mode: str = "local",
        *,
        loop: asyncio.Runner,
        **graphrag_kwargs,
    ):
        from nano_graphrag import GraphRAG
        from nano_graphrag._utils import wrap_embedding_func_with_attrs

        self.query_mode = query_mode
        self.user_prompt = None
        self._loop = loop

        kwargs: dict[str, Any] = {
            "working_dir": str(working_dir),
            "best_model_func": best_model_func,
        }

        if cheap_model_func is not None:
            kwargs["cheap_model_func"] = cheap_model_func

        if embedding_func is not None:
            if embedding_dim is None:
                raise ValueError(
                    "embedding_dim must be provided when embedding_func is used"
                )

            wrapped_embedding = wrap_embedding_func_with_attrs(
                embedding_dim=embedding_dim,
                max_token_size=max_token_size,
            )(embedding_func)

            kwargs["embedding_func"] = wrapped_embedding

        if query_mode == "naive" and "enable_naive_rag" not in graphrag_kwargs:
            kwargs["enable_naive_rag"] = True

        kwargs.update(graphrag_kwargs)

        self._rag = GraphRAG(**kwargs)

    def build_index(self, documents: Iterable[Document]) -> None:
        texts = [doc.text for doc in documents if doc.text]
        if texts:
            # Cluster the graph after extracting relationships from the full corpus.
            progress = IndexProgress(sys.stdout)
            LOG.addFilter(progress)
            try:
                with redirect_stdout(progress):
                    self._loop.run(self._rag.ainsert(texts))
            finally:
                LOG.removeFilter(progress)

    def generate_answer(
        self, question: str, *, query_mode: str | None = None, include_context: bool = True,
        user_prompt: str | None = None,
    ) -> tuple[str, Any]:
        from nano_graphrag import QueryParam

        mode = query_mode or self.query_mode
        query_options = {"global_special_community_map_llm_kwargs": {"response_format": GLOBAL_MAP_FORMAT}}
        context = None
        self.user_prompt = user_prompt
        try:
            if include_context:
                context = self._loop.run(
                    self._rag.aquery(question, param=QueryParam(mode=mode, only_need_context=True, **query_options))
                )
            answer = self._loop.run(self._rag.aquery(question, param=QueryParam(mode=mode, **query_options)))
            return answer, context
        finally:
            self.user_prompt = None
