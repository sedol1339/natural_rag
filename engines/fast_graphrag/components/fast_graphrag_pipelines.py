import asyncio
from collections.abc import Iterable
from contextvars import ContextVar
import logging
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol


LOG = logging.getLogger(__name__)

query_agent_description = ContextVar[str | None]("query_agent_description", default=None)


class TextDocument(Protocol):
    @property
    def text(self) -> str | None: ...


class FastGraphRAGPipeline:
    def __init__(
        self,
        working_dir: str | Path,
        domain: str,
        example_queries: list[str],
        entity_types: list[str],
        config: Any = None,
        close_client=None,
    ):
        from fast_graphrag import GraphRAG

        kwargs: dict[str, Any] = {
            "working_dir": str(working_dir),
            "domain": domain,
            "example_queries": "\n".join(example_queries),
            "entity_types": entity_types,
        }
        if config is not None:
            kwargs["config"] = config

        self._loop = asyncio.new_event_loop()
        try:
            self._previous_loop = asyncio.get_event_loop()
        except Exception:
            self._previous_loop = None

        self._grag = GraphRAG(**kwargs)
        self._query_open = False
        self._close_client = close_client

    def _run(self, coro):
        asyncio.set_event_loop(self._loop)
        return self._loop.run_until_complete(coro)

    def build_index(self, documents: Iterable[TextDocument]):
        if self._query_open:
            self._run(self._grag.state_manager.query_done())
            self._query_open = False
        documents = list(documents)
        total = len(documents)
        started = perf_counter()
        LOG.info("FastGraphRAG indexing: 0/%d documents (0.0%%), elapsed=0.0s", total)
        for done, doc in enumerate(documents, 1):
            if doc.text:
                self._run(self._grag.async_insert(doc.text))
            LOG.info(
                "FastGraphRAG indexing: %d/%d documents (%.1f%%), elapsed=%.1fs",
                done, total, 100 * done / total, perf_counter() - started,
            )

    async def _open_index(self):
        if not self._query_open:
            # In FastGraphRAG 0.0.5 only the synchronous query wrapper opens storage.
            await self._grag.state_manager.query_start()
            self._query_open = True

    def check_index(self, documents: Iterable[TextDocument] = ()) -> None:
        self._run(self._check_index(documents))

    async def _check_index(self, documents: Iterable[TextDocument]) -> None:
        from fast_graphrag._types import TDocument

        await self._open_index()
        state = self._grag.state_manager
        if not await state.get_num_chunks() or not await state.get_num_entities():
            raise ValueError("persisted FastGraphRAG index has no chunks or entities")
        # Extraction can log a failure and skip a document. Verify the chunks
        # expected by the pinned engine, including chunks shared by documents.
        for document in documents:
            chunks_by_document = await self._grag.chunking_service.extract(
                [TDocument(data=document.text, metadata={})]
            )
            for chunks in chunks_by_document:
                stored = await state.chunk_storage.get(chunk.id for chunk in chunks)
                if any(chunk is None for chunk in stored):
                    raise ValueError("FastGraphRAG index is missing chunks from an input document")

    async def _query(self, question: str, agent_description: str | None):
        await self._open_index()
        token = query_agent_description.set(agent_description)
        try:
            return await self._grag.async_query(question)
        finally:
            query_agent_description.reset(token)

    def generate_answer(
        self, question: str, *, agent_description: str | None = None,
    ) -> tuple[str, Any]:
        result = self._run(self._query(question, agent_description))

        if isinstance(result, str):
            return result, None

        answer = getattr(result, "response", str(result))
        context = getattr(result, "context", None)
        return answer, context

    def close(self):
        if self._loop.is_closed():
            return
        try:
            try:
                if self._query_open:
                    self._run(self._grag.state_manager.query_done())
            finally:
                if self._close_client is not None:
                    self._run(self._close_client())
        finally:
            self._loop.close()
            asyncio.set_event_loop(self._previous_loop)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
