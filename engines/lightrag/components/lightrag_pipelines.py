from __future__ import annotations

import asyncio
import dataclasses
import inspect
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from lightrag import QueryParam
    from lightrag.utils import EmbeddingFunc


class IndexDocument(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def text(self) -> str | None: ...


def _supported_query_param(**kwargs: Any) -> QueryParam:
    """Build a QueryParam passing only fields the installed version supports."""
    from lightrag import QueryParam

    valid = {f.name for f in dataclasses.fields(QueryParam)}
    filtered = {k: v for k, v in kwargs.items() if k in valid and v is not None}
    return QueryParam(**filtered)


class LightRAGPipeline:
    def __init__(
        self,
        working_dir: str | Path,
        llm_model_func: Callable,
        embedding_func: EmbeddingFunc,
        tokenizer: Any = None,
        query_mode: str = "hybrid",
        addon_params: dict[str, Any] | None = None,
        max_parallel_insert: int | None = None,
        response_type: str | None = None,
        user_prompt: str | None = None,
        enable_llm_cache: bool = True,
        enable_rerank: bool = False,
        workspace: str | None = None,
        structured_extraction: bool = False,
        extraction_timeout: int | None = None,
        rerank_model_func: Callable | None = None,
    ):
        from lightrag import LightRAG

        self.query_mode = query_mode
        self.enable_rerank = enable_rerank
        self.response_type = response_type
        self.user_prompt = user_prompt

        rag_kwargs: dict[str, Any] = {
            'working_dir': str(working_dir),
            'llm_model_func': llm_model_func,
            'embedding_func': embedding_func,
            'tokenizer': tokenizer,
        }
        lightrag_parameters = inspect.signature(LightRAG).parameters
        if rerank_model_func is not None:
            rag_kwargs['rerank_model_func'] = rerank_model_func
        if workspace is not None:
            rag_kwargs['workspace'] = workspace
        if structured_extraction or extraction_timeout is not None:
            extract_kwargs: dict[str, Any] = {}
            extract_config: dict[str, Any] = {'kwargs': extract_kwargs}
            rag_kwargs['role_llm_configs'] = {'extract': extract_config}
            if structured_extraction:
                rag_kwargs['entity_extraction_use_json'] = True
                extract_kwargs['structured_extraction'] = True
            if extraction_timeout is not None:
                extract_config['timeout'] = extraction_timeout
                extract_kwargs['timeout'] = extraction_timeout
        if addon_params is not None and 'addon_params' in lightrag_parameters:
            rag_kwargs['addon_params'] = addon_params
        if (
            max_parallel_insert is not None
            and 'max_parallel_insert' in lightrag_parameters
        ):
            rag_kwargs['max_parallel_insert'] = max_parallel_insert
        # Disable LightRAG's LLM response cache so answers are regenerated fresh
        # with the current prompt (the downloaded index ships a large
        # kv_store_llm_response_cache.json that would otherwise return stale
        # answers built with the old prompt).
        if 'enable_llm_cache' in lightrag_parameters:
            rag_kwargs['enable_llm_cache'] = enable_llm_cache

        try:
            self._previous_loop = asyncio.get_event_loop()
        except RuntimeError:
            self._previous_loop = None
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._rag = None
        try:
            self._rag = LightRAG(**rag_kwargs)
            self._run(self._rag.initialize_storages())
            try:
                from lightrag.kg.shared_storage import initialize_pipeline_status
            except ImportError:
                pass
            else:
                self._run(initialize_pipeline_status())
        except BaseException:
            try:
                self.close()
            except Exception:
                pass
            raise

    def _run(self, coro):
        asyncio.set_event_loop(self._loop)
        return self._loop.run_until_complete(coro)

    async def _cancel_pending_tasks(self):
        current_task = asyncio.current_task(loop=self._loop)
        pending_tasks = [
            task
            for task in asyncio.all_tasks(self._loop)
            if task is not current_task and not task.done()
        ]
        if not pending_tasks:
            return
        for task in pending_tasks:
            task.cancel()
        await asyncio.gather(*pending_tasks, return_exceptions=True)

    def build_index(self, documents: Iterable[IndexDocument]) -> None:
        docs = [doc for doc in documents if doc.text]
        texts = [doc.text for doc in docs]
        ids = [doc.id for doc in docs]
        self._run(self._rag.ainsert(texts, ids=ids))

    def generate_answer(
        self, question: str, *, query_mode: str | None = None, include_context: bool = True,
        user_prompt: str | None = None,
    ) -> tuple[str, Any]:
        mode = query_mode if query_mode is not None else self.query_mode
        context = None
        if include_context:
            context_param = _supported_query_param(
                mode=mode,
                only_need_context=True,
                enable_rerank=self.enable_rerank,
            )
            context = self._run(self._rag.aquery(question, param=context_param))

        answer_param = _supported_query_param(
            mode=mode,
            response_type=self.response_type,
            user_prompt="\n\n".join(filter(None, (self.user_prompt, user_prompt))) or None,
            enable_rerank=self.enable_rerank,
        )
        answer = self._run(self._rag.aquery(question, param=answer_param))
        return answer, context

    def close(self):
        if self._loop.is_closed():
            return
        try:
            if self._rag is not None:
                self._run(self._rag.finalize_storages())
        finally:
            try:
                self._run(self._cancel_pending_tasks())
                self._run(self._loop.shutdown_asyncgens())
                self._run(self._loop.shutdown_default_executor())
            finally:
                self._loop.close()
                asyncio.set_event_loop(self._previous_loop)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
