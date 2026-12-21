"""Model configuration shared by the dataset runner and HTTP server."""

import os
from argparse import BooleanOptionalAction
from dataclasses import dataclass, field
from functools import partial

from natural_rag_evals.rest_api_rag.arguments import add_openai_model_arguments

from components.lightrag_pipelines import LightRAGPipeline


QUERY_MODES = ("naive", "local", "global", "hybrid", "mix")


def _record_array(*fields):
    return {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {name: {"type": "string"} for name in fields},
            "required": list(fields),
            "additionalProperties": False,
        },
    }


EXTRACTION_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "graph_extraction",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "entities": _record_array("name", "type", "description"),
                "relationships": _record_array("source", "target", "keywords", "description"),
            },
            "required": ["entities", "relationships"],
            "additionalProperties": False,
        },
    },
}


def add_model_arguments(parser):
    parser.add_argument("--query-mode", default=os.environ.get("QUERY_MODE", "naive"))
    parser.add_argument("--native-rerank-model", help="Reranker model served at the OpenAI base URL.")
    parser.add_argument(
        "--structured-extraction", action="store_true",
        help="Constrain entity and relationship extraction with an OpenAI JSON schema.",
    )
    parser.add_argument(
        "--extraction-timeout", type=int,
        help="Timeout in seconds for each extraction LLM request.",
    )
    parser.add_argument(
        "--llm-cache",
        action=BooleanOptionalAction,
        default=os.environ.get("LLM_CACHE", "true").lower() in ("1", "true", "yes"),
        help="Use LightRAG's response cache. Use --no-llm-cache to regenerate answers.",
    )
    parser.add_argument(
        "--max-parallel-insert", type=int, default=int(os.environ.get("MAX_PARALLEL_INSERT", "16"))
    )
    add_openai_model_arguments(
        parser,
        llm_model="openai/gpt-4o-mini",
        embed_model="emb-openai/text-embedding-3-small",
        embedding_dim=1536,
        eager_embedding_dim=True,
    )


@dataclass(frozen=True)
class ModelSettings:
    openai_api_key: str = field(repr=False)
    openai_base_url: str = field(repr=False)
    embed_base_url: str | None = field(repr=False)
    llm_model: str
    embed_model: str
    embedding_dim: int
    query_mode: str
    llm_cache: bool
    max_parallel_insert: int
    structured_extraction: bool = False
    extraction_timeout: int | None = None
    native_rerank_model: str | None = None

    @classmethod
    def from_args(cls, args):
        if not args.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required")
        if args.embedding_dim <= 0 or args.max_parallel_insert <= 0:
            raise ValueError("embedding-dim and max-parallel-insert must be positive")
        if args.extraction_timeout is not None and args.extraction_timeout <= 0:
            raise ValueError("extraction-timeout must be positive")
        return cls(**{name: getattr(args, name) for name in cls.__dataclass_fields__})


def open_pipeline(index_dir, settings, *, workspace=None, user_prompt=None):
    import numpy as np
    from lightrag.llm.openai import openai_complete_if_cache
    from lightrag.utils import EmbeddingFunc
    from openai import AsyncOpenAI

    async def embed(texts):
        async with AsyncOpenAI(
            base_url=settings.embed_base_url or settings.openai_base_url,
            api_key=settings.openai_api_key,
        ) as client:
            response = await client.embeddings.create(input=texts, model=settings.embed_model)
        return np.array([item.embedding for item in response.data])

    async def complete(
        prompt, system_prompt=None, history_messages=None, *, structured_extraction=False, **kwargs
    ):
        if structured_extraction and kwargs.get("response_format") == {"type": "json_object"}:
            kwargs["response_format"] = EXTRACTION_RESPONSE_FORMAT
        return await openai_complete_if_cache(
            settings.llm_model,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages or [],
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            **kwargs,
        )

    rerank_model_func = None
    if settings.native_rerank_model:
        from lightrag.rerank import generic_rerank_api

        rerank_model_func = partial(
            generic_rerank_api,
            model=settings.native_rerank_model,
            base_url=settings.openai_base_url.rstrip("/") + "/rerank",
            api_key=settings.openai_api_key,
        )

    return LightRAGPipeline(
        working_dir=index_dir,
        llm_model_func=complete,
        embedding_func=EmbeddingFunc(
            embedding_dim=settings.embedding_dim, max_token_size=8192, func=embed
        ),
        query_mode=settings.query_mode,
        user_prompt=user_prompt,
        max_parallel_insert=settings.max_parallel_insert,
        enable_llm_cache=settings.llm_cache,
        enable_rerank=rerank_model_func is not None,
        rerank_model_func=rerank_model_func,
        structured_extraction=settings.structured_extraction,
        extraction_timeout=settings.extraction_timeout,
        workspace=workspace,
    )
