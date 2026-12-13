"""Model configuration shared by the dataset runner and HTTP server."""

import os
from argparse import BooleanOptionalAction
from dataclasses import dataclass, field

from lightrag_pipelines import LightRAGPipeline


QUERY_MODES = ("naive", "local", "global", "hybrid", "mix")


def add_model_arguments(parser):
    parser.add_argument("--query-mode", default=os.environ.get("QUERY_MODE", "naive"))
    parser.add_argument(
        "--short-answers",
        action=BooleanOptionalAction,
        default=os.environ.get("SHORT_ANSWERS", "").lower() in ("1", "true", "yes"),
        help="Use a brief answer style for short-answer benchmarks.",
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
    parser.add_argument(
        "--openai-base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    parser.add_argument("--openai-api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--embed-base-url", default=os.environ.get("EMBED_BASE_URL"))
    parser.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "openai/gpt-4o-mini"))
    parser.add_argument(
        "--embed-model", default=os.environ.get("EMBED_MODEL", "emb-openai/text-embedding-3-small")
    )
    parser.add_argument(
        "--embedding-dim", type=int, default=int(os.environ.get("EMBEDDING_DIM", "1536"))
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
    short_answers: bool
    llm_cache: bool
    max_parallel_insert: int

    @classmethod
    def from_args(cls, args):
        if not args.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required")
        if args.embedding_dim <= 0 or args.max_parallel_insert <= 0:
            raise ValueError("embedding-dim and max-parallel-insert must be positive")
        return cls(**{name: getattr(args, name) for name in cls.__dataclass_fields__})


def open_pipeline(index_dir, settings, *, workspace=None):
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

    async def complete(prompt, system_prompt=None, history_messages=None, **kwargs):
        return await openai_complete_if_cache(
            settings.llm_model,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages or [],
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            **kwargs,
        )

    return LightRAGPipeline(
        working_dir=index_dir,
        llm_model_func=complete,
        embedding_func=EmbeddingFunc(
            embedding_dim=settings.embedding_dim, max_token_size=8192, func=embed
        ),
        query_mode=settings.query_mode,
        max_parallel_insert=settings.max_parallel_insert,
        short_answers=settings.short_answers,
        enable_llm_cache=settings.llm_cache,
        workspace=workspace,
    )
