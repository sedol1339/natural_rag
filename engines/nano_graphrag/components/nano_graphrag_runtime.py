"""Model configuration shared by the NanoGraphRAG CLI and HTTP server."""

import argparse
import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from natural_rag_evals.rest_api_rag.arguments import add_openai_model_arguments

from components.nano_graphrag_pipelines import NanoGraphRAGPipeline


QUERY_MODES = ("local", "global", "naive")
DEFAULT_QUERY_MODE = "naive"


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    add_openai_model_arguments(
        parser,
        llm_model="openai/gpt-4o-mini",
        embed_model="emb-openai/text-embedding-3-small",
        embedding_dim=1536,
    )


@dataclass(frozen=True)
class ModelSettings:
    api_key: str = field(repr=False)
    openai_base_url: str = field(repr=False)
    embed_base_url: str = field(repr=False)
    llm_model: str
    embed_model: str
    embedding_dim: int

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ModelSettings":
        if not args.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required")
        if args.embedding_dim <= 0:
            raise ValueError("embedding-dim must be positive")
        return cls(
            args.openai_api_key, args.openai_base_url, args.embed_base_url or args.openai_base_url,
            args.llm_model, args.embed_model, args.embedding_dim,
        )


@contextmanager
def open_pipeline(
    index_dir: Path, settings: ModelSettings, *,
    agent_description: str | None = None, **pipeline_options,
):
    import numpy as np
    from openai import AsyncOpenAI

    with asyncio.Runner() as loop:
        llm = AsyncOpenAI(base_url=settings.openai_base_url, api_key=settings.api_key)
        try:
            embedder = AsyncOpenAI(base_url=settings.embed_base_url, api_key=settings.api_key)
            try:
                # GraphRAG serializes its configuration with dataclasses.asdict.
                # Function closures keep the live clients outside that deepcopy.
                async def complete(
                    prompt, system_prompt=None, history_messages=None, *, response_format=None, **_,
                ):
                    if agent_description is not None:
                        system_prompt = (
                            f"{agent_description}\n\n{system_prompt}" if system_prompt else agent_description
                        )
                    messages = []
                    if system_prompt:
                        messages.append({"role": "system", "content": system_prompt})
                    if history_messages:
                        messages.extend(history_messages)
                    messages.append({"role": "user", "content": prompt})
                    completion_options = {} if response_format is None else {"response_format": response_format}
                    response = await llm.chat.completions.create(
                        model=settings.llm_model, messages=messages, **completion_options,
                    )
                    return response.choices[0].message.content or ""

                async def embed(texts):
                    response = await embedder.embeddings.create(input=texts, model=settings.embed_model)
                    vectors = np.array([item.embedding for item in sorted(response.data, key=lambda x: x.index)])
                    if vectors.shape != (len(texts), settings.embedding_dim) or not np.isfinite(vectors).all():
                        raise ValueError("embedding response has invalid dimensions or non-finite values")
                    return vectors

                yield NanoGraphRAGPipeline(
                    working_dir=index_dir, best_model_func=complete, cheap_model_func=complete,
                    embedding_func=embed, embedding_dim=settings.embedding_dim, loop=loop,
                    **pipeline_options,
                )
            finally:
                loop.run(embedder.close())
        finally:
            loop.run(llm.close())
