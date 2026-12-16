"""Model configuration and pipeline setup for the HTTP server."""

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from natural_rag_evals.rest_api_rag.arguments import add_openai_model_arguments

from components.fast_graphrag_pipelines import FastGraphRAGPipeline, query_agent_description


class AiohttpEmbeddingService:
    def __init__(self, base_url: str, api_key: str, model: str, embedding_dim: int):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.embedding_dim = embedding_dim

    async def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        import aiohttp

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/embeddings",
                json={"input": texts, "model": self.model},
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            ) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Embedding API error {resp.status}: {await resp.text()}")
                data = await resp.json()
                return [item["embedding"] for item in data["data"]]


def _normalize_tanswer_retry(
    exception, response_model, prompt, system_prompt=None, history_messages=None,
) -> tuple[Any, list[dict[str, str]]] | None:
    try:
        content = exception.last_completion.choices[0].message.content
        payload = json.loads(content)
    except (AttributeError, IndexError, TypeError, json.JSONDecodeError):
        return None
    if (
        response_model is None or response_model.__name__ != "TAnswer"
        or not isinstance(payload, dict) or set(payload) != {"name", "value"}
        or payload["name"] != "TAnswer" or not isinstance(payload["value"], str)
    ):
        return None
    response = response_model(answer=payload["value"])
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if history_messages:
        messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    messages.append({"role": "assistant", "content": response.model_dump_json()})
    return response, messages


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    add_openai_model_arguments(
        parser,
        llm_model="Qwen2.5-14B-Instruct",
        embed_model="gte-multilingual-base",
        embedding_dim=768,
        eager_embedding_dim=True,
    )


@dataclass(frozen=True)
class ModelSettings:
    openai_api_key: str = field(repr=False)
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
            openai_api_key=args.openai_api_key,
            openai_base_url=args.openai_base_url,
            embed_base_url=args.embed_base_url or args.openai_base_url,
            llm_model=args.llm_model,
            embed_model=args.embed_model,
            embedding_dim=args.embedding_dim,
        )


def open_pipeline(index_dir: Path, settings: ModelSettings) -> FastGraphRAGPipeline:
    import instructor
    from instructor.core.exceptions import InstructorRetryException
    import numpy as np
    from fast_graphrag import GraphRAG
    from fast_graphrag._llm import OpenAILLMService
    from fast_graphrag._storage._default import DefaultVectorStorage, DefaultVectorStorageConfig

    class QueryAwareLLMService(OpenAILLMService):
        async def send_message(
            self, prompt, system_prompt=None, history_messages=None, response_model=None, **kwargs,
        ):
            description = query_agent_description.get()
            if description is not None:
                system_prompt = f"{description}\n\n{system_prompt}" if system_prompt else description
            try:
                return await super().send_message(
                    prompt, system_prompt, history_messages, response_model, **kwargs,
                )
            except InstructorRetryException as exc:
                normalized = _normalize_tanswer_retry(
                    exc, response_model, prompt, system_prompt, history_messages,
                )
                if normalized is None:
                    raise
                return normalized

    class EmptyBatchVectorStorage(DefaultVectorStorage):
        async def upsert(self, ids, embeddings, metadata=None):
            ids = list(ids)
            embeddings = list(embeddings)
            metadata = list(metadata) if metadata else None
            if not ids and not embeddings and not metadata:
                return
            await super().upsert(ids=ids, embeddings=embeddings, metadata=metadata)

        async def get_knn(self, embeddings, top_k):
            embeddings = list(embeddings)
            if not embeddings:
                return np.empty((0, 0), dtype=np.int64), np.empty((0, 0), dtype=np.float32)
            return await super().get_knn(embeddings, top_k)

    llm_service = QueryAwareLLMService(
        model=settings.llm_model,
        base_url=settings.openai_base_url,
        api_key=settings.openai_api_key,
        mode=instructor.Mode.JSON_SCHEMA,
    )
    return FastGraphRAGPipeline(
        working_dir=index_dir,
        domain="General knowledge from the dataset documents.",
        example_queries=[
            "What is the main topic of the documents?",
            "What entities are mentioned in the dataset?",
        ],
        entity_types=["PERSON", "ORGANIZATION", "DATE", "LOCATION", "EVENT"],
        config=GraphRAG.Config(
            llm_service=llm_service,
            entity_storage=EmptyBatchVectorStorage(DefaultVectorStorageConfig()),
            embedding_service=AiohttpEmbeddingService(
                base_url=settings.embed_base_url,
                api_key=settings.openai_api_key,
                model=settings.embed_model,
                embedding_dim=settings.embedding_dim,
            ),
        ),
        close_client=llm_service.llm_async_client.client.close,
    )
