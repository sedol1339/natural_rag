"""Model configuration and pipeline setup for the HTTP server."""

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from components.fast_graphrag_pipelines import FastGraphRAGPipeline


class AiohttpEmbeddingService:
    def __init__(self, base_url: str, api_key: str, model: str, embedding_dim: int):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.embedding_dim = embedding_dim

    async def encode(self, texts: list[str]) -> list[list[float]]:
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


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--openai-base-url",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )
    parser.add_argument("--openai-api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--embed-base-url", default=os.environ.get("EMBED_BASE_URL"))
    parser.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "Qwen2.5-14B-Instruct"))
    parser.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "gte-multilingual-base"))
    parser.add_argument("--embedding-dim", type=int, default=int(os.environ.get("EMBEDDING_DIM", "768")))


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
    from fast_graphrag import GraphRAG
    from fast_graphrag._llm import OpenAILLMService

    llm_service = OpenAILLMService(
        model=settings.llm_model,
        base_url=settings.openai_base_url,
        api_key=settings.openai_api_key,
        mode=instructor.Mode.JSON,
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
            embedding_service=AiohttpEmbeddingService(
                base_url=settings.embed_base_url,
                api_key=settings.openai_api_key,
                model=settings.embed_model,
                embedding_dim=settings.embedding_dim,
            ),
        ),
        close_client=llm_service.llm_async_client.client.close,
    )
