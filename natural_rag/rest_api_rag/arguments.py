"""Shared command-line arguments for engine servers."""

from argparse import ArgumentParser
import os
from pathlib import Path


def server_parser(description: str | None) -> ArgumentParser:
    parser = ArgumentParser(description=description)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    return parser


def add_openai_model_arguments(
    parser: ArgumentParser,
    *,
    llm_model: str,
    embed_model: str,
    embedding_dim: int,
    eager_embedding_dim: bool = False,
) -> None:
    parser.add_argument(
        "--openai-base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    parser.add_argument("--openai-api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--embed-base-url", default=os.environ.get("EMBED_BASE_URL"))
    parser.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", llm_model))
    parser.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", embed_model))
    dimension = os.environ.get("EMBEDDING_DIM", str(embedding_dim))
    # Some engines validate the environment default even when the flag is supplied.
    parser.add_argument(
        "--embedding-dim", type=int, default=int(dimension) if eager_embedding_dim else dimension
    )
