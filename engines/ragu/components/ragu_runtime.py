"""Model configuration shared by the RAGU CLI and HTTP server."""

import os
from dataclasses import dataclass
from typing import Any


def parse_max_completion_tokens(value: str) -> int | None:
    if value == "auto":
        return None
    return int(value)


def add_model_arguments(parser, *, llm_cache="tmp/llm_cache", debug_cache="tmp/llm_debug_cache"):
    parser.add_argument(
        "--openai-base-url",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )
    parser.add_argument(
        "--embed-base-url",
        default=os.environ.get("EMBED_BASE_URL", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")),
    )
    parser.add_argument(
        "--openai-api-key",
        default=os.environ.get("OPENAI_API_KEY"),
    )
    parser.add_argument(
        "--openai-rate-min-delay",
        type=float,
        default=float(os.environ.get("OPENAI_RATE_MIN_DELAY", "2")),
    )
    parser.add_argument(
        "--openai-rate-max-simultaneous",
        type=int,
        default=int(os.environ.get("OPENAI_RATE_MAX_SIMULTANEOUS", "10")),
    )
    parser.add_argument(
        "--llm-cache",
        default=os.environ.get("LLM_CACHE", llm_cache),
    )
    parser.add_argument(
        "--llm-debug-cache",
        default=os.environ.get("LLM_DEBUG_CACHE", debug_cache),
    )
    parser.add_argument(
        "--max-completion-tokens",
        # 16384 is the max completion-token limit of gpt-4o-mini (via litellm);
        # a higher default triggers a 400 BadRequest. Override for models that
        # support more.
        type=parse_max_completion_tokens,
        default=os.environ.get("MAX_COMPLETION_TOKENS", "16384"),
        help="Maximum completion tokens, or 'auto' to let the model server set the limit.",
    )
    parser.add_argument(
        "--builder-model-name",
        default=os.environ.get("BUILDER_MODEL_NAME") or os.environ.get("LLM_MODEL") or "mistralai/mistral-medium-3",
    )
    parser.add_argument(
        "--assistant-model-name",
        default=os.environ.get("ASSISTANT_MODEL_NAME") or os.environ.get("LLM_MODEL"),
    )
    parser.add_argument(
        "--embedding-model-name",
        default=os.environ.get("EMBEDDING_MODEL_NAME") or os.environ.get("EMBED_MODEL") or "emb-qwen/qwen3-embedding-8b",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=int(os.environ.get("EMBEDDING_DIM", "4096")),
    )
    parser.add_argument(
        "--embed-batch-size",
        type=int,
        default=int(os.environ.get("EMBED_BATCH_SIZE", "32")),
        help="Maximum texts per single embedding API call.",
    )


@dataclass
class Models:
    llm_client: Any
    embed_client: Any
    builder: Any
    assistant: Any
    embedder: Any
    decision: Any

    async def close(self):
        try:
            await self.llm_client.client.close()
        finally:
            await self.embed_client.client.close()


def open_models(args):
    from ragu.models.embedder import EmbedderOpenAI
    from ragu.models.llm import CachedAsyncOpenAI, LLMOpenAI

    options = dict(
        api_key=args.openai_api_key,
        rate_min_delay=args.openai_rate_min_delay,
        rate_max_simultaneous=args.openai_rate_max_simultaneous,
        retry_times_sec=(2, 2, 2, 2, 2),
        cache=args.llm_cache,
        debug_errors_storage=args.llm_debug_cache,
        max_completion_tokens=args.max_completion_tokens,
    )
    llm_client = CachedAsyncOpenAI(base_url=args.openai_base_url, **options)
    embed_client = CachedAsyncOpenAI(base_url=args.embed_base_url, **options)
    return Models(
        llm_client=llm_client,
        embed_client=embed_client,
        builder=LLMOpenAI(llm_client, args.builder_model_name),
        assistant=LLMOpenAI(llm_client, args.assistant_model_name or args.builder_model_name),
        embedder=EmbedderOpenAI(
            embed_client, args.embedding_model_name, dim=args.embedding_dim, batch_size=args.embed_batch_size,
        ),
        decision=LLMOpenAI(llm_client, args.decision_model_name) if args.decision_model_name else None,
    )
