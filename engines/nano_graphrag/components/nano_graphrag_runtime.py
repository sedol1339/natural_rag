"""Model configuration shared by the NanoGraphRAG CLI and HTTP server."""

import argparse
import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path

from natural_rag_evals.rest_api_rag.arguments import add_openai_model_arguments

from components.nano_graphrag_pipelines import NanoGraphRAGPipeline


QUERY_MODES = ("local", "global", "naive")
DEFAULT_QUERY_MODE = "local"
LOG = logging.getLogger(__name__)
COMMUNITY_REPORT_MAX_TOKENS = 4096
# Leave room for chat framing, JSON schema and differences between the
# upstream o200k_base tokenizer and the actual model tokenizer.
COMMUNITY_REPORT_PROMPT_LIMIT = 24000
COMMUNITY_REPORT_DATA_BUDGET = 16000

COMMUNITY_REPORT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "community_report",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "summary": {"type": "string"},
                "rating": {"type": "number"},
                "rating_explanation": {"type": "string"},
                "findings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "summary": {"type": "string"},
                            "explanation": {"type": "string"},
                        },
                        "required": ["summary", "explanation"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["title", "summary", "rating", "rating_explanation", "findings"],
            "additionalProperties": False,
        },
    },
}


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    add_openai_model_arguments(
        parser,
        llm_model="openai/gpt-4o-mini",
        embed_model="emb-openai/text-embedding-3-small",
        embedding_dim=1536,
    )
    parser.add_argument("--query-mode", choices=QUERY_MODES, default=DEFAULT_QUERY_MODE)
    parser.add_argument("--no-llm-cache", dest="llm_cache", action="store_false",
                        help="Disable the upstream cache when reusing a read-only index.")
    parser.add_argument(
        "--structured-community-reports", action="store_true",
        help="Constrain community reports to a JSON schema on a compatible model server.",
    )
    parser.add_argument(
        "--vllm-embedding-truncation", action="store_true",
        help="Truncate embedding inputs to the vLLM model's context limit.",
    )


@dataclass(frozen=True)
class ModelSettings:
    api_key: str = field(repr=False)
    openai_base_url: str = field(repr=False)
    embed_base_url: str = field(repr=False)
    llm_model: str
    embed_model: str
    embedding_dim: int
    structured_community_reports: bool = False
    vllm_embedding_truncation: bool = False
    query_mode: str = DEFAULT_QUERY_MODE
    llm_cache: bool = True

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ModelSettings":
        if not args.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required")
        if args.embedding_dim <= 0:
            raise ValueError("embedding-dim must be positive")
        return cls(
            args.openai_api_key, args.openai_base_url, args.embed_base_url or args.openai_base_url,
            args.llm_model, args.embed_model, args.embedding_dim, args.structured_community_reports,
            args.vllm_embedding_truncation, args.query_mode, args.llm_cache,
        )


def limit_community_report_prompt(prompt, template, token_limit):
    import tiktoken

    encoding = tiktoken.encoding_for_model("gpt-4o")
    tokens = encoding.encode_ordinary(prompt)
    if len(tokens) <= token_limit:
        return prompt

    prefix, suffix = (part.format() for part in template.split("{input_text}"))
    data = prompt[len(prefix):len(prompt) - len(suffix)]
    data_budget = token_limit - len(encoding.encode_ordinary(prefix + suffix))
    data_tokens = encoding.encode_ordinary(data)
    while data_budget >= 0:
        shortened = prefix + encoding.decode(data_tokens[:data_budget]) + suffix
        excess = len(encoding.encode_ordinary(shortened)) - token_limit
        if excess <= 0:
            LOG.warning("Truncated NanoGraphRAG community report prompt from %d tokens to at most %d", len(tokens), token_limit)
            return shortened
        data_budget -= excess
    raise ValueError("NanoGraphRAG community report template exceeds the prompt budget")


async def complete_community_report(client, model, messages, template, *, structured, response_format):
    from openai import BadRequestError

    instructions = (
        "Write five concise findings. Limit each explanation to 100 words.",
        "Write five short findings with one sentence per explanation. Keep the report concise.",
    ) if structured else ("",)
    completion_options = {"response_format": response_format} if response_format is not None else {}
    if structured:
        completion_options.update(response_format=COMMUNITY_REPORT_FORMAT, temperature=0.2)
    prompt_limit = COMMUNITY_REPORT_PROMPT_LIMIT
    for instruction in instructions:
        while True:
            prompt = limit_community_report_prompt(messages[-1]["content"], template, prompt_limit)
            if instruction:
                prompt = f"{prompt}\n\n{instruction}"
            report_messages = [*messages[:-1], {"role": "user", "content": prompt}]
            try:
                response = await client.chat.completions.create(
                    model=model, messages=report_messages,
                    max_tokens=COMMUNITY_REPORT_MAX_TOKENS, **completion_options,
                )
            except BadRequestError as exc:
                if not is_context_overflow(exc) or prompt_limit <= 6000:
                    raise
                prompt_limit //= 2
                LOG.warning("Retrying NanoGraphRAG community report with prompt limit %d after context overflow", prompt_limit)
                continue
            break
        choice = response.choices[0]
        content = choice.message.content or ""
        if not structured:
            return content
        if choice.finish_reason == "stop":
            try:
                report = json.loads(content)
            except json.JSONDecodeError:
                pass
            else:
                if isinstance(report, dict):
                    return content
        LOG.warning(
            "Invalid NanoGraphRAG community report (finish_reason=%s, characters=%d)",
            choice.finish_reason, len(content),
        )
    raise ValueError("NanoGraphRAG could not generate a complete JSON community report after two attempts")


def is_context_overflow(exc):
    return exc.code == "context_length_exceeded" or "maximum context length" in str(exc).lower()


@contextmanager
def open_pipeline(
    index_dir: Path, settings: ModelSettings, *,
    agent_description: str | None = None, **pipeline_options,
):
    import numpy as np
    from openai import AsyncOpenAI, BadRequestError
    from nano_graphrag.prompt import PROMPTS

    pipeline_options.setdefault("best_model_max_token_size", COMMUNITY_REPORT_DATA_BUDGET)
    pipeline_options.setdefault(
        "special_community_report_llm_kwargs",
        {"community_report": True, "structured_community_report": settings.structured_community_reports,
         "response_format": {"type": "json_object"}},
    )

    with asyncio.Runner() as loop:
        llm = AsyncOpenAI(base_url=settings.openai_base_url, api_key=settings.api_key)
        try:
            embedder = AsyncOpenAI(base_url=settings.embed_base_url, api_key=settings.api_key)
            try:
                # GraphRAG serializes its configuration with dataclasses.asdict.
                # Function closures keep the live clients outside that deepcopy.
                async def complete(
                    prompt, system_prompt=None, history_messages=None, *,
                    response_format=None, community_report=False, structured_community_report=False, **_,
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
                    if pipeline.user_prompt:
                        prompt = f"{pipeline.user_prompt}\n\nQuestion:\n{prompt}"
                    messages.append({"role": "user", "content": prompt})
                    if community_report or structured_community_report:
                        return await complete_community_report(
                            llm, settings.llm_model, messages, PROMPTS["community_report"],
                            structured=structured_community_report, response_format=response_format,
                        )
                    completion_options = {} if response_format is None else {"response_format": response_format}
                    try:
                        response = await llm.chat.completions.create(
                            model=settings.llm_model, messages=messages, **completion_options,
                        )
                    except BadRequestError as exc:
                        if history_messages and is_context_overflow(exc):
                            if prompt == PROMPTS["entiti_continue_extraction"]:
                                LOG.warning("Skipping NanoGraphRAG gleaning: model context length exceeded")
                                return ""
                            if prompt == PROMPTS["entiti_if_loop_extraction"]:
                                LOG.warning("Stopping NanoGraphRAG gleaning: model context length exceeded")
                                return "NO"
                        raise
                    return response.choices[0].message.content or ""

                async def embed(texts):
                    extra_body = (
                        {"truncate_prompt_tokens": -1, "truncation_side": "right"}
                        if settings.vllm_embedding_truncation else None
                    )
                    response = await embedder.embeddings.create(
                        input=texts, model=settings.embed_model, extra_body=extra_body,
                    )
                    vectors = np.array([item.embedding for item in sorted(response.data, key=lambda x: x.index)])
                    if vectors.shape != (len(texts), settings.embedding_dim) or not np.isfinite(vectors).all():
                        raise ValueError("embedding response has invalid dimensions or non-finite values")
                    return vectors

                pipeline = NanoGraphRAGPipeline(
                    working_dir=index_dir, best_model_func=complete, cheap_model_func=complete,
                    embedding_func=embed, embedding_dim=settings.embedding_dim, loop=loop,
                    query_mode=settings.query_mode,
                    **pipeline_options,
                )
                yield pipeline
            finally:
                loop.run(embedder.close())
        finally:
            loop.run(llm.close())
