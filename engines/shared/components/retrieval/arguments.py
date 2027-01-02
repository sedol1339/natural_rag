"""Retrieval options shared by the passage, agent and graph adapters."""

import os

from components.retrieval.hybrid import RERANK_CANDIDATES


OPENAI_URL = "https://api.openai.com/v1"
QWEN_QUERY_PREFIX = (
    "Instruct: Given a question, retrieve relevant passages that answer the question\nQuery: "
)
E5_INSTRUCT_QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)
JINA_NANO_RETRIEVAL = "jina-embeddings-v5-text-nano-retrieval"


def add_chunk_arguments(parser):
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)


def validate_chunks(parser, args):
    if not 0 <= args.chunk_overlap < args.chunk_size or args.chunk_size < 8:
        parser.error("require chunk size >= 8 and 0 <= chunk overlap < chunk size")


def add_embedding_arguments(parser):
    """Graph adapters already define the embedding URL and model."""
    parser.add_argument("--embed-api-key", default=os.environ.get("EMBED_API_KEY"))
    parser.add_argument("--embed-query-prefix", default=os.environ.get("EMBED_QUERY_PREFIX"))
    add_chunk_arguments(parser)


def add_dense_arguments(parser):
    parser.add_argument("--embed-base-url", default=os.environ.get("EMBED_BASE_URL", OPENAI_URL))
    parser.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "text-embedding-3-small"))
    add_embedding_arguments(parser)


def validate_dense_arguments(parser, args):
    args.embed_base_url = args.embed_base_url.rstrip("/")
    if not args.embed_api_key and args.embed_base_url == args.openai_base_url.rstrip("/"):
        args.embed_api_key = args.openai_api_key
    if not args.embed_api_key:
        parser.error("set EMBED_API_KEY or use the generation endpoint with OPENAI_API_KEY")
    model = args.embed_model.rsplit("/", 1)[-1].lower().split(":", 1)[0]
    args.embed_document_prefix = "Document: " if model == JINA_NANO_RETRIEVAL else ""
    if args.embed_query_prefix is None:
        if model.startswith("qwen3-embedding"):
            args.embed_query_prefix = QWEN_QUERY_PREFIX
        elif model == "multilingual-e5-large-instruct":
            args.embed_query_prefix = E5_INSTRUCT_QUERY_PREFIX
        elif model == JINA_NANO_RETRIEVAL:
            args.embed_query_prefix = "Query: "
        else:
            args.embed_query_prefix = ""
    validate_chunks(parser, args)


def add_answer_arguments(parser):
    parser.add_argument("--openai-base-url", default=os.environ.get("OPENAI_BASE_URL", OPENAI_URL))
    parser.add_argument("--openai-api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--answer-model", default=os.environ.get("ANSWER_MODEL", "gpt-4o-mini"))
    parser.add_argument("--rerank-model", help="Reranker served at /rerank on the generation API base URL")
    parser.add_argument("--top-k", type=int, default=10, help="Default number of passages for the answer")


def add_rerank_candidates(parser):
    parser.add_argument("--rerank-candidates", type=int, default=RERANK_CANDIDATES,
                        help="Retrieval depth before reranking, raised to the requested result count if needed")
