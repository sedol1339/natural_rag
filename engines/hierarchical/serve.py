"""Serve one Hierarchical index through the Natural RAG engine API."""

import asyncio
from dataclasses import dataclass
import fcntl
import logging
import os
from time import perf_counter

from natural_rag_evals.rest_api_rag.arguments import server_parser
from natural_rag_evals.rest_api_rag.index_manifest import (
    create_manifest,
    INDEX_DONE,
    can_open_index,
    reset_index_dir,
    index_health,
    write_staging_json,
)
from natural_rag_evals.rest_api_rag.protocol import (
    validate_agent_description, validate_documents,
)
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, parse_json, run_server

from components.answer import DEFAULT_TOP_K, generate_answer
from components.entry_models import Entry
from components.model_client import OpenAILLM
from components.tree import TreeKnowledgeBase
from components.vector_index import EMBEDDING_MODEL, VectorIndex


LOG = logging.getLogger(__name__)
ENGINE_VERSION = "0.1.0"


@dataclass(frozen=True)
class Document:
    id: str
    title: str | None
    text: str


def validate_params(params, operation):
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    allowed = {"top_k", "debug"} if operation == "answer" else set()
    unknown = params.keys() - allowed
    if unknown:
        raise ValueError(f"unknown {operation} parameter: {min(unknown)}")
    top_k = params.get("top_k", DEFAULT_TOP_K)
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if type(params.get("debug", False)) is not bool:
        raise ValueError("debug must be a boolean")
    return top_k


class HierarchicalServer(EngineServer):
    request_timeout = None

    def __init__(self, address, index_dir, settings):
        self.index_dir = index_dir
        self.index_path = index_dir / "index.json"
        self.staging_path = index_dir / "index.json.tmp"
        self.settings = settings
        self.build_settings = {
            "llm_model": settings.llm_model,
            "max_completion_tokens": settings.max_completion_tokens,
            "embedding_model": settings.embed_model,
            "embed_base_url": settings.embed_base_url,
        }
        self.manifest = None
        self.base = None
        self.client = None
        self.embedder = None
        self.index_fd = None
        self.runner = asyncio.Runner()
        super().__init__(address, bind_and_activate=False)
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            self.index_fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
            fcntl.flock(self.index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            from openai import OpenAI

            self.embedder = OpenAI(base_url=settings.embed_base_url, api_key=settings.embed_api_key)
            if can_open_index(self.index_path, self.staging_path):
                self.manifest, entries = self.read_index(self.index_path)
                self.base = TreeKnowledgeBase.from_entries(entries, self.vector_index())
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        try:
            with self.runner:
                if self.client is not None:
                    self.runner.run(self.client.close())
        finally:
            try:
                if self.embedder is not None:
                    self.embedder.close()
                super().server_close()
            finally:
                if self.index_fd is not None:
                    os.close(self.index_fd)
                    self.index_fd = None

    def llm(self, model):
        from openai import AsyncOpenAI

        if self.client is None:
            self.client = AsyncOpenAI(
                base_url=self.settings.openai_base_url, api_key=self.settings.openai_api_key,
            )
        return OpenAILLM(self.client, model, self.settings.max_completion_tokens)

    def vector_index(self):
        return VectorIndex(self.embedder, self.settings.embed_model)

    def read_index(self, path):
        saved = parse_json(path.read_bytes())
        entries = [Entry.model_validate(row, strict=True) for row in saved["entries"]]
        return saved["manifest"], entries

    def health(self):
        return index_health("hierarchical", self.manifest)

    def build(self, request):
        params = request.get("params")
        validate_params(params, "index")
        agent_description = validate_agent_description(request.get("agent_description"))
        raw_documents = validate_documents(request.get("documents"))
        documents = [Document(doc["id"], doc["title"], doc["text"]) for doc in raw_documents]

        try:
            self.manifest = None
            self.base = None
            reset_index_dir(self.index_dir)
            from components.build import build_base_from_docs

            self.staging_path.touch(exist_ok=False)
            base = TreeKnowledgeBase(self.vector_index())
            llm = self.llm(self.settings.llm_model)
            started = perf_counter()
            self.runner.run(build_base_from_docs(
                llm, base, documents, dump_stages_dir=self.index_dir / "dump_stages",
            ))
            index_seconds = perf_counter() - started
            entries = [entry.model_dump(mode="json") for entry in base.entries().values()]
            manifest = create_manifest(
                ENGINE_VERSION, params, raw_documents,
                build_settings=self.build_settings,
            )
            if agent_description is not None:
                manifest["agent_description"] = agent_description
            write_staging_json(self.staging_path, {"manifest": manifest, "entries": entries})
            self.staging_path.replace(self.index_path)
            (self.index_dir / INDEX_DONE).touch(exist_ok=False)
        except Exception as exc:
            LOG.exception("Hierarchical index build failed")
            raise APIError(500, "Hierarchical index build failed; see server logs") from exc
        self.base = base
        self.manifest = manifest
        return {
            "index_id": manifest["index_id"],
            "count": len(documents),
            "index_seconds": index_seconds,
        }

    def answer(self, request):
        top_k = validate_params(request.get("params"), "answer")
        if self.manifest is None:
            raise APIError(409, "no ready Hierarchical index")
        if request.get("index_id") != self.manifest["index_id"]:
            raise APIError(409, "index_id does not match the open index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        started = perf_counter()
        try:
            llm = self.llm(self.settings.answer_model)
            answer, context = self.runner.run(generate_answer(
                llm, self.base, question, top_k=top_k,
                agent_description=self.manifest.get("agent_description"),
            ))
        except Exception as exc:
            LOG.exception("Hierarchical answer failed")
            raise APIError(500, "Hierarchical answer failed; see server logs") from exc
        result = {"answer": answer, "extra": context}
        if request["params"].get("debug"):
            result["extra"]["debug"] = {
                "answer_seconds": perf_counter() - started,
                "fragments": context["context"],
                "matches": context["matches"],
            }
        return result


def main():
    parser = server_parser(__doc__)
    parser.add_argument("--openai-base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--openai-api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--embed-base-url", default=os.environ.get("EMBED_BASE_URL"))
    parser.add_argument("--embed-api-key", default=os.environ.get("EMBED_API_KEY"))
    parser.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", EMBEDDING_MODEL))
    parser.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "Qwen3.6-35B-A3B"))
    parser.add_argument("--answer-model", default=os.environ.get("ANSWER_MODEL", "Qwen3.6-35B-A3B"))
    parser.add_argument(
        "--max-completion-tokens", type=int, default=os.environ.get("MAX_COMPLETION_TOKENS", "16384"),
    )
    args = parser.parse_args()
    args.openai_base_url = args.openai_base_url.rstrip("/")
    args.embed_base_url = (args.embed_base_url or args.openai_base_url).rstrip("/")
    if not args.embed_api_key and args.embed_base_url == args.openai_base_url:
        args.embed_api_key = args.openai_api_key
    if not args.openai_api_key or not args.embed_api_key:
        parser.error("set OPENAI_API_KEY and, for a separate embedding endpoint, EMBED_API_KEY")
    if args.max_completion_tokens < 1:
        parser.error("--max-completion-tokens must be positive")

    try:
        run_server(lambda: HierarchicalServer((args.host, args.port), args.index_dir, args))
    except Exception as exc:
        parser.exit(1, f"Cannot serve Hierarchical index: {exc}\n")


if __name__ == "__main__":
    main()
