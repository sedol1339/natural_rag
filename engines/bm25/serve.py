"""Serve BM25 retrieval through the Natural RAG engine API."""

from contextlib import ExitStack
import fcntl
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from openai import OpenAI

from natural_rag_evals.rest_api_rag.arguments import server_parser
from natural_rag_evals.rest_api_rag.index_manifest import (
    INDEX_DONE,
    create_manifest,
    index_health,
    reset_index_dir,
    write_staging_json,
)
from natural_rag_evals.rest_api_rag.passages import (
    RERANK_CANDIDATES,
    answer_from_passages,
    rerank_passages,
)
from natural_rag_evals.rest_api_rag.protocol import validate_agent_description, validate_documents
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, parse_json, run_server

from components.corpus import document_paths, write_documents
from components.index import (
    DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP, build_index, search,
)


ENGINE_VERSION = "0.1.0"
LOG = logging.getLogger(__name__)


class BM25Server(EngineServer):
    max_request_bytes = 1024**3

    def __init__(self, options):
        self.options = options
        self.root = options.index_dir
        self.manifest_path = self.root / "manifest.json"
        self.database_path = self.root / "passages.sqlite3"
        self.done = self.root / INDEX_DONE
        self.manifest = None
        self.resources = ExitStack()
        super().__init__((options.host, options.port), bind_and_activate=False)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            index_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
            self.resources.callback(os.close, index_fd)
            fcntl.flock(index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.done.is_file():
                if not self.database_path.is_file():
                    raise ValueError("the BM25 index database is missing")
                self.manifest = parse_json(self.manifest_path.read_bytes())
            self.generator = self.resources.enter_context(
                OpenAI(base_url=options.openai_base_url, api_key=options.openai_api_key)
            )
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        try:
            super().server_close()
        finally:
            self.resources.close()

    def health(self):
        return dict(index_health("bm25", self.manifest), accepts_text_path=True)

    def build(self, request):
        if request.get("params") != {}:
            raise ValueError("index params must be an empty object")
        description = validate_agent_description(request.get("agent_description"))
        documents = validate_documents(request.get("documents"))
        paths = document_paths(documents)
        started = perf_counter()
        manifest = create_manifest(ENGINE_VERSION, {}, documents, agent_description=description)
        self.manifest = None
        try:
            reset_index_dir(self.root)
            with TemporaryDirectory(dir=self.root, prefix="index-") as directory:
                staging = Path(directory)
                database_path = staging / self.database_path.name
                manifest_path = staging / self.manifest_path.name
                (staging / "docs").mkdir()
                write_documents(staging, documents, paths, mode="x")
                settings = build_index(
                    database_path, documents,
                    self.options.chunk_size, self.options.chunk_overlap,
                )
                manifest.update(build_settings=settings, bm25_build_settings=settings)
                write_staging_json(manifest_path, manifest, mode="xb")
                (staging / "docs").replace(self.root / "docs")
                (staging / "catalog.jsonl").replace(self.root / "catalog.jsonl")
                database_path.replace(self.database_path)
                manifest_path.replace(self.manifest_path)
            self.done.touch(exist_ok=False)
        except Exception as exc:
            LOG.exception("BM25 index build failed")
            raise APIError(500, "BM25 index build failed; see server logs") from exc
        self.manifest = manifest
        return {
            "index_id": manifest["index_id"], "count": len(documents),
            "index_seconds": perf_counter() - started,
        }

    def answer(self, request):
        params = request.get("params")
        if not isinstance(params, dict) or params.keys() - {"top_k", "debug"}:
            raise ValueError("answer params must be an object with optional top_k and debug")
        top_k, debug = params.get("top_k", self.options.top_k), params.get("debug", False)
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if type(debug) is not bool:
            raise ValueError("debug must be a boolean")
        if self.manifest is None or request.get("index_id") != self.manifest["index_id"]:
            raise APIError(409, "missing or mismatched BM25 index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        started = perf_counter()
        try:
            rerank_model = self.options.rerank_model
            candidate_count = max(RERANK_CANDIDATES, top_k) if rerank_model else top_k
            matches = search(self.database_path, question, candidate_count)
            if rerank_model:
                matches = rerank_passages(self.generator, rerank_model, question, matches, top_k)
            answer = answer_from_passages(
                self.generator, self.options.answer_model, question, matches,
                agent_description=self.manifest.get("agent_description"),
            )
        except Exception as exc:
            LOG.exception("BM25 answer failed")
            raise APIError(500, "BM25 answer failed; see server logs") from exc
        result = {"answer": answer, "extra": {"context": matches}}
        if debug:
            result["extra"]["debug"] = {"answer_seconds": perf_counter() - started}
        return result


def main():
    parser = server_parser(__doc__)
    parser.add_argument("--openai-base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--openai-api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--answer-model", default=os.environ.get("ANSWER_MODEL", "gpt-4o-mini"))
    parser.add_argument("--rerank-model", help="Reranker served at /rerank on the generation API base URL")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    if not args.openai_api_key:
        parser.error("set OPENAI_API_KEY")
    if args.chunk_size < 8 or not 0 <= args.chunk_overlap < args.chunk_size:
        parser.error("require chunk size >= 8 and 0 <= chunk overlap < chunk size")
    if args.top_k < 1:
        parser.error("top-k must be positive")
    run_server(lambda: BM25Server(args))


if __name__ == "__main__":
    main()
