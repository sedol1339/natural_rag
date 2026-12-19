"""Serve exact dense retrieval through the Natural RAG engine API."""

from contextlib import ExitStack
import fcntl
import logging
import os
from pathlib import Path
import shutil
from time import perf_counter

from natural_rag_evals.rest_api_rag.arguments import server_parser
from natural_rag_evals.rest_api_rag.index_manifest import (
    create_manifest,
    INDEX_DONE,
    can_open_index,
    reset_index_dir,
    index_health,
)
from natural_rag_evals.rest_api_rag.protocol import validate_agent_description, validate_documents
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, run_server

from components.models import Models, OPENAI_URL, QWEN_QUERY_PREFIX
from components.retrieval import DenseIndex, ENGINE_VERSION, TOKENIZER, split_documents


LOG = logging.getLogger(__name__)
RERANK_CANDIDATES = 30


def answer_params(params):
    if not isinstance(params, dict) or params.keys() - {"top_k", "debug"}:
        raise ValueError("answer params must be an object with optional top_k and debug")
    top_k, debug = params.get("top_k", 10), params.get("debug", False)
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if type(debug) is not bool:
        raise ValueError("debug must be a boolean")
    return top_k, debug


class DenseServer(EngineServer):
    def __init__(self, address, index_dir, settings):
        self.index_dir = index_dir
        self.index_path = index_dir / "index"
        self.staging_path = index_dir / "index.tmp"
        self.build_settings = {
            "embed_base_url": settings.embed_base_url,
            "embed_model": settings.embed_model,
            "embed_query_prefix": settings.embed_query_prefix,
            "tokenizer": TOKENIZER,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        }
        self.resources = ExitStack()
        self.index = None
        super().__init__(address, bind_and_activate=False)
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            index_fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
            self.resources.callback(os.close, index_fd)
            fcntl.flock(index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if can_open_index(self.index_path, self.staging_path):
                self.index = DenseIndex.load(self.index_path)
            self.models = Models(self.resources, settings)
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
        manifest = self.index.manifest if self.index is not None else None
        return index_health("dense", manifest)

    def build(self, request):
        params = request.get("params")
        if params != {}:
            raise ValueError("index params must be an empty object")
        agent_description = validate_agent_description(request.get("agent_description"))
        documents = validate_documents(request.get("documents"))
        started = perf_counter()
        try:
            self.index = None
            reset_index_dir(self.index_dir)
            chunks = split_documents(
                documents, self.build_settings["chunk_size"], self.build_settings["chunk_overlap"],
            )
            vectors = self.models.embed_chunks(chunks)
            manifest = create_manifest(ENGINE_VERSION, params, documents, build_settings=self.build_settings)
            if agent_description is not None:
                manifest["agent_description"] = agent_description
            index = DenseIndex(manifest, chunks, vectors)
            self.staging_path.mkdir()
            try:
                index.save(self.staging_path)
                self.staging_path.rename(self.index_path)
            except Exception:
                shutil.rmtree(self.staging_path)
                raise
            (self.index_dir / INDEX_DONE).touch(exist_ok=False)
        except Exception as exc:
            LOG.exception("Dense index build failed")
            raise APIError(500, "Dense index build failed; see server logs") from exc
        self.index = index
        return {
            "index_id": manifest["index_id"], "count": len(documents),
            "index_seconds": perf_counter() - started,
        }

    def answer(self, request):
        top_k, debug = answer_params(request.get("params"))
        if self.index is None:
            raise APIError(409, "no ready Dense index")
        if request.get("index_id") != self.index.manifest["index_id"]:
            raise APIError(409, "index_id does not match the open index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        started = perf_counter()
        try:
            rerank = self.models.settings.rerank_model is not None
            candidate_count = max(RERANK_CANDIDATES, top_k) if rerank else top_k
            matches = self.index.search(self.models.embed_question(question), candidate_count)
            if rerank:
                matches = self.models.rerank(question, matches, top_k)
            answer = self.models.answer(
                question, matches, agent_description=self.index.manifest.get("agent_description"),
            )
        except Exception as exc:
            LOG.exception("Dense answer failed")
            raise APIError(500, "Dense answer failed; see server logs") from exc
        result = {"answer": answer, "extra": {"context": matches}}
        if debug:
            result["extra"]["debug"] = {"answer_seconds": perf_counter() - started}
        return result


def main():
    parser = server_parser(__doc__)
    parser.add_argument("--port-file", type=Path, help="Write the bound port once the server is ready")
    parser.add_argument("--embed-base-url", default=os.environ.get("EMBED_BASE_URL", OPENAI_URL))
    parser.add_argument("--embed-api-key", default=os.environ.get("EMBED_API_KEY"))
    parser.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "text-embedding-3-small"))
    parser.add_argument("--embed-query-prefix", default=os.environ.get("EMBED_QUERY_PREFIX"))
    parser.add_argument("--openai-base-url", default=os.environ.get("OPENAI_BASE_URL", OPENAI_URL))
    parser.add_argument("--openai-api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--answer-model", default=os.environ.get("ANSWER_MODEL", "gpt-4o-mini"))
    parser.add_argument("--rerank-model", help="Reranker served at /rerank on the generation API base URL")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    args = parser.parse_args()
    args.embed_base_url = args.embed_base_url.rstrip("/")
    args.openai_base_url = args.openai_base_url.rstrip("/")
    if not args.embed_api_key and args.embed_base_url == args.openai_base_url:
        args.embed_api_key = args.openai_api_key
    if not args.embed_api_key or not args.openai_api_key:
        parser.error("set OPENAI_API_KEY and, for a separate embedding endpoint, EMBED_API_KEY")
    if args.embed_query_prefix is None:
        model = args.embed_model.rsplit("/", 1)[-1].lower().split(":", 1)[0]
        args.embed_query_prefix = QWEN_QUERY_PREFIX if model.startswith("qwen3-embedding") else ""
    if not 0 <= args.chunk_overlap < args.chunk_size or args.chunk_size < 8:
        parser.error("require chunk size >= 8 and 0 <= chunk overlap < chunk size")

    def create_server():
        server = DenseServer((args.host, args.port), args.index_dir, args)
        if args.port_file is not None:
            try:
                with args.port_file.open("x", encoding="utf-8") as file:
                    file.write(f"{server.server_port}\n")
            except BaseException:
                server.server_close()
                raise
        return server

    try:
        run_server(create_server)
    except Exception as exc:
        parser.exit(1, f"Cannot serve Dense index: {exc}\n")


if __name__ == "__main__":
    main()
