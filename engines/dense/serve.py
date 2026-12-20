"""Serve exact dense retrieval through the Natural RAG engine API."""

from contextlib import ExitStack
import fcntl
import logging
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

from natural_rag_evals.rest_api_rag.arguments import server_parser
from natural_rag_evals.rest_api_rag.index_manifest import (
    create_manifest, write_staging_json,
    INDEX_DONE,
    can_open_index,
    reset_index_dir,
    index_health,
)
from natural_rag_evals.rest_api_rag.passages import RERANK_CANDIDATES
from natural_rag_evals.rest_api_rag.protocol import validate_agent_description, validate_documents
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, parse_json, run_server

from natural_rag_evals.rest_api_rag.dense import (
    DenseIndex, DenseRetriever, OPENAI_URL, add_dense_arguments, validate_dense_arguments,
)
from components.hybrid import build_bm25, hybrid_search
from components.models import Models
from natural_rag_evals.agent_sandbox import Agents

# The image includes agent/components alongside serve.py. In the source
# checkout they live in the sibling agent engine.
sys.path.append(str(Path(__file__).resolve().parents[1]))
from agent.components.corpus import filename, write_documents
from agent.components.guide import build_guide


ENGINE_VERSION = "0.1.0"
LOG = logging.getLogger(__name__)


def answer_params(params, default_top_k):
    if not isinstance(params, dict) or params.keys() - {"top_k", "debug"}:
        raise ValueError("answer params must be an object with optional top_k and debug")
    top_k, debug = params.get("top_k", default_top_k), params.get("debug", False)
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if type(debug) is not bool:
        raise ValueError("debug must be a boolean")
    return top_k, debug


class DenseServer(EngineServer):
    def __init__(self, address, index_dir, settings, *, bm25_rrf=False):
        self.index_dir = index_dir
        self.index_path = index_dir / "index"
        self.staging_path = index_dir / "index.tmp"
        self.resources = ExitStack()
        self.index = None
        self.default_top_k = getattr(settings, "top_k", 10)
        self.rerank_candidates = getattr(settings, "rerank_candidates", RERANK_CANDIDATES)
        self.bm25_rrf = bm25_rrf
        self.bm25 = None
        self.guide_model = getattr(settings, "guide_model", None)
        self.guide = None
        self.agents = None
        super().__init__(address, bind_and_activate=False)
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            index_fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
            self.resources.callback(os.close, index_fd)
            fcntl.flock(index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if can_open_index(self.index_path, self.staging_path):
                manifest = parse_json((self.index_path / "manifest.json").read_bytes())
                if not self.guide_model or manifest.get("guide_model") == self.guide_model:
                    self.index = DenseIndex.load(self.index_path, manifest)
                    if self.guide_model:
                        self.guide = (self.index_dir / "llms.txt").read_bytes().decode()
                    if self.bm25_rrf:
                        self.bm25 = build_bm25(self.index.chunks)
            if self.guide_model:
                self.max_request_bytes = 1024**3
                self.agents = Agents(settings)
                self.resources.callback(self.agents.close)
            self.retriever = DenseRetriever(self.resources, settings)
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
            self.close_bm25()
            self.resources.close()

    def close_bm25(self):
        if self.bm25 is not None:
            self.bm25.close()
            self.bm25 = None

    def health(self):
        manifest = self.index.manifest if self.index is not None else None
        health = index_health("dense", manifest)
        if self.guide_model:
            health["accepts_text_path"] = True
        return health

    def build(self, request):
        params = request.get("params")
        if params != {}:
            raise ValueError("index params must be an empty object")
        agent_description = validate_agent_description(request.get("agent_description"))
        documents = validate_documents(request.get("documents"))
        if self.guide_model:
            paths = [filename(i, doc) for i, doc in enumerate(documents, 1)]
            if len(set(paths)) != len(paths):
                raise ValueError("duplicate document path")
        started = perf_counter()
        guide = None
        try:
            self.index = None
            self.guide = None
            self.close_bm25()
            reset_index_dir(self.index_dir)
            manifest = create_manifest(ENGINE_VERSION, params, documents)
            if agent_description is not None:
                manifest["agent_description"] = agent_description
            if self.guide_model:
                (self.index_dir / "docs").mkdir()
                write_documents(self.index_dir, documents, paths, mode="x")
                guide, trace = build_guide(self.models.settings, self.agents, agent_description)
                write_staging_json(self.models.settings.guide_trace, trace, mode="wb")
                (self.index_dir / "llms.txt").write_bytes(guide.encode())
                manifest.update(guide_model=self.guide_model, guide_usage=[s["usage"] for s in trace["steps"]])
            index = self.retriever.build(documents, manifest)
            if self.bm25_rrf:
                self.bm25 = build_bm25(index.chunks)
            self.staging_path.mkdir()
            try:
                index.save(self.staging_path)
                write_staging_json(self.staging_path / "manifest.json", manifest, mode="xb")
                self.staging_path.rename(self.index_path)
            except Exception:
                shutil.rmtree(self.staging_path)
                raise
            (self.index_dir / INDEX_DONE).touch(exist_ok=False)
        except Exception as exc:
            self.close_bm25()
            LOG.exception("Dense index build failed")
            raise APIError(500, "Dense index build failed; see server logs") from exc
        self.index = index
        self.guide = guide
        return {
            "index_id": manifest["index_id"], "count": len(documents),
            "index_seconds": perf_counter() - started,
        }

    def answer(self, request):
        top_k, debug = answer_params(request.get("params"), self.default_top_k)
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
            candidate_count = max(self.rerank_candidates, top_k) if rerank else top_k
            if self.bm25 is not None:
                matches = hybrid_search(self.bm25, self.retriever, self.index, question, candidate_count)
            else:
                matches = self.retriever.search(self.index, question, candidate_count)
            if rerank:
                matches = self.models.rerank(question, matches, top_k)
            answer = self.models.answer(
                question, matches, agent_description=self.index.manifest.get("agent_description"),
                guide=self.guide,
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
    add_dense_arguments(parser)
    parser.add_argument("--openai-base-url", default=os.environ.get("OPENAI_BASE_URL", OPENAI_URL))
    parser.add_argument("--openai-api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--answer-model", default=os.environ.get("ANSWER_MODEL", "gpt-4o-mini"))
    parser.add_argument("--rerank-model", help="Reranker served at /rerank on the generation API base URL")
    parser.add_argument("--top-k", type=int, default=10, help="Default number of passages for the answer")
    parser.add_argument("--rerank-candidates", type=int, default=RERANK_CANDIDATES,
                        help="Retrieval depth before reranking, raised to top_k if needed")
    parser.add_argument("--bm25-rrf", action="store_true", help="Fuse dense and BM25 candidates using RRF")
    parser.add_argument("--guide-model", help="Generate llms.txt with a Bash agent at index time")
    parser.add_argument("--guide-trace", type=Path, default=Path("/work/llms.debug.json"))
    parser.add_argument("--guide-steps", type=int, default=32)
    parser.set_defaults(tools=["bash"], model_timeout=120)
    args = parser.parse_args()
    args.openai_base_url = args.openai_base_url.rstrip("/")
    if not args.openai_api_key:
        parser.error("set OPENAI_API_KEY")
    validate_dense_arguments(parser, args)
    if args.top_k < 1 or args.rerank_candidates < 1:
        parser.error("--top-k and --rerank-candidates must be positive")
    if args.guide_model and args.guide_steps < 2:
        parser.error("guide generation requires >= 2 guide steps")

    def create_server():
        server = DenseServer((args.host, args.port), args.index_dir, args, bm25_rrf=args.bm25_rrf)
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
