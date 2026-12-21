"""Serve exact dense retrieval through the Natural RAG engine API."""

from contextlib import ExitStack, closing
import fcntl
import logging
import os
from pathlib import Path
import shutil
import sqlite3
from time import perf_counter

from natural_rag_evals.rest_api_rag.arguments import server_parser
from natural_rag_evals.rest_api_rag.bm25 import index_passages
from natural_rag_evals.rest_api_rag.index_manifest import (
    create_manifest, write_staging_json,
    INDEX_DONE,
    can_open_index,
    reset_index_dir,
    index_health,
)
from natural_rag_evals.rest_api_rag.passages import RERANK_CANDIDATES
from natural_rag_evals.rest_api_rag.protocol import fingerprint, validate_agent_description, validate_documents
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, parse_json, run_server

from natural_rag_evals.rest_api_rag.dense import (
    DenseIndex, DenseRetriever, OPENAI_URL, add_dense_arguments, validate_dense_arguments,
)
from natural_rag_evals.rest_api_rag.corpus import read_documents
from components.hybrid import open_bm25, open_bm25_database, hybrid_search
from components.models import Models
from components.sources import compatible_manifest, load_guide, retrieval_fingerprint


ENGINE_VERSION = "0.1.0"
LOG = logging.getLogger(__name__)


def load_roc_corpus(plain_dir, roc_dir, manifest):
    plain = compatible_manifest(plain_dir, manifest)
    roc = compatible_manifest(roc_dir, plain)
    originals = read_documents(plain_dir)
    if retrieval_fingerprint(originals) != manifest["corpus_fingerprint"]:
        raise ValueError("Plain documents do not match the dataset")
    summaries = read_documents(roc_dir)
    if (roc.get("roc_documents") != len(summaries)
            or any(doc["metadata"].get("generated_by") != "roc" for doc in summaries)):
        raise ValueError("Invalid ROC summaries")
    documents = validate_documents(originals + summaries)
    # Keep corpus_fingerprint tied to the benchmark for health checks and index reuse.
    manifest.update(index_sources={"plain": plain["index_id"], "roc": roc["index_id"]},
                    roc_documents=len(summaries), indexed_corpus_fingerprint=fingerprint(documents))
    return documents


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
    def __init__(self, address, index_dir, settings):
        self.index_dir = index_dir
        self.index_path = index_dir / "index"
        self.staging_path = index_dir / "index.tmp"
        self.resources = ExitStack()
        self.index = None
        self.default_top_k = getattr(settings, "top_k", 10)
        self.rerank_candidates = getattr(settings, "rerank_candidates", RERANK_CANDIDATES)
        self.bm25 = None
        self.build_bm25 = getattr(settings, "build_bm25", False)
        self.no_description = settings.no_description
        self.guide = None
        self.plain_dir = getattr(settings, "plain_dir", None)
        self.roc_dir = getattr(settings, "roc_dir", None)
        super().__init__(address, bind_and_activate=False)
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            index_fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
            self.resources.callback(os.close, index_fd)
            fcntl.flock(index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if can_open_index(self.index_path, self.staging_path):
                manifest = parse_json((self.index_path / "manifest.json").read_bytes())
                self.index = DenseIndex.load(self.index_path, manifest)
                if settings.guide_dir:
                    self.guide = load_guide(settings.guide_dir, manifest)
                if settings.bm25_dir:
                    self.bm25 = open_bm25(settings.bm25_dir, manifest)
                elif self.build_bm25:
                    self.bm25 = open_bm25_database(self.index_path / "passages.sqlite3")
            self.retriever = DenseRetriever(self.resources, settings)
            if self.index and any(
                manifest["build_settings"][key] != value
                for key, value in self.retriever.build_settings.items() if key != "embed_base_url"
            ):
                raise ValueError("Incompatible dense settings")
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
        return index_health("dense", manifest)

    def build(self, request):
        params = request.get("params")
        if params != {}:
            raise ValueError("index params must be an empty object")
        agent_description = validate_agent_description(request.get("agent_description"))
        documents = validate_documents(request.get("documents"))
        started = perf_counter()
        manifest = create_manifest(ENGINE_VERSION, params, documents)
        if self.roc_dir:
            try:
                documents = load_roc_corpus(self.plain_dir, self.roc_dir, manifest)
            except (OSError, KeyError) as exc:
                raise ValueError(f"Cannot read Dense build inputs: {exc}") from exc
        try:
            self.index = None
            self.guide = None
            self.close_bm25()
            reset_index_dir(self.index_dir)
            if agent_description is not None:
                manifest["agent_description"] = agent_description
            index = self.retriever.build(documents, manifest)
            self.staging_path.mkdir()
            try:
                index.save(self.staging_path)
                if self.build_bm25:
                    with closing(sqlite3.connect(self.staging_path / "passages.sqlite3")) as db:
                        index_passages(db, index.chunks)
                write_staging_json(self.staging_path / "manifest.json", manifest, mode="xb")
                self.staging_path.rename(self.index_path)
            except Exception:
                shutil.rmtree(self.staging_path)
                raise
            if self.build_bm25:
                self.bm25 = open_bm25_database(self.index_path / "passages.sqlite3")
            (self.index_dir / INDEX_DONE).touch(exist_ok=False)
        except Exception as exc:
            self.close_bm25()
            LOG.exception("Dense index build failed")
            raise APIError(500, "Dense index build failed; see server logs") from exc
        self.index = index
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
                question, matches, agent_description=None if self.no_description else self.index.manifest.get("agent_description"),
                guide=self.guide,
            )
        except Exception as exc:
            LOG.exception("Dense answer failed")
            raise APIError(500, "Dense answer failed; see server logs") from exc
        result = {"answer": answer, "extra": {"context": matches}}
        if debug:
            result["extra"]["debug"] = {"answer_seconds": perf_counter() - started}
        return result


def main(argv):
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
    bm25 = parser.add_mutually_exclusive_group()
    bm25.add_argument("--bm25-dir", type=Path)
    bm25.add_argument("--build-bm25", action="store_true", help="Build BM25 over the dense chunks in the same index")
    parser.add_argument("--guide-dir", type=Path)
    parser.add_argument("--plain-dir", type=Path, help="Original documents for a Dense build with ROC")
    parser.add_argument("--roc-dir", type=Path, help="Generated summaries for a Dense build with ROC")
    parser.add_argument("--no-description", action="store_true")
    args = parser.parse_args(argv)
    args.openai_base_url = args.openai_base_url.rstrip("/")
    if not args.openai_api_key:
        parser.error("set OPENAI_API_KEY")
    validate_dense_arguments(parser, args)
    if bool(args.plain_dir) != bool(args.roc_dir):
        parser.error("--plain-dir and --roc-dir must be used together")
    if args.roc_dir:
        output = args.index_dir.resolve()
        for root in (args.plain_dir.resolve(), args.roc_dir.resolve()):
            if output.is_relative_to(root) or root.is_relative_to(output):
                parser.error("--index-dir must be separate from the input directories")
    if args.top_k < 1 or args.rerank_candidates < 1:
        parser.error("--top-k and --rerank-candidates must be positive")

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
