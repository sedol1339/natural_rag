"""Serve BM25 retrieval through the Natural RAG engine API."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from components.passages_api import answer_params, index_inputs, passage_question, passage_response
from components.retrieval.arguments import add_answer_arguments, add_chunk_arguments, validate_chunks
from components.retrieval.bm25 import build_index, search
from components.retrieval.hybrid import RERANK_CANDIDATES
from components.retrieval.models import Models
from components.retrieval.sources import retrieval_health
from natural_rag.rest_api_rag.arguments import server_parser
from natural_rag.rest_api_rag.index_manifest import (
    INDEX_DONE, create_manifest, lock_index_dir, reset_index_dir, write_staging_json,
)
from natural_rag.rest_api_rag.server import APIError, EngineServer, parse_json, run_server


ENGINE_VERSION = "0.1.0"
LOG = logging.getLogger(__name__)


class BM25Server(EngineServer):
    max_request_bytes = 1024**3

    def __init__(self, options):
        self.options = options
        self.root = options.index_dir
        self.manifest_path = self.root / "manifest.json"
        self.done = self.root / INDEX_DONE
        self.manifest = None
        super().__init__((options.host, options.port), bind_and_activate=False)
        with self.startup() as resources:
            resources.enter_context(lock_index_dir(self.root))
            if self.done.is_file():
                self.manifest = parse_json(self.manifest_path.read_bytes())
                if not self.database_path.is_file():
                    raise ValueError("the BM25 index database is missing")
            self.models = Models(resources, options)

    @property
    def database_path(self):
        # Combined agent indexes store BM25 alongside the dense chunks.
        if self.manifest and "retrieval_fingerprint" in self.manifest:
            return self.root / "index" / "passages.sqlite3"
        return self.root / "passages.sqlite3"

    def health(self):
        return retrieval_health("bm25", self.manifest)

    def build(self, request):
        documents, description = index_inputs(request)
        started = perf_counter()
        manifest = create_manifest(ENGINE_VERSION, {}, documents, agent_description=description)
        self.manifest = None
        try:
            reset_index_dir(self.root)
            with TemporaryDirectory(dir=self.root, prefix="index-") as directory:
                staging = Path(directory)
                database_path = staging / self.database_path.name
                manifest_path = staging / self.manifest_path.name
                settings = build_index(
                    database_path, documents,
                    self.options.chunk_size, self.options.chunk_overlap,
                )
                manifest.update(build_settings=settings, bm25_build_settings=settings)
                write_staging_json(manifest_path, manifest, mode="xb")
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
        top_k, debug = answer_params(request.get("params"), self.options.top_k)
        question = passage_question(request, self.manifest, "missing or mismatched BM25 index")
        started = perf_counter()
        try:
            rerank_model = self.options.rerank_model
            candidate_count = max(RERANK_CANDIDATES, top_k) if rerank_model else top_k
            matches = search(self.database_path, question, candidate_count)
            if rerank_model:
                matches = self.models.rerank(question, matches, top_k)
            answer = self.models.answer(
                question, matches,
                agent_description=self.manifest.get("agent_description"),
            )
        except Exception as exc:
            LOG.exception("BM25 answer failed")
            raise APIError(500, "BM25 answer failed; see server logs") from exc
        return passage_response(answer, matches, debug, started)


def main(argv):
    parser = server_parser(__doc__)
    add_answer_arguments(parser)
    add_chunk_arguments(parser)
    args = parser.parse_args(argv)
    if not args.openai_api_key:
        parser.error("set OPENAI_API_KEY")
    validate_chunks(parser, args)
    if args.top_k < 1:
        parser.error("top-k must be positive")
    run_server(lambda: BM25Server(args))
