"""Serve one RAGU index over the Natural RAG HTTP API."""

import argparse
import asyncio
from dataclasses import dataclass, fields
import fcntl
from hashlib import file_digest, sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import distribution
import json
import logging
import os
from pathlib import Path
import re
import signal
from time import perf_counter
from uuid import uuid4

from context import context_payload
from ragu_runtime import add_model_arguments, open_models


LOG = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 16 * 1024 * 1024
DOCUMENT_FIELDS = {"id", "title", "text", "metadata"}


class APIError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Document:
    id: str
    text: str


def json_bytes(value):
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def parse_json(data):
    value = json.loads(data.decode("utf-8"))
    json_bytes(value)  # Reject non-finite numbers, including overflowing exponents.
    return value


def validate_documents(documents):
    if not isinstance(documents, list) or not documents:
        raise ValueError("documents must be a non-empty array")
    result = []
    seen = set()
    for document in documents:
        if not isinstance(document, dict) or document.keys() != DOCUMENT_FIELDS:
            raise ValueError("each document requires id, title, text and metadata")
        doc_id, text = document["id"], document["text"]
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("document id must be a non-empty string")
        if doc_id in seen:
            raise ValueError(f"duplicate document id: {doc_id}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"document {doc_id} has no text")
        if document["title"] is not None and not isinstance(document["title"], str):
            raise ValueError(f"document {doc_id} title must be a string or null")
        if not isinstance(document["metadata"], dict):
            raise ValueError(f"document {doc_id} metadata must be an object")
        result.append(Document(doc_id, text))
        seen.add(doc_id)
    return result


class RequestHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(30)
        super().setup()

    def respond(self, status, response):
        body = json_bytes(response)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/v1/health":
            self.respond(404, {"error": "unknown endpoint"})
            return
        try:
            health = self.server.health()
        except APIError as exc:
            self.respond(exc.status, {"error": str(exc)})
        else:
            self.respond(200, health)

    def do_POST(self):
        if self.path == "/v1/index":
            operation = self.server.build
        elif self.path == "/v1/answer":
            operation = self.server.answer
        else:
            self.respond(404, {"error": "unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_REQUEST_BYTES:
                raise APIError(413, f"request exceeds {MAX_REQUEST_BYTES} bytes")
            if length <= 0:
                raise ValueError("expected a JSON request body")
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("incomplete request body")
            request = parse_json(body)
            if not isinstance(request, dict):
                raise ValueError("request must be an object")
            response = operation(request)
        except APIError as exc:
            self.respond(exc.status, {"error": str(exc)})
        except (ValueError, RecursionError) as exc:
            self.respond(400, {"error": str(exc)})
        else:
            self.respond(200, response)


BUILD_DEFAULTS = {
    "simple_chunk_size": 2048,
    "simple_chunk_overlap": 0,
    "use_llm_summarization": True,
}
ANSWER_DEFAULTS = {
    "query_engine": "local",
    "qa_top_k": 20,
    "use_chunks": True,
    "use_summary": False,
    "short_answers": False,
    "always_answer": False,
    "reason_first": False,
    "context_budget": None,
    "save_context": True,
    "decision_constraint": "none",
    "decision_prompt": "default",
    "decision_stub": None,
    "decision_options": {},
}
DECISION_ENGINES = ("decision", "query_plan_decision")
QUERY_ENGINES = ("local", "naive", "query_plan", *DECISION_ENGINES)
DECISION_SETTINGS = ("decision_constraint", "decision_prompt", "decision_stub", "decision_options")


def merge_params(params, defaults, operation):
    if not isinstance(params, dict):
        raise ValueError(f"{operation} params must be an object")
    for name in sorted(params.keys() - defaults.keys()):
        raise ValueError(f"unknown {operation} parameter: {name}")
    return defaults | params


def build_params(params):
    options = merge_params(params, BUILD_DEFAULTS, "index")
    size, overlap = options["simple_chunk_size"], options["simple_chunk_overlap"]
    if type(size) is not int or size < 1:
        raise ValueError("simple_chunk_size must be a positive integer")
    if type(overlap) is not int or not 0 <= overlap < size:
        raise ValueError("simple_chunk_overlap must be an integer from zero to simple_chunk_size - 1")
    if type(options["use_llm_summarization"]) is not bool:
        raise ValueError("use_llm_summarization must be a boolean")
    return options


def validate_decision_options(params):
    from pydantic import TypeAdapter, ValidationError
    from ragu.search_engine.decision_search import DecisionParams

    allowed = {field.name: field.type for field in fields(DecisionParams)}
    # Common retrieval controls are supplied by the top-level answer settings.
    for name in ("top_k", "rerank_top_k", "use_summary", "use_chunks"):
        allowed.pop(name)
    if not isinstance(params, dict):
        raise ValueError("decision_options must be an object")
    for name, value in params.items():
        if name not in allowed:
            raise ValueError(f"unknown decision_options parameter: {name}")
        try:
            TypeAdapter(allowed[name]).validate_python(value, strict=True)
        except ValidationError as exc:
            raise ValueError(f"invalid decision_options parameter: {name}") from exc
    DecisionParams(**params)  # Upstream validates combinations of strategies.


def answer_params(params, decision_model_name):
    options = merge_params(params, ANSWER_DEFAULTS | {"debug": False}, "answer")
    if type(options["debug"]) is not bool:
        raise ValueError("debug must be a boolean")
    engine = options["query_engine"]
    if engine not in QUERY_ENGINES:
        raise ValueError(f"query_engine must be one of {', '.join(QUERY_ENGINES)}")
    for name, default in ANSWER_DEFAULTS.items():
        if type(default) is bool and type(options[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    for name in ("qa_top_k", "context_budget"):
        value = options[name]
        if name == "context_budget" and value is None:
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (options["always_answer"] or options["reason_first"]) and not options["short_answers"]:
        raise ValueError("always_answer and reason_first require short_answers")
    if engine == "naive" and any(name in params for name in ("use_chunks", "use_summary")):
        raise ValueError("naive does not accept use_chunks or use_summary")
    if engine in DECISION_ENGINES:
        stub = options["decision_stub"]
        if stub not in (None, "cosine"):
            raise ValueError("decision_stub must be cosine or null")
        if not stub and not decision_model_name:
            raise ValueError("decision engines require DECISION_MODEL_NAME or decision_stub=cosine")
        if options["decision_constraint"] not in ("none", "logit_bias", "allowed_token_ids"):
            raise ValueError("invalid decision_constraint")
        if options["decision_prompt"] not in ("default", "chain") or (
            stub and options["decision_prompt"] == "chain"
        ):
            raise ValueError("decision_prompt must be default or chain; cosine requires default")
        validate_decision_options(options["decision_options"])
    elif any(name in params for name in DECISION_SETTINGS):
        raise ValueError("decision options require a decision query engine")
    return options


def installed_version():
    package = distribution("graph-ragu")
    provenance = json.loads(package.read_text("direct_url.json") or "{}")
    revision = provenance.get("vcs_info", {}).get("commit_id")
    if not revision:
        raise ValueError("install the pinned RAGU revision from engines/ragu/uv.lock")
    return f"{package.version}+{revision}"


class RAGUServer(HTTPServer):
    # Every handler runs on the server thread. The runner keeps all RAGU model
    # calls, provider connections and rate limiters on the same event loop.
    timeout = 0.25

    def __init__(self, address, index_dir, settings):
        self.index_dir = index_dir
        self.storage_dir = index_dir / "storage"
        self.manifest_path = index_dir / "manifest.json"
        self.staging_path = index_dir / "manifest.json.tmp"
        self.settings = settings
        self.engine_version = installed_version()
        self.build_settings = {
            "builder_model": settings.builder_model_name,
            "embedding_model": settings.embedding_model_name,
            "embedding_dim": settings.embedding_dim,
        }
        self.runner = asyncio.Runner()
        self.index_fd = None
        self.manifest = None
        self.models = None
        self.pipeline = None
        self.variant = None
        super().__init__(address, RequestHandler, bind_and_activate=False)
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            self.index_fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
            fcntl.flock(self.index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.manifest_path.is_file() and not self.staging_path.exists():
                self.manifest = self.read_manifest()
                self.runner.run(self.open_index(self.manifest["params"]))
            elif any(index_dir.iterdir()):
                raise ValueError("incomplete or unmanaged RAGU index directory")
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        try:
            super().server_close()
            try:
                if self.pipeline is not None:
                    self.runner.run(self.close_pipeline())
            finally:
                if self.models is not None:
                    self.runner.run(self.models.close())
        finally:
            self.runner.close()
            if self.index_fd is not None:
                os.close(self.index_fd)
                self.index_fd = None

    def index_checksums(self):
        required = {"kv_chunks.json", "vdb_chunk.json", "knowledge_graph.gml", "vdb_entity.json"}
        missing = required - {path.name for path in self.storage_dir.iterdir() if path.is_file()}
        if missing:
            raise ValueError(f"missing RAGU index files: {', '.join(sorted(missing))}")
        checksums = {}
        for path in sorted(self.storage_dir.iterdir()):
            if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"invalid RAGU storage file: {path.name}")
            with path.open("rb") as file:
                checksums[path.name] = file_digest(file, "sha256").hexdigest()
        return checksums

    def read_manifest(self):
        manifest = parse_json(self.manifest_path.read_bytes())
        if not isinstance(manifest, dict):
            raise ValueError("invalid RAGU index manifest")
        if manifest.get("engine_version") != self.engine_version:
            raise ValueError("incompatible RAGU engine version")
        if manifest.get("build_settings") != self.build_settings:
            raise ValueError("RAGU index was created with different model settings")
        if build_params(manifest.get("params")) != manifest["params"]:
            raise ValueError("incomplete RAGU index parameters")
        for field, size in (("index_id", 32), ("corpus_fingerprint", 64)):
            value = manifest.get(field)
            if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{size}}}", value):
                raise ValueError(f"invalid index manifest field: {field}")
        ids = manifest.get("document_ids")
        if (
            not isinstance(ids, list) or not ids
            or any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("invalid index manifest document IDs")
        if manifest.get("files") != self.index_checksums():
            raise ValueError("RAGU index files do not match the manifest")
        return manifest

    def health(self):
        if self.manifest is None:
            if self.staging_path.exists():
                raise APIError(409, "RAGU index build is incomplete")
            return {"engine": "ragu", "state": "empty"}
        public_fields = ("index_id", "engine_version", "params", "corpus_fingerprint")
        return {
            "engine": "ragu",
            "state": "ready",
            **{name: self.manifest[name] for name in public_fields},
        }

    def make_pipeline(self, params, options, graph=None):
        from ragu_pipelines import RAGUPipeline

        decision_llm = None
        decision_model = None
        if options["query_engine"] in DECISION_ENGINES:
            if options["decision_stub"] == "cosine":
                from cosine_decision_model import CosineDecisionModel

                decision_model = CosineDecisionModel(self.models.embedder)
            else:
                decision_llm = self.models.decision
        return RAGUPipeline(
            language="english",
            index_dir=self.storage_dir,
            builder_llm=self.models.builder,
            assistant_llm=self.models.assistant,
            embedder=self.models.embedder,
            knowledge_graph=graph,
            chunker_name="simple",
            **params,
            qa_top_k=options["qa_top_k"],
            query_engine=options["query_engine"],
            query_use_chunks=options["use_chunks"],
            query_use_summary=options["use_summary"],
            short_answers=options["short_answers"],
            no_abstain=options["always_answer"],
            reason_first=options["reason_first"],
            max_context_length=options["context_budget"],
            decision_llm=decision_llm,
            decision_model=decision_model,
            decision_constraint=options["decision_constraint"],
            decision_prompt=options["decision_prompt"],
            decision_options=options["decision_options"],
        )

    async def open_index(self, params):
        if self.models is None:
            self.models = open_models(self.settings)
        self.pipeline = self.make_pipeline(params, ANSWER_DEFAULTS)
        self.variant = ANSWER_DEFAULTS

    async def close_pipeline(self):
        pipeline, self.pipeline = self.pipeline, None
        await pipeline.knowledge_graph.index.close()

    async def build_and_verify(self, params, documents):
        await self.open_index(params)
        try:
            started = perf_counter()
            await self.pipeline.a_build_index(documents)
            seconds = perf_counter() - started
            # RAGU deduplicates chunks by content across documents. Compare the
            # expected chunk set after deduplication, not the upstream doc IDs.
            expected = {chunk.id for chunk in self.pipeline.chunker.split([doc.text for doc in documents])}
        finally:
            await self.close_pipeline()
        checksums = self.index_checksums()
        await self.open_index(params)
        index = self.pipeline.knowledge_graph.index
        if not expected or set(await index.chunks_kv_storage.all_keys()) != expected:
            raise ValueError("RAGU did not persist every chunk in the corpus")
        consistency = await index.check_consistency()
        if not consistency.is_consistent:
            raise ValueError(consistency.to_text())
        return seconds, checksums

    def build(self, request):
        if self.manifest is not None or any(self.index_dir.iterdir()):
            raise APIError(409, "index directory already contains data")
        params = build_params(request.get("params"))
        documents = request.get("documents")
        input_documents = validate_documents(documents)
        manifest = {
            "index_id": uuid4().hex,
            "engine_version": self.engine_version,
            "params": params,
            "build_settings": self.build_settings,
            "corpus_fingerprint": sha256(json_bytes(documents)).hexdigest(),
            "document_ids": [doc.id for doc in input_documents],
        }
        try:
            self.staging_path.touch(exist_ok=False)
            manifest["index_seconds"], manifest["files"] = self.runner.run(
                self.build_and_verify(params, input_documents)
            )
            with self.staging_path.open("wb") as file:
                file.write(json_bytes(manifest))
                file.flush()
                os.fsync(file.fileno())
            self.staging_path.replace(self.manifest_path)
            os.fsync(self.index_fd)
        except Exception as exc:
            LOG.exception("RAGU index build failed")
            raise APIError(500, "RAGU index build failed; see server logs") from exc
        self.manifest = manifest
        return {
            "index_id": manifest["index_id"], "count": len(input_documents),
            "index_seconds": manifest["index_seconds"],
        }

    async def generate(self, question, options, *, debug):
        # Retrieval engines and prompts can change while the opened graph and
        # model clients stay in memory. Keep only the most recent variant.
        if self.variant != options:
            self.pipeline = self.make_pipeline(
                self.manifest["params"], options, self.pipeline.knowledge_graph,
            )
            self.variant = options
        answer, retrieval = await self.pipeline.a_generate_answer(question, allow_placeholder=False)
        response = {"answer": answer}
        if options["save_context"] or debug:
            context = context_payload(self.pipeline, retrieval, self.pipeline.last_answer_seconds)
            if options["save_context"]:
                response["context"] = context
            if debug:
                response["debug"] = {
                    "fragments": context["context"],
                    "answer_seconds": context["answer_seconds"],
                    "metrics": context["metrics"],
                }
        return response

    def answer(self, request):
        options = answer_params(request.get("params"), self.settings.decision_model_name)
        debug = options.pop("debug")
        if self.manifest is None:
            raise APIError(409, "no ready RAGU index")
        if request.get("index_id") != self.manifest["index_id"]:
            raise APIError(409, "index_id does not match the open index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        try:
            response = self.runner.run(self.generate(question, options, debug=debug))
            json_bytes(response)
            return response
        except Exception as exc:
            LOG.exception("RAGU answer failed")
            raise APIError(500, "RAGU answer failed; see server logs") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--decision-model-name", default=os.environ.get("DECISION_MODEL_NAME"))
    add_model_arguments(parser, llm_cache=None, debug_cache=None)
    args = parser.parse_args()
    args.index_dir = args.index_dir.resolve()
    if not args.openai_api_key:
        parser.error("OPENAI_API_KEY is required")
    if args.embedding_dim < 1 or args.embed_batch_size < 1:
        parser.error("embedding dimension and batch size must be positive")
    for cache in (args.llm_cache, args.llm_debug_cache):
        if cache and Path(cache).resolve().is_relative_to(args.index_dir):
            parser.error("model caches must be outside the index directory")

    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        with RAGUServer((args.host, args.port), args.index_dir, args) as server:
            while not stopping:
                server.handle_request()
    except Exception as exc:
        parser.exit(1, f"RAGU server failed: {exc}\n")


if __name__ == "__main__":
    main()
