"""Serve one RAGU index over the Natural RAG HTTP API."""

import asyncio
from dataclasses import dataclass, fields
import fcntl
from importlib.metadata import distribution
import json
import logging
import os
from pathlib import Path
import sys
from time import perf_counter

from natural_rag_evals.rest_api_rag.arguments import server_parser
from natural_rag_evals.rest_api_rag.index_manifest import (
    create_manifest,
    INDEX_DONE,
    can_open_index,
    reset_index_dir,
    index_file_checksums,
    index_health,
    validate_manifest_document_ids,
    validate_manifest_identifiers,
    write_staging_json,
)
from natural_rag_evals.rest_api_rag.protocol import (
    json_bytes,
    validate_agent_description,
    validate_documents,
)
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, parse_json, run_server

from components.context import context_payload
from components.ragu_runtime import add_model_arguments, open_models


LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Document:
    id: str
    text: str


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


def merge_params(params, defaults, operation, configured=None):
    if not isinstance(params, dict):
        raise ValueError(f"{operation} params must be an object")
    for name in sorted(params.keys() - defaults.keys()):
        raise ValueError(f"unknown {operation} parameter: {name}")
    return defaults | (configured or {}) | params


def build_params(params, configured=None):
    options = merge_params(params, BUILD_DEFAULTS, "index", configured)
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


def answer_params(params, decision_model_name, configured=None):
    options = merge_params(params, ANSWER_DEFAULTS | {"debug": False}, "answer", configured)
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


class RAGUServer(EngineServer):
    # Every handler runs on the server thread. The runner keeps all RAGU model
    # calls, provider connections and rate limiters on the same event loop.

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
        super().__init__(address, bind_and_activate=False)
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            self.index_fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
            fcntl.flock(self.index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if can_open_index(self.manifest_path, self.staging_path):
                self.manifest = self.read_manifest()
                self.runner.run(self.open_index(
                    self.manifest["params"], self.manifest.get("agent_description"),
                ))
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
        return index_file_checksums(
            self.storage_dir, (path.name for path in sorted(self.storage_dir.iterdir())),
            invalid_file="invalid RAGU storage file",
            reject_symlinks=True,
        )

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
        validate_manifest_identifiers(manifest)
        validate_manifest_document_ids(manifest.get("document_ids"))
        validate_agent_description(manifest.get("agent_description"))
        if manifest.get("files") != self.index_checksums():
            raise ValueError("RAGU index files do not match the manifest")
        return manifest

    def health(self):
        return index_health("ragu", self.manifest)

    def make_pipeline(self, params, options, graph=None, *, agent_description=None):
        from components.ragu_pipelines import RAGUPipeline

        decision_llm = None
        decision_model = None
        if options["query_engine"] in DECISION_ENGINES:
            if options["decision_stub"] == "cosine":
                from components.cosine_decision_model import CosineDecisionModel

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
            no_abstain=options["always_answer"],
            reason_first=options["reason_first"],
            max_context_length=options["context_budget"],
            decision_llm=decision_llm,
            decision_model=decision_model,
            decision_constraint=options["decision_constraint"],
            decision_prompt=options["decision_prompt"],
            decision_options=options["decision_options"],
            agent_description=agent_description,
        )

    async def open_index(self, params, agent_description=None):
        if self.models is None:
            self.models = open_models(self.settings)
        self.pipeline = self.make_pipeline(
            params, ANSWER_DEFAULTS, agent_description=agent_description,
        )
        self.variant = ANSWER_DEFAULTS

    async def close_pipeline(self):
        pipeline, self.pipeline = self.pipeline, None
        await pipeline.knowledge_graph.index.close()

    async def build_and_verify(self, params, documents, agent_description):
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
        await self.open_index(params, agent_description)
        index = self.pipeline.knowledge_graph.index
        if not expected or set(await index.chunks_kv_storage.all_keys()) != expected:
            raise ValueError("RAGU did not persist every chunk in the corpus")
        consistency = await index.check_consistency()
        if not consistency.is_consistent:
            raise ValueError(consistency.to_text())
        return seconds, checksums

    def build(self, request):
        params = build_params(request.get("params"), self.settings.index_params)
        agent_description = validate_agent_description(request.get("agent_description"))
        documents = request.get("documents")
        input_documents = [Document(doc["id"], doc["text"]) for doc in validate_documents(documents)]
        manifest = create_manifest(
            self.engine_version, params, documents,
            build_settings=self.build_settings, document_ids=[doc.id for doc in input_documents],
        )
        if agent_description is not None:
            manifest["agent_description"] = agent_description
        try:
            self.manifest = None
            if self.pipeline is not None:
                self.runner.run(self.close_pipeline())
            reset_index_dir(self.index_dir)
            self.staging_path.touch(exist_ok=False)
            manifest["index_seconds"], manifest["files"] = self.runner.run(
                self.build_and_verify(params, input_documents, agent_description)
            )
            write_staging_json(self.staging_path, manifest)
            self.staging_path.replace(self.manifest_path)
            os.fsync(self.index_fd)
            (self.index_dir / INDEX_DONE).touch(exist_ok=False)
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
                agent_description=self.manifest.get("agent_description"),
            )
            self.variant = options
        answer, retrieval = await self.pipeline.a_generate_answer(question, allow_placeholder=False)
        response = {"answer": answer}
        if options["save_context"] or debug:
            context = context_payload(self.pipeline, retrieval, self.pipeline.last_answer_seconds)
            extra = dict(context) if options["save_context"] else {}
            if debug:
                extra["debug"] = {
                    "fragments": context["context"],
                    "answer_seconds": context["answer_seconds"],
                    "metrics": context["metrics"],
                }
            response["extra"] = extra
        return response

    def answer(self, request):
        options = answer_params(request.get("params"), self.settings.decision_model_name,
                                self.settings.query_params)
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
    parser = server_parser(__doc__)
    parser.add_argument("--log-level", type=str.upper, default="DEBUG",
                        choices=("TRACE", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
                        help="Minimum level for RAGU logs on stdout")
    parser.add_argument("--index-params", type=json.loads, default="{}",
                        help="Default index parameters as a JSON object")
    parser.add_argument("--query-params", type=json.loads, default="{}",
                        help="Default answer parameters as a JSON object")
    parser.add_argument("--port-file", type=Path, help="Write the bound port once the server is ready")
    parser.add_argument("--decision-model-name", default=os.environ.get("DECISION_MODEL_NAME"))
    add_model_arguments(parser, llm_cache=None, debug_cache=None)
    args = parser.parse_args()
    try:
        build_params(args.index_params)
        answer_params(args.query_params, args.decision_model_name)
    except ValueError as exc:
        parser.error(str(exc))
    args.index_dir = args.index_dir.resolve()
    if not args.openai_api_key:
        parser.error("OPENAI_API_KEY is required")
    if args.embedding_dim < 1 or args.embed_batch_size < 1:
        parser.error("embedding dimension and batch size must be positive")
    for cache in (args.llm_cache, args.llm_debug_cache):
        if cache and Path(cache).resolve().is_relative_to(args.index_dir):
            parser.error("model caches must be outside the index directory")

    from ragu.common.logger import logger

    logger.remove()
    logger.add(sys.stdout, level=args.log_level, diagnose=False)

    def create_server():
        server = RAGUServer((args.host, args.port), args.index_dir, args)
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
        parser.exit(1, f"RAGU server failed: {exc}\n")


if __name__ == "__main__":
    main()
