"""Serve one NanoGraphRAG index over the Natural RAG HTTP API."""

from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
from importlib.metadata import version
import json
import logging
import os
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
from natural_rag_evals.rest_api_rag.protocol import validate_agent_description, validate_documents
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, parse_json, run_server

from components.nano_graphrag_runtime import (
    DEFAULT_QUERY_MODE, QUERY_MODES, ModelSettings, add_model_arguments, open_pipeline,
)


LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Document:
    id: str
    text: str


def validate_params(params, operation):
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    allowed = {"query_mode", "debug"} if operation == "answer" else set()
    for name in params.keys() - allowed:
        raise ValueError(f"unknown {operation} parameter: {name}")
    if operation == "answer" and params.get("query_mode", DEFAULT_QUERY_MODE) not in QUERY_MODES:
        raise ValueError("query_mode must be local, global or naive")
    if type(params.get("debug", False)) is not bool:
        raise ValueError("debug must be a boolean")


class NanoGraphRAGServer(EngineServer):
    # HTTPServer runs startup, each request and shutdown in one thread, so
    # the pipeline's event loop never moves between threads.

    def __init__(self, address, index_dir, settings, engine_version):
        self.index_dir = index_dir
        self.storage_dir = index_dir / "storage"
        self.manifest_path = index_dir / "manifest.json"
        self.staging_path = index_dir / "manifest.json.tmp"
        self.engine_version = engine_version
        self.build_settings = {
            "llm_model": settings.llm_model,
            "embed_model": settings.embed_model,
            "embedding_dim": settings.embedding_dim,
        }
        self.settings = settings
        self.pipeline_context = ExitStack()
        self.manifest = None
        self.pipeline = None
        self.index_fd = None
        super().__init__(address, bind_and_activate=False)
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            self.index_fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
            fcntl.flock(self.index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if can_open_index(self.manifest_path, self.staging_path):
                self.manifest = self.read_manifest()
                self.pipeline = self.pipeline_context.enter_context(self.open_pipeline(self.manifest))
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        try:
            super().server_close()
            self.pipeline_context.close()
            self.pipeline = None
        finally:
            if self.index_fd is not None:
                os.close(self.index_fd)
                self.index_fd = None

    def index_checksums(self):
        # GraphRAG can create empty stores after a missing file. Validate
        # persisted data before opening it. The LLM cache can change on query.
        expected = {
            "graph_chunk_entity_relation.graphml",
            "kv_store_full_docs.json",
            "kv_store_text_chunks.json",
            "kv_store_community_reports.json",
            "vdb_chunks.json",
            "vdb_entities.json",
        }
        return index_file_checksums(
            self.storage_dir, sorted(expected),
            invalid_file="invalid NanoGraphRAG storage file",
        )

    def check_corpus(self, documents):
        from nano_graphrag._utils import compute_mdhash_id

        expected = {
            compute_mdhash_id(doc.text.strip(), prefix="doc-"): {"content": doc.text.strip()}
            for doc in documents
        }
        full_docs = json.loads((self.storage_dir / "kv_store_full_docs.json").read_bytes())
        if full_docs != expected:
            raise ValueError("NanoGraphRAG did not persist every document in the corpus")
        chunks = json.loads((self.storage_dir / "kv_store_text_chunks.json").read_bytes())
        reports = json.loads((self.storage_dir / "kv_store_community_reports.json").read_bytes())
        if not chunks or not reports:
            raise ValueError("NanoGraphRAG persisted empty chunks or community reports")
        for name in ("vdb_chunks.json", "vdb_entities.json"):
            storage = json.loads((self.storage_dir / name).read_bytes())
            if not storage.get("data") or storage.get("embedding_dim") != self.settings.embedding_dim:
                raise ValueError(f"NanoGraphRAG persisted an invalid {name}")
            if name == "vdb_chunks.json" and {row["__id__"] for row in storage["data"]} != chunks.keys():
                raise ValueError("NanoGraphRAG chunk vectors differ from the saved text chunks")

    def open_pipeline(self, manifest=None):
        return open_pipeline(
            self.storage_dir, self.settings, enable_naive_rag=True,
            agent_description=manifest.get("agent_description") if manifest is not None else None,
        )

    def read_manifest(self):
        manifest = parse_json(self.manifest_path.read_bytes())
        if not isinstance(manifest, dict):
            raise ValueError("invalid NanoGraphRAG index manifest")
        if manifest.get("engine_version") != self.engine_version:
            raise ValueError("incompatible NanoGraphRAG version")
        if manifest.get("build_settings") != self.build_settings:
            raise ValueError("NanoGraphRAG index was created with different model settings")
        validate_params(manifest.get("params"), "index")
        validate_manifest_identifiers(manifest)
        validate_manifest_document_ids(manifest.get("document_ids"))
        validate_agent_description(manifest.get("agent_description"))
        if manifest.get("files") != self.index_checksums():
            raise ValueError("NanoGraphRAG index files do not match the manifest")
        return manifest

    def health(self):
        return index_health("nano_graphrag", self.manifest)

    def build(self, request):
        params = request.get("params")
        documents = request.get("documents")
        validate_params(params, "index")
        agent_description = validate_agent_description(request.get("agent_description"))
        input_documents = [Document(doc["id"], doc["text"]) for doc in validate_documents(documents)]
        manifest = create_manifest(
            self.engine_version, params, documents,
            build_settings=self.build_settings, document_ids=[doc.id for doc in input_documents],
        )
        if agent_description is not None:
            manifest["agent_description"] = agent_description
        try:
            self.manifest = None
            self.pipeline_context.close()
            self.pipeline = None
            reset_index_dir(self.index_dir)
            self.staging_path.touch(exist_ok=False)
            with self.open_pipeline() as pipeline:
                started = perf_counter()
                pipeline.build_index(input_documents)
                index_seconds = perf_counter() - started
            del pipeline  # Release the in-memory index before reopening from disk.
            manifest["files"] = self.index_checksums()
            self.check_corpus(input_documents)
            self.pipeline = self.pipeline_context.enter_context(self.open_pipeline(manifest))
            write_staging_json(self.staging_path, manifest)
            self.staging_path.replace(self.manifest_path)
            (self.index_dir / INDEX_DONE).touch(exist_ok=False)
        except Exception as exc:
            LOG.exception("NanoGraphRAG index build failed")
            raise APIError(500, "NanoGraphRAG index build failed; see server logs") from exc
        self.manifest = manifest
        LOG.info("NanoGraphRAG index ready: %d documents, %.1fs", len(input_documents), index_seconds)
        return {
            "index_id": manifest["index_id"], "count": len(input_documents),
            "index_seconds": index_seconds,
        }

    def answer(self, request):
        validate_params(request.get("params"), "answer")
        if self.manifest is None:
            raise APIError(409, "no ready NanoGraphRAG index")
        if request.get("index_id") != self.manifest["index_id"]:
            raise APIError(409, "index_id does not match the open index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        query_mode = request["params"].get("query_mode", DEFAULT_QUERY_MODE)
        debug = request["params"].get("debug", False)
        started = perf_counter()
        try:
            if self.pipeline is None:
                self.pipeline = self.pipeline_context.enter_context(self.open_pipeline(self.manifest))
            answer, retrieval = self.pipeline.generate_answer(
                question, query_mode=query_mode, include_context=debug,
            )
            if not isinstance(answer, str):
                raise TypeError("expected a string from NanoGraphRAG")
        except Exception as exc:
            LOG.exception("NanoGraphRAG answer failed")
            # The upstream async limiter can lose a slot when a model call
            # raises. Reload on the next answer to reset its counters.
            self.pipeline = None
            try:
                self.pipeline_context.close()
            except Exception:
                LOG.exception("Failed to close NanoGraphRAG after an answer error")
            raise APIError(500, "NanoGraphRAG answer failed; see server logs") from exc
        result = {"answer": answer}
        if debug:
            result["extra"] = {"answer_seconds": perf_counter() - started}
            if retrieval:
                result["extra"]["fragments"] = [retrieval] if isinstance(retrieval, str) else retrieval
        return result


def main():
    parser = server_parser(__doc__)
    add_model_arguments(parser)
    args = parser.parse_args()
    try:
        run_server(
            lambda: NanoGraphRAGServer(
                (args.host, args.port), args.index_dir, ModelSettings.from_args(args), version("nano-graphrag")
            )
        )
    except Exception as exc:
        parser.exit(1, f"NanoGraphRAG server failed: {exc}\n")


if __name__ == "__main__":
    main()
