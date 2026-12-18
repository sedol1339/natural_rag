"""Serve one FastGraphRAG index over the Natural RAG HTTP API."""

from dataclasses import dataclass
import fcntl
from importlib.metadata import version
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

from components.fast_graphrag_runtime import ModelSettings, add_model_arguments, open_pipeline


LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Document:
    id: str
    text: str


def validate_params(params, operation):
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    unknown = params.keys() - ({"debug"} if operation == "answer" else set())
    if unknown:
        raise ValueError(f"unknown {operation} parameter: {min(unknown)}")
    if type(params.get("debug", False)) is not bool:
        raise ValueError("debug must be a boolean")


class FastGraphRAGServer(EngineServer):
    # HTTPServer runs startup, each request and shutdown in one thread, so
    # the pipeline's event loop never moves between threads.

    def __init__(self, address, index_dir, settings, engine_version, pipeline_factory=open_pipeline):
        self.index_dir = index_dir
        # Keep the HTTP manifest outside the engine workspace. FastGraphRAG
        # assumes any file there means there is an existing index to load.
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
        self.pipeline_factory = pipeline_factory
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
                self.pipeline = self.pipeline_factory(self.storage_dir, self.settings)
                self.pipeline.check_index()
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        try:
            super().server_close()
            if self.pipeline is not None:
                self.pipeline.close()
                self.pipeline = None
        finally:
            if self.index_fd is not None:
                os.close(self.index_fd)
                self.index_fd = None

    def index_checksums(self):
        # Default storage layout of FastGraphRAG 0.0.5. Verify the files
        # before opening because the engine can fall back to empty storage.
        expected = {
            "graph_igraph_data.pklz",
            "chunks_kv_data.pkl",
            f"entities_hnsw_index_{self.settings.embedding_dim}.bin",
            "entities_hnsw_metadata.pkl",
            "map_e2r_blob_data.pkl",
            "map_r2c_blob_data.pkl",
        }
        if {path.name for path in self.storage_dir.iterdir()} != expected:
            raise ValueError("FastGraphRAG storage files differ from the expected layout")
        return index_file_checksums(
            self.storage_dir, sorted(expected),
            invalid_file="invalid FastGraphRAG storage file",
        )

    def read_manifest(self):
        manifest = parse_json(self.manifest_path.read_bytes())
        if not isinstance(manifest, dict):
            raise ValueError("invalid FastGraphRAG index manifest")
        if manifest.get("engine_version") != self.engine_version:
            raise ValueError("incompatible FastGraphRAG version")
        if manifest.get("build_settings") != self.build_settings:
            raise ValueError("FastGraphRAG index was created with different model settings")
        validate_params(manifest.get("params"), "index")
        validate_manifest_identifiers(manifest)
        validate_manifest_document_ids(manifest.get("document_ids"))
        validate_agent_description(manifest.get("agent_description"))
        if manifest.get("files") != self.index_checksums():
            raise ValueError("FastGraphRAG index files do not match the manifest")
        return manifest

    def health(self):
        return index_health("fast_graphrag", self.manifest)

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
            if self.pipeline is not None:
                self.pipeline.close()
                self.pipeline = None
            reset_index_dir(self.index_dir)
            self.staging_path.touch(exist_ok=False)
            self.pipeline = self.pipeline_factory(self.storage_dir, self.settings)
            started = perf_counter()
            self.pipeline.build_index(input_documents)
            index_seconds = perf_counter() - started
            manifest["files"] = self.index_checksums()
            self.pipeline.check_index(input_documents)
            write_staging_json(self.staging_path, manifest)
            self.staging_path.replace(self.manifest_path)
            (self.index_dir / INDEX_DONE).touch(exist_ok=False)
        except Exception as exc:
            LOG.exception("FastGraphRAG index build failed")
            raise APIError(500, "FastGraphRAG index build failed; see server logs") from exc
        self.manifest = manifest
        return {
            "index_id": manifest["index_id"], "count": len(input_documents),
            "index_seconds": index_seconds,
        }

    def answer(self, request):
        validate_params(request.get("params"), "answer")
        if self.manifest is None:
            raise APIError(409, "no ready FastGraphRAG index")
        if request.get("index_id") != self.manifest["index_id"]:
            raise APIError(409, "index_id does not match the open index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        started = perf_counter()
        try:
            answer, context = self.pipeline.generate_answer(
                question, agent_description=self.manifest.get("agent_description"),
            )
            if not isinstance(answer, str):
                raise TypeError("expected a string from FastGraphRAG")
            result = {"answer": answer}
            if request["params"].get("debug"):
                debug = {"answer_seconds": perf_counter() - started}
                if context is not None:
                    debug["fragments"] = [
                        {"chunk_id": str(chunk.id), "text": chunk.content, "score": float(score)}
                        for chunk, score in context.chunks
                    ]
                result["extra"] = debug
        except Exception as exc:
            LOG.exception("FastGraphRAG answer failed")
            raise APIError(500, "FastGraphRAG answer failed; see server logs") from exc
        return result


def main():
    parser = server_parser(__doc__)
    add_model_arguments(parser)
    args = parser.parse_args()
    logging.basicConfig()
    logging.getLogger("components.fast_graphrag_pipelines").setLevel(logging.INFO)
    try:
        run_server(
            lambda: FastGraphRAGServer(
                (args.host, args.port), args.index_dir, ModelSettings.from_args(args), version("fast-graphrag")
            )
        )
    except Exception as exc:
        parser.exit(1, f"FastGraphRAG server failed: {exc}\n")


if __name__ == "__main__":
    main()
