"""Serve one LightRAG index over the Natural RAG HTTP API."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
from importlib.metadata import version
import logging
import os
from pathlib import Path
import signal
from time import perf_counter

from natural_rag_evals.rest_api_rag.index_manifest import (
    create_manifest,
    ensure_index_empty,
    index_health,
    validate_manifest_identifiers,
    write_staging_json,
)
from natural_rag_evals.rest_api_rag.protocol import validate_documents
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, parse_json

from components.lightrag_runtime import ModelSettings, QUERY_MODES, add_model_arguments, open_pipeline


LOG = logging.getLogger(__name__)
INDEX_FILES = {
    "graph_chunk_entity_relation.graphml",
    "kv_store_doc_status.json",
    "kv_store_full_docs.json",
    "kv_store_text_chunks.json",
    "vdb_chunks.json",
    "vdb_entities.json",
    "vdb_relationships.json",
}


@dataclass(frozen=True)
class Document:
    id: str
    text: str


def validate_params(params, operation, allowed=()):
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    for key in params:
        if key not in allowed:
            raise ValueError(f"unknown {operation} parameter: {key}")
    if type(params.get("debug", False)) is not bool:
        raise ValueError("debug must be a boolean")


class LightRAGServer(EngineServer):
    timeout = 0.25

    def __init__(self, address, index_dir, settings, engine_version, pipeline_factory=open_pipeline):
        self.index_dir = index_dir
        self.manifest_path = index_dir / "manifest.json"
        self.staging_path = index_dir / "manifest.json.tmp"
        self.engine_version = engine_version
        self.build_settings = {
            "llm_model": settings.llm_model,
            "embed_model": settings.embed_model,
            "embedding_dim": settings.embedding_dim,
            "query_mode": settings.query_mode,
            "llm_cache": settings.llm_cache,
        }
        self.settings = settings
        self.pipeline_factory = pipeline_factory
        self.manifest = None
        self.pipeline = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lightrag")
        self.index_fd = None
        try:
            super().__init__(address, bind_and_activate=False)
        except BaseException:
            self.worker.shutdown()
            raise
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            self.index_fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
            fcntl.flock(self.index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.manifest_path.is_file() and not self.staging_path.exists():
                self.manifest = self.read_manifest(self.manifest_path)
                self.worker.submit(self.open_pipeline).result()
            elif any(index_dir.iterdir()):
                raise ValueError("incomplete or unmanaged LightRAG index directory")
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def open_pipeline(self):
        self.pipeline = self.pipeline_factory(self.index_dir, self.settings, workspace="")

    def build_index(self, documents):
        self.open_pipeline()
        started = perf_counter()
        self.pipeline.build_index(documents)
        return perf_counter() - started

    def close_pipeline(self):
        if self.pipeline is not None:
            self.pipeline.close()

    def server_close(self):
        try:
            super().server_close()
            self.worker.submit(self.close_pipeline).result()
        finally:
            self.worker.shutdown()
            if self.index_fd is not None:
                os.close(self.index_fd)
                self.index_fd = None

    def read_manifest(self, path):
        manifest = parse_json(path.read_bytes())
        if not isinstance(manifest, dict):
            raise ValueError("invalid LightRAG index manifest")
        if manifest.get("engine_version") != self.engine_version:
            raise ValueError("incompatible LightRAG version")
        build_settings = manifest.get("build_settings")
        if not isinstance(build_settings, dict) or any(
            build_settings.get(key) != value for key, value in self.build_settings.items()
        ):
            raise ValueError("LightRAG index was created with different model or answer settings")
        validate_params(manifest.get("params"), "index")
        validate_manifest_identifiers(manifest)
        ids = manifest.get("document_ids")
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids):
            raise ValueError("invalid index manifest document IDs")

        missing = sorted(name for name in INDEX_FILES if not (self.index_dir / name).is_file())
        if missing:
            raise ValueError(f"LightRAG index files missing: {', '.join(missing)}")
        # LightRAG can return from ainsert after a document has failed. Check
        # persisted per-document status before publishing a ready index.
        statuses = parse_json((self.index_dir / "kv_store_doc_status.json").read_bytes())
        if not isinstance(statuses, dict):
            raise ValueError("invalid LightRAG document status store")
        for doc_id in ids:
            row = statuses.get(doc_id)
            if not isinstance(row, dict) or row.get("status") != "processed":
                raise ValueError(f"LightRAG did not process document {doc_id!r}")
        return manifest

    def health(self):
        return index_health(
            "lightrag", self.manifest, self.staging_path, display_name="LightRAG",
        )

    def build(self, request):
        ensure_index_empty(self.index_dir, has_index=self.manifest is not None)
        params = request.get("params")
        documents = request.get("documents")
        validate_params(params, "index")
        input_documents = [Document(doc["id"], doc["text"]) for doc in validate_documents(documents)]
        manifest = create_manifest(
            self.engine_version, params, documents,
            build_settings=self.build_settings, document_ids=[doc.id for doc in input_documents],
        )
        # The staging file also marks an interrupted build across restarts.
        try:
            write_staging_json(self.staging_path, manifest, mode="xb", sync=False)
            index_seconds = self.worker.submit(self.build_index, input_documents).result()
            saved_manifest = self.read_manifest(self.staging_path)
            self.staging_path.replace(self.manifest_path)
        except Exception as exc:
            LOG.exception("LightRAG index build failed")
            raise APIError(500, "LightRAG index build failed; see server logs") from exc
        self.manifest = saved_manifest
        return {
            "index_id": manifest["index_id"], "count": len(input_documents),
            "index_seconds": index_seconds,
        }

    def answer(self, request):
        params = request.get("params")
        validate_params(params, "answer", ("query_mode", "debug"))
        mode = params.get("query_mode", self.settings.query_mode)
        if mode not in QUERY_MODES:
            raise ValueError(f"query_mode must be one of {', '.join(QUERY_MODES)}")
        if self.manifest is None:
            raise APIError(409, "no ready LightRAG index")
        if request.get("index_id") != self.manifest["index_id"]:
            raise APIError(409, "index_id does not match the open index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        debug = params.get("debug", False)
        started = perf_counter()
        try:
            answer, retrieval = self.worker.submit(
                self.pipeline.generate_answer, question, query_mode=mode, include_context=debug,
            ).result()
            if not isinstance(answer, str):
                raise TypeError("expected a string from LightRAG")
        except Exception as exc:
            LOG.exception("LightRAG answer failed")
            raise APIError(500, "LightRAG answer failed; see server logs") from exc
        result = {"answer": answer}
        if debug:
            result["debug"] = {"answer_seconds": perf_counter() - started}
            if retrieval is not None:
                result["debug"]["fragments"] = [retrieval] if isinstance(retrieval, str) else retrieval
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    add_model_arguments(parser)
    args = parser.parse_args()
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        settings = ModelSettings.from_args(args)
        if settings.query_mode not in QUERY_MODES:
            raise ValueError(f"query-mode must be one of {', '.join(QUERY_MODES)}")
        with LightRAGServer(
            (args.host, args.port), args.index_dir, settings, version("lightrag-hku")
        ) as server:
            while not stopping:
                server.handle_request()
    except Exception as exc:
        parser.exit(1, f"LightRAG server failed: {exc}\n")


if __name__ == "__main__":
    main()
