"""Serve one LightRAG index over the Natural RAG HTTP API."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import re
import signal
from time import perf_counter
from uuid import uuid4

from lightrag_runtime import ModelSettings, QUERY_MODES, add_model_arguments, open_pipeline


LOG = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 16 * 1024 * 1024
DOCUMENT_FIELDS = {"id", "title", "text", "metadata"}
INDEX_FILES = {
    "graph_chunk_entity_relation.graphml",
    "kv_store_doc_status.json",
    "kv_store_full_docs.json",
    "kv_store_text_chunks.json",
    "vdb_chunks.json",
    "vdb_entities.json",
    "vdb_relationships.json",
}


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


def validate_params(params, operation, allowed=()):
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    for key in params:
        if key not in allowed:
            raise ValueError(f"unknown {operation} parameter: {key}")
    if type(params.get("debug", False)) is not bool:
        raise ValueError("debug must be a boolean")


class LightRAGServer(HTTPServer):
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
            super().__init__(address, RequestHandler, bind_and_activate=False)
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
        for field, size in (("index_id", 32), ("corpus_fingerprint", 64)):
            value = manifest.get(field)
            if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{size}}}", value):
                raise ValueError(f"invalid index manifest field: {field}")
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
        if self.manifest is None:
            if self.staging_path.exists():
                raise APIError(409, "LightRAG index build is incomplete")
            return {"engine": "lightrag", "state": "empty"}
        public_fields = ("index_id", "engine_version", "params", "corpus_fingerprint")
        return {
            "engine": "lightrag",
            "state": "ready",
            **{name: self.manifest[name] for name in public_fields},
        }

    def build(self, request):
        if self.manifest is not None or any(self.index_dir.iterdir()):
            raise APIError(409, "index directory already contains data")
        params = request.get("params")
        documents = request.get("documents")
        validate_params(params, "index")
        input_documents = validate_documents(documents)
        manifest = {
            "index_id": uuid4().hex,
            "engine_version": self.engine_version,
            "params": params,
            "build_settings": self.build_settings,
            "corpus_fingerprint": sha256(json_bytes(documents)).hexdigest(),
            "document_ids": [doc.id for doc in input_documents],
        }
        # The staging file also marks an interrupted build across restarts.
        try:
            with self.staging_path.open("xb") as file:
                file.write(json_bytes(manifest))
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
