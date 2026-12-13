"""Serve one NanoGraphRAG index over the Natural RAG HTTP API."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
from hashlib import file_digest, sha256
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

from nano_graphrag_runtime import (
    DEFAULT_QUERY_MODE, QUERY_MODES, ModelSettings, add_model_arguments, open_pipeline,
)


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


class NanoGraphRAGServer(HTTPServer):
    # HTTPServer runs startup, each request and shutdown in one thread, so
    # the pipeline's event loop never moves between threads.
    timeout = 0.25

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
        super().__init__(address, RequestHandler, bind_and_activate=False)
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            self.index_fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
            fcntl.flock(self.index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.manifest_path.is_file() and not self.staging_path.exists():
                self.manifest = self.read_manifest()
                self.pipeline = self.pipeline_context.enter_context(self.open_pipeline())
            elif any(index_dir.iterdir()):
                raise ValueError("incomplete or unmanaged NanoGraphRAG index directory")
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
        checksums = {}
        for name in sorted(expected):
            path = self.storage_dir / name
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"invalid NanoGraphRAG storage file: {name}")
            with path.open("rb") as file:
                checksums[name] = file_digest(file, "sha256").hexdigest()
        return checksums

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

    def open_pipeline(self):
        return open_pipeline(self.storage_dir, self.settings, enable_naive_rag=True)

    def read_manifest(self):
        manifest = parse_json(self.manifest_path.read_bytes())
        if not isinstance(manifest, dict):
            raise ValueError("invalid NanoGraphRAG index manifest")
        if manifest.get("engine_version") != self.engine_version:
            raise ValueError("incompatible NanoGraphRAG version")
        if manifest.get("build_settings") != self.build_settings:
            raise ValueError("NanoGraphRAG index was created with different model settings")
        validate_params(manifest.get("params"), "index")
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
            raise ValueError("NanoGraphRAG index files do not match the manifest")
        return manifest

    def health(self):
        if self.manifest is None:
            if self.staging_path.exists():
                raise APIError(409, "NanoGraphRAG index build is incomplete")
            return {"engine": "nano_graphrag", "state": "empty"}
        public_fields = ("index_id", "engine_version", "params", "corpus_fingerprint")
        return {
            "engine": "nano_graphrag",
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
        try:
            self.staging_path.touch(exist_ok=False)
            with self.open_pipeline() as pipeline:
                started = perf_counter()
                pipeline.build_index(input_documents)
                index_seconds = perf_counter() - started
            del pipeline  # Release the in-memory index before reopening from disk.
            manifest["files"] = self.index_checksums()
            self.check_corpus(input_documents)
            self.pipeline = self.pipeline_context.enter_context(self.open_pipeline())
            with self.staging_path.open("wb") as file:
                file.write(json_bytes(manifest))
                file.flush()
                os.fsync(file.fileno())
            self.staging_path.replace(self.manifest_path)
        except Exception as exc:
            LOG.exception("NanoGraphRAG index build failed")
            raise APIError(500, "NanoGraphRAG index build failed; see server logs") from exc
        self.manifest = manifest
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
                self.pipeline = self.pipeline_context.enter_context(self.open_pipeline())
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
            result["debug"] = {"answer_seconds": perf_counter() - started}
            if retrieval:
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
        with NanoGraphRAGServer(
            (args.host, args.port), args.index_dir, settings, version("nano-graphrag")
        ) as server:
            while not stopping:
                server.handle_request()
    except Exception as exc:
        parser.exit(1, f"NanoGraphRAG server failed: {exc}\n")


if __name__ == "__main__":
    main()
