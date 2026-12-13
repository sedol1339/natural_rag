"""Serve one Baseline index through the Natural RAG engine API."""

import argparse
import asyncio
from dataclasses import dataclass
import fcntl
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import os
from pathlib import Path
import re
import signal
from time import perf_counter
from uuid import uuid4

from answer import generate_answer
from entry_models import Entry
from model_client import OpenAILLM
from tree import TreeKnowledgeBase
from vector_index import EMBEDDING_MODEL, EMBEDDING_REVISION


LOG = logging.getLogger(__name__)
ENGINE_VERSION = "0.1.0"
MAX_REQUEST_BYTES = 16 * 1024 * 1024
DOCUMENT_FIELDS = {"id", "title", "text", "metadata"}
PUBLIC_FIELDS = ("index_id", "engine_version", "params", "corpus_fingerprint")


class APIError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Document:
    id: str
    title: str | None
    text: str


def json_bytes(value):
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def parse_json(data):
    value = json.loads(data.decode("utf-8"))
    json_bytes(value)
    return value


def fingerprint(value):
    return sha256(json_bytes(value)).hexdigest()


def validate_documents(documents):
    if not isinstance(documents, list) or not documents:
        raise ValueError("documents must be a non-empty array")
    seen = set()
    result = []
    for doc in documents:
        if not isinstance(doc, dict) or doc.keys() != DOCUMENT_FIELDS:
            raise ValueError("each document requires id, title, text and metadata")
        doc_id, title, text = doc["id"], doc["title"], doc["text"]
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("document id must be a non-empty string")
        if doc_id in seen:
            raise ValueError(f"duplicate document id: {doc_id}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"document {doc_id} has no text")
        if title is not None and not isinstance(title, str):
            raise ValueError(f"document {doc_id} title must be a string or null")
        if not isinstance(doc["metadata"], dict):
            raise ValueError(f"document {doc_id} metadata must be an object")
        seen.add(doc_id)
        result.append(Document(doc_id, title, text))
    return result


def validate_params(params, operation):
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    allowed = {"top_k", "debug"} if operation == "answer" else set()
    unknown = params.keys() - allowed
    if unknown:
        raise ValueError(f"unknown {operation} parameter: {min(unknown)}")
    top_k = params.get("top_k", 5)
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if type(params.get("debug", False)) is not bool:
        raise ValueError("debug must be a boolean")
    return top_k


class BaselineServer(HTTPServer):
    timeout = 0.25

    def __init__(self, address, index_dir, settings):
        self.index_dir = index_dir
        self.index_path = index_dir / "index.json"
        self.staging_path = index_dir / "index.json.tmp"
        self.settings = settings
        self.build_settings = {
            "llm_model": settings.llm_model,
            "max_completion_tokens": settings.max_completion_tokens,
            "embedding_model": EMBEDDING_MODEL,
            "embedding_revision": EMBEDDING_REVISION,
        }
        self.manifest = None
        self.base = None
        self.client = None
        self.index_fd = None
        self.runner = asyncio.Runner()
        super().__init__(address, RequestHandler, bind_and_activate=False)
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            self.index_fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
            fcntl.flock(self.index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            contents = set(index_dir.iterdir())
            if contents == {self.index_path} and self.index_path.is_file():
                self.manifest, entries = self.read_index(self.index_path)
                self.base = TreeKnowledgeBase.from_entries(entries)
            elif contents:
                raise ValueError("incomplete or unmanaged Baseline index directory")
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        try:
            with self.runner:
                if self.client is not None:
                    self.runner.run(self.client.close())
        finally:
            try:
                super().server_close()
            finally:
                if self.index_fd is not None:
                    os.close(self.index_fd)
                    self.index_fd = None

    def llm(self, model):
        from openai import AsyncOpenAI

        if self.client is None:
            self.client = AsyncOpenAI(
                base_url=self.settings.openai_base_url, api_key=self.settings.openai_api_key,
            )
        return OpenAILLM(self.client, model, self.settings.max_completion_tokens)

    def read_index(self, path):
        saved = parse_json(path.read_bytes())
        if not isinstance(saved, dict) or not isinstance(saved.get("manifest"), dict):
            raise ValueError("invalid Baseline index")
        manifest = saved["manifest"]
        if manifest.get("engine_version") != ENGINE_VERSION:
            raise ValueError("incompatible Baseline index version")
        if manifest.get("build_settings") != self.build_settings:
            raise ValueError("Baseline index was created with different build settings")
        validate_params(manifest.get("params"), "index")
        for field, size in (("index_id", 32), ("corpus_fingerprint", 64)):
            value = manifest.get(field)
            if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{size}}}", value):
                raise ValueError(f"invalid index manifest field: {field}")
        rows = saved.get("entries")
        if not isinstance(rows, list) or not rows or fingerprint(rows) != manifest.get("entries_sha256"):
            raise ValueError("Baseline entries do not match the manifest")
        entries = [Entry.model_validate(row, strict=True) for row in rows]
        if len({entry.name for entry in entries}) != len(entries):
            raise ValueError("duplicate Baseline entry names")
        return manifest, entries

    def health(self):
        if self.manifest is None:
            if self.staging_path.exists():
                raise APIError(409, "Baseline index build is incomplete")
            return {"engine": "baseline", "state": "empty"}
        return {
            "engine": "baseline",
            "state": "ready",
            **{name: self.manifest[name] for name in PUBLIC_FIELDS},
        }

    def build(self, request):
        if self.manifest is not None or any(self.index_dir.iterdir()):
            raise APIError(409, "index directory already contains data")
        params = request.get("params")
        validate_params(params, "index")
        documents = validate_documents(request.get("documents"))

        try:
            from build import build_base_from_docs

            self.staging_path.touch(exist_ok=False)
            base = TreeKnowledgeBase()
            llm = self.llm(self.settings.llm_model)
            started = perf_counter()
            self.runner.run(build_base_from_docs(llm, base, documents))
            index_seconds = perf_counter() - started
            entries = [entry.model_dump(mode="json") for entry in base.entries().values()]
            manifest = {
                "index_id": uuid4().hex,
                "engine_version": ENGINE_VERSION,
                "params": params,
                "corpus_fingerprint": fingerprint(request["documents"]),
                "build_settings": self.build_settings,
                "entries_sha256": fingerprint(entries),
            }
            with self.staging_path.open("wb") as file:
                file.write(json_bytes({"manifest": manifest, "entries": entries}))
                file.flush()
                os.fsync(file.fileno())
            _, saved_entries = self.read_index(self.staging_path)
            if saved_entries != list(base.entries().values()):
                raise ValueError("Baseline entries changed during serialization")
            self.staging_path.replace(self.index_path)
        except Exception as exc:
            LOG.exception("Baseline index build failed")
            raise APIError(500, "Baseline index build failed; see server logs") from exc
        self.base = base
        self.manifest = manifest
        return {
            "index_id": manifest["index_id"],
            "count": len(documents),
            "index_seconds": index_seconds,
        }

    def answer(self, request):
        top_k = validate_params(request.get("params"), "answer")
        if self.manifest is None:
            raise APIError(409, "no ready Baseline index")
        if request.get("index_id") != self.manifest["index_id"]:
            raise APIError(409, "index_id does not match the open index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        started = perf_counter()
        try:
            llm = self.llm(self.settings.answer_model)
            answer, context = self.runner.run(generate_answer(llm, self.base, question, top_k=top_k))
        except Exception as exc:
            LOG.exception("Baseline answer failed")
            raise APIError(500, "Baseline answer failed; see server logs") from exc
        result = {"answer": answer, "context": context}
        if request["params"].get("debug"):
            result["debug"] = {
                "answer_seconds": perf_counter() - started,
                "fragments": context["context"],
                "matches": context["matches"],
            }
        return result


class RequestHandler(BaseHTTPRequestHandler):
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
            response = self.server.health()
        except APIError as exc:
            self.respond(exc.status, {"error": str(exc)})
        else:
            self.respond(200, response)

    def do_POST(self):
        operations = {"/v1/index": self.server.build, "/v1/answer": self.server.answer}
        operation = operations.get(self.path)
        if operation is None:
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
    parser.add_argument("--openai-base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--openai-api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "mistralai/mistral-medium-3"))
    parser.add_argument("--answer-model", default=os.environ.get("ANSWER_MODEL", "gpt-4o-mini"))
    parser.add_argument(
        "--max-completion-tokens", type=int, default=os.environ.get("MAX_COMPLETION_TOKENS", "100000"),
    )
    args = parser.parse_args()
    if not args.openai_api_key:
        parser.error("OPENAI_API_KEY is required")
    if args.max_completion_tokens < 1:
        parser.error("--max-completion-tokens must be positive")

    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        with BaselineServer((args.host, args.port), args.index_dir, args) as server:
            while not stopping:
                server.handle_request()
    except Exception as exc:
        parser.exit(1, f"Cannot serve Baseline index: {exc}\n")


if __name__ == "__main__":
    main()
