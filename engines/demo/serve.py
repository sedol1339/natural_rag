"""Minimal reference engine for the Natural RAG HTTP contract."""

import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from time import perf_counter
from uuid import UUID, uuid4


ENGINE_VERSION = "1"
MAX_REQUEST_BYTES = 1024 * 1024
DOCUMENT_FIELDS = {"id", "title", "text", "metadata"}


class APIError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def json_bytes(value):
    """Canonical JSON for fingerprints. Array order is preserved."""
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def parse_json(data):
    value = json.loads(data.decode("utf-8"))
    # Reject non-finite numbers, including overflowing exponent notation.
    json_bytes(value)
    return value


def validate_documents(documents):
    if not isinstance(documents, list) or not documents:
        raise ValueError("documents must be a non-empty array")
    seen = set()
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError("each document must be an object")
        doc_id = document.get("id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("document id must be a non-empty string")
        if doc_id in seen:
            raise ValueError(f"duplicate document id: {doc_id}")
        seen.add(doc_id)
        text = document.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"document {doc_id} has no text")
        if document.keys() != DOCUMENT_FIELDS:
            raise ValueError("each document requires id, title, text and metadata")
        if document["title"] is not None and not isinstance(document["title"], str):
            raise ValueError(f"document {doc_id} title must be a string or null")
        if not isinstance(document["metadata"], dict):
            raise ValueError(f"document {doc_id} metadata must be an object")


def validate_params(params, operation):
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    unknown = params.keys() - ({"debug"} if operation == "answer" else set())
    if unknown:
        raise ValueError(f"unknown {operation} parameter: {min(unknown)}")
    if type(params.get("debug", False)) is not bool:
        raise ValueError("debug must be a boolean")


def read_index(path):
    index = parse_json(path.read_bytes())
    if not isinstance(index, dict) or not isinstance(index.get("manifest"), dict):
        raise ValueError("invalid index manifest")
    manifest = index["manifest"]
    if manifest.get("engine_version") != ENGINE_VERSION:
        raise ValueError("incompatible demo engine version")
    index_id = manifest.get("index_id")
    if not isinstance(index_id, str) or UUID(index_id).hex != index_id:
        raise ValueError("invalid index ID")
    validate_params(manifest.get("params"), "index")
    documents = index.get("documents")
    validate_documents(documents)
    if manifest.get("corpus_fingerprint") != sha256(json_bytes(documents)).hexdigest():
        raise ValueError("index corpus fingerprint mismatch")
    return index


class DemoServer(HTTPServer):
    def __init__(self, address, index_dir):
        self.index_dir = index_dir
        self.index_path = index_dir / "index.json"
        index_dir.mkdir(parents=True, exist_ok=True)
        entries = set(index_dir.iterdir())
        if entries == {self.index_path} and self.index_path.is_file():
            self.index = read_index(self.index_path)
        elif entries:
            raise ValueError("incomplete or unrecognized demo index directory")
        else:
            self.index = None
        super().__init__(address, RequestHandler)

    def health(self):
        if self.index is None:
            return {"engine": "demo", "state": "empty"}
        return {"engine": "demo", "state": "ready", **self.index["manifest"]}

    def build(self, request):
        if self.index is not None or any(self.index_dir.iterdir()):
            raise APIError(409, "index directory already contains data")
        params = request.get("params")
        documents = request.get("documents")
        validate_params(params, "index")
        validate_documents(documents)
        index_id = uuid4().hex
        manifest = {
            "index_id": index_id,
            "engine_version": ENGINE_VERSION,
            "params": params,
            "corpus_fingerprint": sha256(json_bytes(documents)).hexdigest(),
        }
        # A leftover staging file makes an interrupted build visible at startup.
        staging_path = self.index_dir / "index.json.tmp"
        started = perf_counter()
        with staging_path.open("xb") as file:
            file.write(json_bytes({"manifest": manifest, "documents": documents}))
        index_seconds = perf_counter() - started
        saved = read_index(staging_path)
        staging_path.replace(self.index_path)
        self.index = saved
        return {"index_id": index_id, "count": len(documents), "index_seconds": index_seconds}

    def answer(self, request):
        validate_params(request.get("params"), "answer")
        if self.index is None:
            raise APIError(409, "index is empty")
        if request.get("index_id") != self.index["manifest"]["index_id"]:
            raise APIError(409, "index_id does not match the open index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        # Fixture questions mention the corresponding document title.
        started = perf_counter()
        question = question.casefold()
        result = {"answer": ""}
        if request["params"].get("debug"):
            result["debug"] = {"fragments": [], "document_ids": []}
        for document in self.index["documents"]:
            title = document["title"] or document["id"]
            if title.casefold() in question:
                result["answer"] = document["text"].strip()
                if "debug" in result:
                    result["debug"]["fragments"].append(document["text"])
                    result["debug"]["document_ids"].append(document["id"])
                break
        if "debug" in result:
            result["debug"]["answer_seconds"] = perf_counter() - started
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
        if self.path == "/v1/health":
            self.respond(200, self.server.health())
        else:
            self.respond(404, {"error": "unknown endpoint"})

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
        except OSError as exc:
            self.log_error("index I/O failed: %s", exc)
            self.respond(500, {"error": "index I/O failed"})
        else:
            self.respond(200, response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    try:
        server = DemoServer((args.host, args.port), args.index_dir)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(1, f"Cannot start demo server: {exc}\n")
    with server:
        server.serve_forever()


if __name__ == "__main__":
    main()
