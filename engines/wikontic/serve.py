"""Serve one Wikontic index through the Natural RAG engine API."""

import argparse
from contextlib import closing
from dataclasses import dataclass
import fcntl
from hashlib import file_digest, sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import os
from pathlib import Path
import re
import signal
from time import perf_counter
from uuid import uuid4

import httpx

from graph_health import assert_http_url, collect
from sample_documents import validate_samples
from wikontic_prefix import (
    CONTRIEVER_DIM, ONTOLOGY_VECTOR_COLLECTIONS, SEPARATOR, index_vector_collections,
)


LOG = logging.getLogger(__name__)
ENGINE_VERSION = "0.1.0"
MAX_REQUEST_BYTES = 16 * 1024 * 1024
PUBLIC_FIELDS = ("index_id", "engine_version", "params", "corpus_fingerprint")
BUILD_DEFAULTS = {"mode": "dynamic", "language": "en", "normalize_llm_replies": True}
ANSWER_DEFAULTS = {
    "hop_depth": 1,
    "short_answers": False,
    "use_qualifiers": True,
    "use_filtered_triplets": False,
    "qa_collapsing": False,
    "debug": False,
}
ONTOLOGY_COLLECTIONS = ("entity_types", "entity_type_aliases", "properties", "property_aliases")


class APIError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Document:
    id: str
    text: str


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def parse_json(data):
    value = json.loads(data.decode("utf-8"))
    json_bytes(value)
    return value


def validate_documents(documents):
    if not isinstance(documents, list) or not documents:
        raise ValueError("documents must be a non-empty array")
    seen = set()
    result = []
    for doc in documents:
        if not isinstance(doc, dict) or doc.keys() != {"id", "title", "text", "metadata"}:
            raise ValueError("each document requires id, title, text and metadata")
        doc_id, text = doc["id"], doc["text"]
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("document id must be a non-empty string")
        if doc_id in seen:
            raise ValueError(f"duplicate document id: {doc_id}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"document {doc_id} has no text")
        if doc["title"] is not None and not isinstance(doc["title"], str):
            raise ValueError(f"document {doc_id} title must be a string or null")
        if not isinstance(doc["metadata"], dict):
            raise ValueError(f"document {doc_id} metadata must be an object")
        seen.add(doc_id)
        result.append(Document(doc_id, text))
    return result


def validate_params(params, defaults):
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    unknown = params.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"unknown parameter: {min(unknown)}")
    for key, value in params.items():
        if type(value) is not type(defaults[key]):
            raise ValueError(f"invalid type for {key}")
    result = defaults | params
    if "mode" in result and result["mode"] not in {"dynamic", "structured"}:
        raise ValueError("mode must be dynamic or structured")
    if "language" in result and result["language"] not in {"en", "ru"}:
        raise ValueError("language must be en or ru")
    if "hop_depth" in result and result["hop_depth"] < 1:
        raise ValueError("hop_depth must be positive")
    return result


def build_params(params, document_ids):
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    scope = params.get("scope", "corpus")
    if scope not in ("corpus", "per_sample"):
        raise ValueError("scope must be corpus or per_sample")
    defaults = BUILD_DEFAULTS | ({"scope": "corpus"} if "scope" in params else {})
    if scope == "per_sample":
        defaults["samples"] = []
    result = validate_params(params, defaults)
    if scope == "per_sample":
        validate_samples(result["samples"], document_ids)
    return result


def sample_documents(manifest):
    return {
        (sample["sample_id"], str(i)): doc_id
        for sample in manifest["params"].get("samples", ())
        for i, doc_id in enumerate(sample["document_ids"])
    }


def model_fingerprint(path):
    """Record the local Contriever weights, tokenizer and config across restarts."""
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError("HF_MODEL_PATH must point to a local Contriever model directory")
    files = sorted(
        item for item in path.iterdir()
        if item.is_file() and item.suffix in {".bin", ".safetensors", ".txt", ".json", ".model"}
    )
    if not any(item.suffix in {".bin", ".safetensors"} for item in files):
        raise ValueError("HF_MODEL_PATH has no Contriever weights")
    digests = {}
    for item in files:
        with item.open("rb") as file:
            digests[item.name] = file_digest(file, "sha256").hexdigest()
    return sha256(json_bytes(digests)).hexdigest()


def open_pipeline(settings, manifest, *, building):
    from wikontic_pipeline import WikonticPipeline

    return WikonticPipeline(
        **{key: manifest["params"][key] for key in BUILD_DEFAULTS},
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        model=settings.llm_model if building else settings.answer_model,
        qdrant_url=settings.qdrant_url,
        qdrant_api_key=settings.qdrant_api_key,
        qdrant_timeout=settings.qdrant_timeout,
        collection_prefix=manifest["collection_prefix"],
        hf_model_path=str(settings.hf_model_path),
        initialize_collections=building,
    )


class WikonticServer(HTTPServer):
    timeout = 0.25

    def __init__(self, address, index_dir, settings, *, pipeline_factory=open_pipeline):
        self.index_dir = index_dir
        self.manifest_path = index_dir / "manifest.json"
        self.staging_path = index_dir / "manifest.json.tmp"
        self.settings = settings
        self.pipeline_factory = pipeline_factory
        self.build_settings = {
            "llm_model": settings.llm_model,
            "contriever_sha256": model_fingerprint(settings.hf_model_path),
        }
        self.manifest = None
        self.pipeline = None
        self.index_fd = None
        super().__init__(address, RequestHandler, bind_and_activate=False)
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            self.index_fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
            fcntl.flock(self.index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            contents = set(index_dir.iterdir())
            if contents == {self.manifest_path} and self.manifest_path.is_file():
                manifest = self.read_manifest()
                self.preflight(manifest)
                # Prepare retrieval before reporting ready. Cold CPU imports and
                # model loading can outlast the common client's answer timeout.
                self.pipeline = self.pipeline_factory(self.settings, manifest, building=False)
                self.manifest = manifest
            elif contents:
                raise ValueError("incomplete or unmanaged Wikontic index directory")
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        try:
            if self.pipeline is not None:
                self.pipeline.close()
                self.pipeline = None
        finally:
            try:
                super().server_close()
            finally:
                if self.index_fd is not None:
                    os.close(self.index_fd)
                    self.index_fd = None

    def read_manifest(self):
        manifest = parse_json(self.manifest_path.read_bytes())
        if not isinstance(manifest, dict) or manifest.get("engine_version") != ENGINE_VERSION:
            raise ValueError("incompatible Wikontic index manifest")
        if manifest.get("build_settings") != self.build_settings:
            raise ValueError("Wikontic index was created with different build settings")
        params = manifest.get("params")
        for field, size in (("index_id", 32), ("corpus_fingerprint", 64)):
            value = manifest.get(field)
            if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{size}}}", value):
                raise ValueError(f"invalid index manifest field: {field}")
        if manifest.get("collection_prefix") != f"wikontic_{manifest['index_id']}":
            raise ValueError("collection prefix does not match the Wikontic index ID")
        document_ids = manifest.get("document_ids")
        if (not isinstance(document_ids, list) or not document_ids
                or any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in document_ids)
                or len(set(document_ids)) != len(document_ids)):
            raise ValueError("invalid document IDs in the Wikontic index manifest")
        if build_params(params, document_ids) != params or manifest.get("scope") != params.get("scope", "corpus"):
            raise ValueError("incomplete Wikontic build parameters")
        return manifest

    def qdrant_client(self):
        headers = {"api-key": self.settings.qdrant_api_key} if self.settings.qdrant_api_key else None
        return httpx.Client(
            base_url=self.settings.qdrant_url, headers=headers, timeout=self.settings.qdrant_timeout,
        )

    def check_collection(self, client, name, *, vector_name=None):
        response = client.get(f"collections/{name}")
        if response.status_code == 404:
            raise ValueError(f"Qdrant collection {name} is missing")
        response.raise_for_status()
        collection = response.json()["result"]
        if not collection["points_count"]:
            raise ValueError(f"Qdrant collection {name} is empty")
        if vector_name:
            vectors = collection["config"]["params"]["vectors"]
            if not isinstance(vectors, dict) or vectors.get(vector_name, {}).get("size") != CONTRIEVER_DIM:
                raise ValueError(f"Qdrant collection {name} lacks the {vector_name} Contriever vector")

    def check_ontology(self, client):
        for name in ONTOLOGY_COLLECTIONS:
            self.check_collection(client, name, vector_name=name if name in ONTOLOGY_VECTOR_COLLECTIONS else None)

    def preflight(self, manifest):
        mode = manifest["params"]["mode"]
        with self.qdrant_client() as client:
            if mode == "structured":
                self.check_ontology(client)
            for name in index_vector_collections(mode):
                collection = f"{manifest['collection_prefix']}{SEPARATOR}{name}"
                self.check_collection(client, collection, vector_name=name)
        per_sample = manifest["scope"] == "per_sample"
        health = collect(
            self.settings.qdrant_url, manifest["collection_prefix"], mode=mode,
            api_key=self.settings.qdrant_api_key,
            expected_document_ids=() if per_sample else manifest["document_ids"],
            expected_sample_documents=sample_documents(manifest) if per_sample else None,
        )
        for warning in health.warnings():
            LOG.warning("%s", warning)
        if problems := health.problems():
            raise ValueError("Wikontic graph preflight failed: " + "; ".join(problems))

    def health(self):
        if self.manifest is None:
            if self.staging_path.exists():
                raise APIError(409, "Wikontic index build is incomplete")
            return {"engine": "wikontic", "state": "empty"}
        return {
            "engine": "wikontic", "state": "ready",
            **{name: self.manifest[name] for name in PUBLIC_FIELDS},
        }

    def build(self, request):
        if request.keys() != {"documents", "params"}:
            raise ValueError("index request requires documents and params")
        if self.manifest is not None or any(self.index_dir.iterdir()):
            raise APIError(409, "index directory already contains data")
        documents = validate_documents(request["documents"])
        document_ids = [doc.id for doc in documents]
        params = build_params(request["params"], document_ids)
        index_id = uuid4().hex
        manifest = {
            "index_id": index_id,
            "engine_version": ENGINE_VERSION,
            "scope": params.get("scope", "corpus"),
            "params": params,
            "collection_prefix": f"wikontic_{index_id}",
            "corpus_fingerprint": sha256(json_bytes(request["documents"])).hexdigest(),
            "document_ids": document_ids,
            "build_settings": self.build_settings,
        }
        started = perf_counter()
        try:
            with self.qdrant_client() as client:
                if params["mode"] == "structured":
                    self.check_ontology(client)
                response = client.get("collections")
                response.raise_for_status()
                namespace = manifest["collection_prefix"] + SEPARATOR
                if any(row["name"].startswith(namespace) for row in response.json()["result"]["collections"]):
                    raise ValueError("Qdrant already contains this Wikontic namespace")
            # Keep the intended namespace even if the build stops after writing to Qdrant.
            with self.staging_path.open("xb") as file:
                file.write(json_bytes(manifest))
                file.flush()
                os.fsync(file.fileno())
            os.fsync(self.index_fd)
            with closing(self.pipeline_factory(self.settings, manifest, building=True)) as pipeline:
                if manifest["scope"] == "per_sample":
                    from wikontic_pipeline import IndexUnit

                    texts = {doc.id: doc.text for doc in documents}
                    pipeline.build_index(units=[
                        IndexUnit(sample_id, source_id, texts[doc_id], f"{sample_id}/{doc_id}")
                        for (sample_id, source_id), doc_id in sample_documents(manifest).items()
                    ])
                else:
                    pipeline.build_index(documents=documents)
            self.preflight(manifest)
            self.staging_path.replace(self.manifest_path)
            os.fsync(self.index_fd)
        except Exception as exc:
            LOG.exception("Wikontic index build failed")
            detail = str(exc) if isinstance(exc, ValueError) else "see server logs"
            raise APIError(500, f"Wikontic index build failed: {detail}") from exc
        self.manifest = manifest
        return {"index_id": index_id, "count": len(documents), "index_seconds": perf_counter() - started}

    def answer(self, request):
        if request.keys() != {"index_id", "question", "params"}:
            raise ValueError("answer request requires index_id, question and params")
        if self.manifest is None:
            raise APIError(409, "no ready Wikontic index")
        if request["index_id"] != self.manifest["index_id"]:
            raise APIError(409, "index_id does not match the open index")
        per_sample = self.manifest["scope"] == "per_sample"
        defaults = ANSWER_DEFAULTS | {"sample_id": ""} if per_sample else ANSWER_DEFAULTS
        params = validate_params(request["params"], defaults)
        sample_id = params.get("sample_id")
        if per_sample and not any(sample_id == sample["sample_id"] for sample in self.manifest["params"]["samples"]):
            raise ValueError("sample_id must identify an indexed Wikontic sample")
        question = request["question"]
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        try:
            from answers import SHORT_ANSWER_SUFFIX
            from wikontic_pipeline import FAILED_ANSWER

            if self.pipeline is None:
                self.pipeline = self.pipeline_factory(self.settings, self.manifest, building=False)
            self.pipeline.hop_depth = params["hop_depth"]
            self.pipeline.use_qualifiers = params["use_qualifiers"]
            self.pipeline.use_filtered_triplets = params["use_filtered_triplets"]
            if params["short_answers"]:
                question += SHORT_ANSWER_SUFFIX
            generate = self.pipeline.answer_with_collapsing if params["qa_collapsing"] else self.pipeline.generate_answer
            started = perf_counter()
            answer, supporting = generate(question, sample_id=sample_id)
            seconds = perf_counter() - started
            if not isinstance(answer, str) or not answer.strip() or answer == FAILED_ANSWER:
                raise ValueError("Wikontic returned no answer")
            context = self.pipeline.format_supporting(supporting)
            result = {"answer": answer, "context": context}
            if params["debug"]:
                debug = {"answer_seconds": seconds, "fragments": context}
                provenance = (
                    sample_documents(self.manifest) if per_sample
                    else {(doc_id, "full_text"): doc_id for doc_id in self.manifest["document_ids"]}
                )
                rows = [supporting] if isinstance(supporting, dict) else supporting or []
                ids = dict.fromkeys(
                    provenance[pair] for row in rows if isinstance(row, dict)
                    if (pair := (row.get("sample_id"), row.get("source_text_id"))) in provenance
                )
                if ids:
                    debug["document_ids"] = list(ids)
                result["debug"] = debug
            return result
        except Exception as exc:
            LOG.exception("Wikontic answer failed")
            raise APIError(500, "Wikontic answer failed; see server logs") from exc


class RequestHandler(BaseHTTPRequestHandler):
    def respond(self, status, response):
        body = json_bytes(response)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            LOG.info("Client disconnected before receiving the response")

    def do_GET(self):
        if self.path != "/v1/health":
            self.respond(404, {"error": "unknown endpoint"})
            return
        try:
            self.respond(200, self.server.health())
        except APIError as exc:
            self.respond(exc.status, {"error": str(exc)})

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
    parser.add_argument("--qdrant-url", default=os.environ.get("WIKONTIC_QDRANT_URL"))
    parser.add_argument("--qdrant-timeout", type=int, default=os.environ.get("WIKONTIC_QDRANT_TIMEOUT", "120"))
    parser.add_argument("--hf-model-path", type=Path, default=os.environ.get("HF_MODEL_PATH"))
    parser.add_argument("--openai-base-url", default=(
        os.environ.get("WIKONTIC_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENROUTER_BASE_URL", "https://api.openai.com/v1")
    ))
    parser.add_argument("--llm-model", default=os.environ.get("WIKONTIC_MODEL") or os.environ.get("LLM_MODEL", "gpt-4o"))
    parser.add_argument("--answer-model", default=os.environ.get("ANSWER_MODEL", "gpt-4o-mini"))
    args = parser.parse_args()
    args.openai_api_key = (os.environ.get("WIKONTIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
                           or os.environ.get("KEY") or os.environ.get("OPENROUTER_KEY"))
    args.qdrant_api_key = os.environ.get("WIKONTIC_QDRANT_API_KEY")
    if not args.openai_api_key or not args.qdrant_url or args.hf_model_path is None:
        parser.error("set OPENAI_API_KEY, WIKONTIC_QDRANT_URL and HF_MODEL_PATH")
    if args.qdrant_timeout < 1:
        parser.error("--qdrant-timeout must be positive")
    args.hf_model_path = args.hf_model_path.expanduser().resolve()
    args.qdrant_url = args.qdrant_url.rstrip("/")

    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    logging.basicConfig(level=logging.INFO)
    try:
        assert_http_url(args.qdrant_url, what="Qdrant URL")
        assert_http_url(args.openai_base_url, what="OpenAI base URL")
        with WikonticServer((args.host, args.port), args.index_dir, args) as server:
            while not stopping:
                server.handle_request()
    except Exception as exc:
        parser.exit(1, f"Cannot serve Wikontic index: {exc}\n")


if __name__ == "__main__":
    main()
