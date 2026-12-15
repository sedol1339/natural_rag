"""Minimal reference engine for the Natural RAG HTTP contract."""

import logging
from time import perf_counter
from uuid import UUID

from natural_rag_evals.rest_api_rag.arguments import server_parser
from natural_rag_evals.rest_api_rag.index_manifest import (
    PUBLIC_FIELDS,
    create_manifest,
    ensure_index_empty,
    write_staging_json,
)
from natural_rag_evals.rest_api_rag.protocol import (
    fingerprint, validate_agent_description, validate_documents,
)
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, parse_json


ENGINE_VERSION = "1"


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
    validate_agent_description(manifest.get("agent_description"))
    documents = index.get("documents")
    validate_documents(documents, check_fields_first=False)
    if manifest.get("corpus_fingerprint") != fingerprint(documents):
        raise ValueError("index corpus fingerprint mismatch")
    return index


class DemoServer(EngineServer):
    request_timeout = None
    max_request_bytes = 1024 * 1024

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
        super().__init__(address)

    def health(self):
        if self.index is None:
            return {"engine": "demo", "state": "empty"}
        return {
            "engine": "demo",
            "state": "ready",
            **{name: self.index["manifest"][name] for name in PUBLIC_FIELDS},
        }

    def build(self, request):
        ensure_index_empty(self.index_dir, has_index=self.index is not None)
        params = request.get("params")
        documents = request.get("documents")
        validate_params(params, "index")
        agent_description = validate_agent_description(request.get("agent_description"))
        validate_documents(documents, check_fields_first=False)
        manifest = create_manifest(ENGINE_VERSION, params, documents)
        if agent_description is not None:
            manifest["agent_description"] = agent_description
        # A leftover staging file makes an interrupted build visible at startup.
        staging_path = self.index_dir / "index.json.tmp"
        try:
            started = perf_counter()
            write_staging_json(staging_path, {"manifest": manifest, "documents": documents}, mode="xb", sync=False)
            index_seconds = perf_counter() - started
            saved = read_index(staging_path)
            staging_path.replace(self.index_path)
        except OSError as exc:
            logging.getLogger(__name__).exception("index I/O failed")
            raise APIError(500, "index I/O failed") from exc
        self.index = saved
        return {"index_id": manifest["index_id"], "count": len(documents), "index_seconds": index_seconds}

    def answer(self, request):
        validate_params(request.get("params"), "answer")
        if self.index is None:
            raise APIError(409, "index is empty")
        if request.get("index_id") != self.index["manifest"]["index_id"]:
            raise APIError(409, "index_id does not match the open index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        started = perf_counter()
        question = question.casefold()
        description = (self.index["manifest"].get("agent_description") or "").casefold()
        match = None
        for document in self.index["documents"]:
            title = (document["title"] or document["id"]).casefold()
            if title in question:
                match = document
                break
            if match is None and title in description:
                match = document

        result = {"answer": ""}
        if match is not None:
            result["answer"] = match["text"].strip()
        if request["params"].get("debug"):
            result["debug"] = {
                "fragments": [match["text"]] if match is not None else [],
                "document_ids": [match["id"]] if match is not None else [],
                "answer_seconds": perf_counter() - started,
            }
        return result


def main():
    parser = server_parser(__doc__)
    args = parser.parse_args()
    try:
        server = DemoServer((args.host, args.port), args.index_dir)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(1, f"Cannot start demo server: {exc}\n")
    with server:
        server.serve_forever()


if __name__ == "__main__":
    main()
