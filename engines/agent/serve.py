"""Agent over unmodified documents with tools in a separate sandbox."""

import json
from time import perf_counter

from components.agent import Sandbox, run_agent
from components.tools import tool_names
from natural_rag_evals.rest_api_rag.arguments import server_parser
from natural_rag_evals.rest_api_rag.index_manifest import (
    INDEX_DONE, can_open_index, create_manifest, index_health, reset_index_dir,
    validate_manifest_identifiers, write_staging_json,
)
from natural_rag_evals.rest_api_rag.protocol import fingerprint, validate_agent_description, validate_documents
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, run_server

VERSION = "1"


def filename(i):
    return f"docs/{i:06d}.txt"


def read_index(root, manifest):
    validate_manifest_identifiers(manifest)
    if manifest["engine_version"] != VERSION:
        raise ValueError("incompatible agent index")
    documents = []
    with (root / "catalog.jsonl").open(encoding="utf-8") as catalog:
        for i, line in enumerate(catalog, 1):
            doc = json.loads(line)
            if doc.pop("file") != filename(i):
                raise ValueError("invalid catalog path")
            doc["text"] = (root / filename(i)).read_bytes().decode()
            documents.append(doc)
    if (fingerprint(validate_documents(documents)) != manifest["corpus_fingerprint"]
            or len(list((root / "docs").iterdir())) != len(documents)):
        raise ValueError("corpus fingerprint mismatch")
    return manifest


class AgentServer(EngineServer):
    max_request_bytes = 1024**3
    request_timeout = None

    def __init__(self, options):
        self.options = options
        self.sandbox = Sandbox(options.sandbox_socket)
        self.root = options.index_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "manifest.json"
        self.staging = self.root / "manifest.tmp"
        self.manifest = None
        if can_open_index(self.path, self.staging) and (self.root / INDEX_DONE).exists():
            self.manifest = read_index(self.root, json.loads(self.path.read_bytes()))
        super().__init__((options.host, options.port))

    def server_close(self):
        self.sandbox.close()
        super().server_close()

    def health(self):
        return index_health("agent", self.manifest)

    def build(self, request):
        if request.get("params") != {}:
            raise ValueError("index params must be empty")
        documents = validate_documents(request.get("documents"))
        description = validate_agent_description(request.get("agent_description"))
        started = perf_counter()
        manifest = create_manifest(VERSION, {}, documents, agent_description=description)
        self.manifest = None
        try:
            reset_index_dir(self.root)
            write_staging_json(self.staging, manifest, mode="xb")
            (self.root / "docs").mkdir()
            with (self.root / "catalog.jsonl").open("x", encoding="utf-8") as catalog:
                for i, doc in enumerate(documents, 1):
                    path = filename(i)
                    (self.root / path).write_bytes(doc["text"].encode())
                    entry = {k: v for k, v in doc.items() if k != "text"}
                    print(json.dumps(dict(entry, file=path), ensure_ascii=False), file=catalog)
            read_index(self.root, manifest)
            self.staging.replace(self.path)
            (self.root / INDEX_DONE).touch(exist_ok=False)
        except OSError as exc:
            raise APIError(500, "index I/O failed") from exc
        self.manifest = manifest
        return dict(index_id=manifest["index_id"], count=len(documents), index_seconds=perf_counter() - started)

    def answer(self, request):
        if not self.manifest or request.get("index_id") != self.manifest["index_id"]:
            raise APIError(409, "missing or mismatched index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("expected non-empty question")
        params = request.get("params")
        if (not isinstance(params, dict) or params.keys() - {"debug", "max_steps"}
                or type(params.get("debug", True)) is not bool
                or type(params.get("max_steps", 2)) is not int or params.get("max_steps", 2) < 2):
            raise ValueError("expected debug (boolean), max_steps (integer >= 2)")
        try:
            return run_agent(self.options, self.sandbox, question, self.manifest["agent_description"], params)
        except APIError:
            raise
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise APIError(502, f"model or sandbox failure ({type(exc).__name__})") from exc


if __name__ == "__main__":
    parser = server_parser(__doc__)
    parser.add_argument("--tools", type=tool_names, required=True)
    parser.add_argument("--openai-base-url", default="https://api.openai.com/v1")
    parser.add_argument("--llm-model", default="gpt-4o-mini")
    parser.add_argument("--sandbox-socket", default="/ipc/agent.sock")
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--max-calls", type=int, default=24)
    parser.add_argument("--model-timeout", type=int, default=120)
    args = parser.parse_args()
    if args.max_steps < 2 or args.max_calls < 1 or args.model_timeout < 1:
        parser.error("expected max-steps >= 2 and positive limits")
    run_server(lambda: AgentServer(args))
