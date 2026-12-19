"""Agent over unmodified documents with tools in a separate sandbox."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
from time import perf_counter

from components.agent import Sandbox, run_agent
from components.guide import GREP_TOOLS, build_guide
from components.tools import tool_names, valid_path
from natural_rag_evals.rest_api_rag.arguments import server_parser
from natural_rag_evals.rest_api_rag.index_manifest import (
    INDEX_DONE, can_open_index, create_manifest, index_health, reset_index_dir,
    write_staging_json,
)
from natural_rag_evals.rest_api_rag.protocol import validate_agent_description, validate_documents
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, run_server

VERSION = "2"


def filename(i, doc):
    if "text_path" in doc["metadata"]:
        path = doc["metadata"]["text_path"]
        if not valid_path(path):
            raise ValueError("invalid metadata.text_path")
        return f"docs/{path}"
    # Older API clients may supply arbitrary IDs with no source filename.
    return f"docs/{i:06d}.txt"


class AgentServer(EngineServer):
    max_request_bytes = 1024**3
    request_timeout = None

    def __init__(self, options):
        self.options = options
        with ExitStack() as resources:
            self._open_index(options, resources)
            self.sandbox = Sandbox(options.sandbox_socket)
            resources.callback(self.sandbox.close)
            super().__init__((options.host, options.port))
            self.resources = resources.pop_all()

    def _open_index(self, options, resources):
        self.retriever = None
        self.dense_index = None
        if getattr(options, "dense_top_k", None):
            from natural_rag_evals.rest_api_rag.dense import DenseIndex, DenseRetriever

            self.retriever = DenseRetriever(resources, options)
        self.root = options.index_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "manifest.json"
        self.staging = self.root / "manifest.tmp"
        self.manifest = None
        self.guide = None
        if can_open_index(self.path, self.staging) and (self.root / INDEX_DONE).exists():
            manifest = json.loads(self.path.read_bytes())
            if self.retriever is None:
                self.manifest = manifest
            elif manifest.get("build_settings") == self.retriever.build_settings:
                self.dense_index = DenseIndex.load(self.root, manifest)
                self.manifest = manifest
            if self.manifest and self.manifest.get("guide_model"):
                self.guide = (self.root / "llms.txt").read_bytes().decode()

    def server_close(self):
        self.resources.close()
        super().server_close()

    def health(self):
        return dict(index_health("agent", self.manifest), accepts_text_path=True)

    def build(self, request):
        if request.get("params") != {}:
            raise ValueError("index params must be empty")
        documents = validate_documents(request.get("documents"))
        description = validate_agent_description(request.get("agent_description"))
        paths = [filename(i, doc) for i, doc in enumerate(documents, 1)]
        if len(set(paths)) != len(paths):
            raise ValueError("duplicate document path")
        started = perf_counter()
        manifest = create_manifest(VERSION, {}, documents, agent_description=description,
                                   guide_model=self.options.guide_model)
        self.manifest = None
        self.guide = None
        self.dense_index = None
        try:
            reset_index_dir(self.root)
            (self.root / "docs").mkdir()
            with (self.root / "catalog.jsonl").open("x", encoding="utf-8") as catalog:
                for path, doc in zip(paths, documents, strict=True):
                    target = self.root / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as file:
                        file.write(doc["text"].encode())
                    entry = {k: v for k, v in doc.items() if k != "text"}
                    print(json.dumps(dict(entry, file=path), ensure_ascii=False), file=catalog)
            if self.retriever:
                files = {doc["id"]: path for doc, path in zip(documents, paths, strict=True)}
                try:
                    self.dense_index = self.retriever.build(documents, manifest, files=files)
                except Exception as exc:
                    raise APIError(502, f"Dense indexing failed ({type(exc).__name__})") from exc
                self.dense_index.save(self.root)
            if self.options.guide_model:
                guide, trace = build_guide(self.options, self.sandbox, description)
                write_staging_json(self.options.guide_trace, trace, mode="wb")
                (self.root / "llms.txt").write_bytes(guide.encode())
                manifest["guide_usage"] = [s["usage"] for s in trace["steps"]]
                self.guide = guide
            write_staging_json(self.staging, manifest, mode="xb")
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
        context = None
        if self.retriever:
            try:
                context = self.retriever.search(self.dense_index, question, self.options.dense_top_k)
            except Exception as exc:
                raise APIError(502, f"Dense retrieval failed ({type(exc).__name__})") from exc
        try:
            return run_agent(
                self.options, self.sandbox, question, self.manifest["agent_description"],
                params, self.guide, context=context, require_first_tool=self.options.require_first_tool,
            )
        except APIError:
            raise
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise APIError(502, f"model or sandbox failure ({type(exc).__name__})") from exc


if __name__ == "__main__":
    from natural_rag_evals.rest_api_rag.dense import add_dense_arguments, validate_dense_arguments

    parser = server_parser(__doc__)
    add_dense_arguments(parser)
    parser.add_argument("--dense-top-k", type=int, help="Retrieve passages before the first tool call")
    parser.add_argument("--guide-model")
    parser.add_argument("--guide-trace", type=Path, default=Path("/work/llms.debug.json"))
    parser.add_argument("--guide-steps", type=int, default=32)
    parser.add_argument("--tools", type=tool_names, required=True)
    parser.add_argument("--require-first-tool", action="store_true")
    parser.add_argument("--openai-base-url", default="https://api.openai.com/v1")
    parser.add_argument("--llm-model", default="gpt-4o-mini")
    parser.add_argument("--max-completion-tokens", type=int, help="Token limit per answer-model completion")
    parser.add_argument("--sandbox-socket", default="/ipc/agent.sock")
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--max-calls", type=int, default=24)
    parser.add_argument("--model-timeout", type=int, default=120)
    args = parser.parse_args()
    if args.dense_top_k is not None:
        if args.dense_top_k < 1:
            parser.error("dense-top-k must be positive")
        args.openai_api_key = os.getenv("OPENAI_API_KEY")
        validate_dense_arguments(parser, args)
    if args.guide_model:
        if "bash" not in args.tools and not set(GREP_TOOLS).issubset(args.tools):
            parser.error("guide generation requires bash or all of grep, read_file, list_files")
        if args.guide_steps < 2:
            parser.error("guide generation requires >= 2 guide steps")
    if args.max_steps < 2 or args.max_calls < 1 or args.model_timeout < 1:
        parser.error("expected max-steps >= 2 and positive limits")
    if args.max_completion_tokens is not None and args.max_completion_tokens < 1:
        parser.error("--max-completion-tokens must be positive")
    run_server(lambda: AgentServer(args))
