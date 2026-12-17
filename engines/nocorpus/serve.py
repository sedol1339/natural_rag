"""Answer questions with a text-only OpenRouter completion."""

import json
import os
import re
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from natural_rag_evals.rest_api_rag.arguments import server_parser
from natural_rag_evals.rest_api_rag.index_manifest import (
    INDEX_DONE,
    can_open_index,
    create_manifest,
    index_health,
    reset_index_dir,
    validate_manifest_identifiers,
    write_staging_json,
)
from natural_rag_evals.rest_api_rag.protocol import json_bytes, validate_agent_description, validate_documents
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, run_server

VERSION = "1"


class NoCorpusServer(EngineServer):
    max_request_bytes = 1024**3
    request_timeout = None

    def __init__(self, options, api_key):
        self.options = options
        self.api_key = api_key
        self.root = options.index_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "manifest.json"
        self.staging = self.root / "manifest.tmp"
        self.manifest = None
        if can_open_index(self.path, self.staging) and (self.root / INDEX_DONE).exists():
            manifest = json.loads(self.path.read_bytes())
            validate_manifest_identifiers(manifest)
            validate_agent_description(manifest.get("agent_description"))
            if manifest.get("engine_version") != VERSION or manifest.get("params") != {}:
                raise ValueError("incompatible nocorpus manifest")
            self.manifest = manifest
        super().__init__((options.host, options.port))

    def health(self):
        return index_health("nocorpus", self.manifest)

    def build(self, request):
        if request.get("params") != {}:
            raise ValueError("index params must be empty")
        started = perf_counter()
        documents = validate_documents(request.get("documents"))
        description = validate_agent_description(request.get("agent_description"))
        # The evaluation CLI checks the corpus fingerprint before sending questions.
        manifest = create_manifest(VERSION, {}, documents, agent_description=description)
        self.manifest = None
        try:
            reset_index_dir(self.root)
            write_staging_json(self.staging, manifest, mode="xb")
            self.staging.replace(self.path)
            (self.root / INDEX_DONE).touch(exist_ok=False)
        except OSError as exc:
            raise APIError(500, "index I/O failed") from exc
        self.manifest = manifest
        return {"index_id": manifest["index_id"], "count": 0, "index_seconds": perf_counter() - started}

    def answer(self, request):
        if self.manifest is None or request.get("index_id") != self.manifest["index_id"]:
            raise APIError(409, "missing or mismatched index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("expected non-empty question")
        if request.get("params") != {}:
            raise ValueError("answer params must be empty")

        messages = []
        if (description := self.manifest.get("agent_description")) is not None:
            messages.append({"role": "system", "content": description})
        messages.append({"role": "user", "content": question})
        payload = {
            "model": self.options.llm_model,
            "messages": messages,
            # Override the account default. Server tools are opt-in via `tools`.
            "plugins": [{"id": "web", "enabled": False}],
        }
        if self.options.max_completion_tokens is not None:
            payload["max_tokens"] = self.options.max_completion_tokens
        model_request = Request(
            self.options.openai_base_url.rstrip("/") + "/chat/completions",
            data=json_bytes(payload),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            with urlopen(model_request, timeout=self.options.model_timeout) as response:
                completion = json.load(response)
            choice = completion["choices"][0]
            finish_reason = choice.get("finish_reason")
            message = choice["message"]
            answer = message.get("content")
        except HTTPError as exc:
            exc.close()
            raise APIError(502, f"OpenRouter returned HTTP {exc.code}") from exc
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise APIError(502, f"OpenRouter completion failure ({type(exc).__name__})") from exc
        if completion.get("error") or choice.get("error") or finish_reason == "error":
            raise APIError(502, "OpenRouter returned a completion error")
        if message.get("tool_calls") or message.get("function_call") or message.get("annotations"):
            raise APIError(502, "OpenRouter returned unexpected tool calls or annotations")
        if isinstance(answer, str) and answer.strip():
            return {"answer": answer}
        if (answer is None or isinstance(answer, str)) and finish_reason in ("length", "stop"):
            return {"answer": "", "extra": {"empty_completion": finish_reason}}
        raise APIError(502, "OpenRouter returned no answer")


if __name__ == "__main__":
    parser = server_parser(__doc__)
    parser.add_argument("--openai-base-url", required=True)
    parser.add_argument("--llm-model", required=True, help="OpenRouter model ID without a variant")
    parser.add_argument("--model-timeout", type=int, default=300)
    parser.add_argument("--max-completion-tokens", type=int)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9._-]+/[a-z0-9._-]+", args.llm_model):
        parser.error("expected a bare OpenRouter model ID (provider/model)")
    if args.model_timeout < 1:
        parser.error("expected a positive model timeout")
    if args.max_completion_tokens is not None and args.max_completion_tokens < 1:
        parser.error("expected a positive completion token limit")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        parser.error("set OPENAI_API_KEY for the model endpoint")
    run_server(lambda: NoCorpusServer(args, api_key))
