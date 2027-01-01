"""Answer questions with a text-only completion."""

import json
import os
import re
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from natural_rag.rest_api_rag.arguments import server_parser
from natural_rag.rest_api_rag.index_manifest import (
    INDEX_DONE,
    can_open_index,
    create_manifest,
    index_health,
    reset_index_dir,
    write_staging_json,
)
from natural_rag.rest_api_rag.protocol import json_bytes, validate_agent_description, validate_documents
from natural_rag.rest_api_rag.server import APIError, EngineServer, require_question, run_server

VERSION = "1"


class NoCorpusServer(EngineServer):
    max_request_bytes = 1024**3
    request_timeout = None

    def __init__(self, options, api_key):
        self.options = options
        self.answer_input = getattr(options, "answer_input", None)
        self.api_key = api_key
        self.root = options.index_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "manifest.json"
        self.staging = self.root / "manifest.tmp"
        self.manifest = None
        if can_open_index(self.path, self.staging) and (self.root / INDEX_DONE).exists():
            self.manifest = json.loads(self.path.read_bytes())
        super().__init__((options.host, options.port))

    def health(self):
        return index_health("nocorpus", self.manifest)

    def build(self, request):
        if request.get("params") != {}:
            raise ValueError("index params must be empty")
        started = perf_counter()
        documents = validate_documents(request.get("documents"))
        description = validate_agent_description(request.get("agent_description"))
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
        question = require_question(request, self.manifest)
        if request.get("params") != {}:
            raise ValueError("answer params must be empty")

        if self.answer_input == "reference_answer":
            return {"answer": request["reference_answer"]}

        if context := request.get("context"):
            excerpts = "\n\n".join(f"[{item['doc_id']}]\n{item['text']}" for item in context)
            question = f"Possibly relevant:\n\n{excerpts}\n\nQuestion: {question}"
        messages = []
        if (description := self.manifest.get("agent_description")) is not None:
            messages.append({"role": "system", "content": description})
        messages.append({"role": "user", "content": question})
        payload = {
            "model": self.options.llm_model,
            "messages": messages,
        }
        remote = "/" in self.options.llm_model
        provider = "OpenRouter" if remote else "Local model"
        if remote:
            # Disable account-level web search for OpenRouter completions.
            payload["plugins"] = [{"id": "web", "enabled": False}]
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
            raise APIError(502, f"{provider} returned HTTP {exc.code}") from exc
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise APIError(502, f"{provider} completion failure ({type(exc).__name__})") from exc
        if completion.get("error") or choice.get("error") or finish_reason == "error":
            raise APIError(502, f"{provider} returned a completion error")
        if message.get("tool_calls") or message.get("function_call") or message.get("annotations"):
            raise APIError(502, f"{provider} returned unexpected tool calls or annotations")
        if isinstance(answer, str) and answer.strip():
            return {"answer": answer}
        if (answer is None or isinstance(answer, str)) and finish_reason in ("length", "stop"):
            return {"answer": "", "extra": {"empty_completion": finish_reason}}
        raise APIError(502, f"{provider} returned no answer")


if __name__ == "__main__":
    parser = server_parser(__doc__)
    parser.add_argument("--answer-input", choices=("context", "reference_answer"))
    parser.add_argument("--openai-base-url")
    parser.add_argument("--llm-model", help="Local model ID or OpenRouter provider/model")
    parser.add_argument("--model-timeout", type=int, default=300)
    parser.add_argument("--max-completion-tokens", type=int)
    args = parser.parse_args()
    if args.answer_input == "reference_answer":
        if args.llm_model or args.openai_base_url:
            parser.error("reference_answer does not use a model")
        run_server(lambda: NoCorpusServer(args, None))
        raise SystemExit
    if not args.openai_base_url or not args.llm_model:
        parser.error("set --openai-base-url and --llm-model")
    if not re.fullmatch(r"(?:[a-z0-9._-]+/)?[A-Za-z0-9._-]+", args.llm_model):
        parser.error("expected a local model ID or provider/model")
    if args.model_timeout < 1:
        parser.error("expected a positive model timeout")
    if args.max_completion_tokens is not None and args.max_completion_tokens < 1:
        parser.error("expected a positive completion token limit")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        parser.error("set OPENAI_API_KEY for the model endpoint")
    run_server(lambda: NoCorpusServer(args, api_key))
