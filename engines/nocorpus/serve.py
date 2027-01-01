"""Answer questions with a text-only completion."""

import json
import os
import re
from time import perf_counter
from urllib.error import HTTPError, URLError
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
DENSE_DOCS = "DENSE_DOCS"
AGENT_G = "AGENT_G"
ROUTER_PROMPT = (
    "Choose how to answer the user's question using an available reference corpus. "
    "DENSE_DOCS retrieves and reads relevant documents in one pass. "
    "AGENT_G can search and read the corpus iteratively, at higher cost. "
    "Choose AGENT_G when answering likely requires multiple dependent searches or "
    "combining evidence from several places. Otherwise choose DENSE_DOCS. "
    "Reply with exactly one label: DENSE_DOCS or AGENT_G."
)


def route_decision(answer, finish_reason, *, timed_out=False):
    label = answer.strip() if isinstance(answer, str) else ""
    if timed_out:
        fallback = "timeout"
    elif answer is None or (isinstance(answer, str) and not label):
        fallback = "empty"
    elif finish_reason != "stop" or label not in {DENSE_DOCS, AGENT_G}:
        fallback = "invalid"
    else:
        fallback = None
    return {
        "answer": "",
        "extra": {"route": label if fallback is None else DENSE_DOCS, "route_fallback": fallback},
    }


class NoCorpusServer(EngineServer):
    max_request_bytes = 1024**3
    request_timeout = None

    def __init__(self, options, api_key):
        self.options = options
        self.answer_input = getattr(options, "answer_input", None)
        self.route_question = getattr(options, "route_question", False)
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
        description = ROUTER_PROMPT if self.route_question else self.manifest.get("agent_description")
        if description is not None:
            messages.append({"role": "system", "content": description})
        messages.append({"role": "user", "content": question})
        payload = {
            "model": self.options.llm_model,
            "messages": messages,
        }
        if self.route_question:
            payload.update(temperature=0, seed=0)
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
            error = exc.reason if isinstance(exc, URLError) else exc
            if self.route_question and isinstance(error, TimeoutError):
                return route_decision(None, None, timed_out=True)
            raise APIError(502, f"{provider} completion failure ({type(exc).__name__})") from exc
        if completion.get("error") or choice.get("error") or finish_reason == "error":
            raise APIError(502, f"{provider} returned a completion error")
        if message.get("tool_calls") or message.get("function_call") or message.get("annotations"):
            raise APIError(502, f"{provider} returned unexpected tool calls or annotations")
        if self.route_question:
            return route_decision(answer, finish_reason)
        if isinstance(answer, str) and answer.strip():
            return {"answer": answer}
        if (answer is None or isinstance(answer, str)) and finish_reason in ("length", "stop"):
            return {"answer": "", "extra": {"empty_completion": finish_reason}}
        raise APIError(502, f"{provider} returned no answer")


if __name__ == "__main__":
    parser = server_parser(__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--answer-input", choices=("context", "reference_answer"))
    mode.add_argument("--route-question", action="store_true")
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
    if args.route_question and args.llm_model != "Qwen3.5-4B":
        parser.error("--route-question requires Qwen3.5-4B")
    if args.model_timeout < 1:
        parser.error("expected a positive model timeout")
    if args.max_completion_tokens is not None and args.max_completion_tokens < 1:
        parser.error("expected a positive completion token limit")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        parser.error("set OPENAI_API_KEY for the model endpoint")
    run_server(lambda: NoCorpusServer(args, api_key))
