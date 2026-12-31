"""Chat Completions loop with bounded tool execution."""

import json
import os
import socket
from contextlib import ExitStack
from copy import copy
from pathlib import Path
from time import perf_counter, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from natural_rag.agent_sandbox.tools import schema
from natural_rag.rest_api_rag.server import APIError


class Sandbox:
    def __init__(self, path):
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(path)
            listener.listen(1)
            listener.settimeout(15)
            self.sock, _ = listener.accept()
        self.sock.settimeout(20)
        self.stream = self.sock.makefile("rb")

    def close(self):
        self.stream.close()
        self.sock.close()

    def __call__(self, request):
        payload = json.dumps(request, ensure_ascii=False).encode() + b"\n"
        if len(payload) > 128 * 1024:
            return {"error": "command too long"}
        self.sock.sendall(payload)
        return json.loads(self.stream.readline(256 * 1024))


def in_flight_budget_retry_after(error):
    if error.code != 402 or error.headers is None:
        return None
    try:
        delay = int(error.headers.get("Retry-After", ""))
        reason = json.load(error)["error"]["metadata"]["reason"]
    except (ValueError, KeyError, TypeError):
        return None
    if reason == "in_flight_budget_exhausted" and delay >= 0:
        return delay
    return None


def complete(options, messages, tools, *, tool_choice="auto"):
    payload = {"model": options.llm_model, "messages": messages}
    if getattr(options, "max_completion_tokens", None) is not None:
        payload["max_completion_tokens"] = options.max_completion_tokens
    if tools:
        payload.update(tools=tools, tool_choice=tool_choice)
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    request = Request(options.openai_base_url.rstrip("/") + "/chat/completions",
                      data=json.dumps(payload).encode(), headers=headers)
    retry_budget = getattr(options, "retry_in_flight_budget", False)
    while True:
        try:
            with urlopen(request, timeout=options.model_timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            with exc:
                delay = in_flight_budget_retry_after(exc) if retry_budget else None
            if delay is None:
                raise APIError(502, f"Chat Completions returned HTTP {exc.code}") from exc
            retry_budget = False
            print(f"{options.llm_model}: in_flight_budget_exhausted, retrying in {delay}s", flush=True)
            sleep(delay)


class Agents:
    """One connection per configured sandbox. Sessions on each connection are sequential."""

    workspace = Path("/workspace")

    def __init__(self, options):
        self.options = options
        self.sandboxes = {}
        with ExitStack() as stack:
            for mode in os.getenv("SANDBOXES", "read").split(","):
                if mode not in ("read", "write") or mode in self.sandboxes:
                    raise ValueError(f"invalid sandbox mode: {mode}")
                path = f"/{mode}-ipc/agent.sock"
                if mode == "read":
                    path = getattr(options, "sandbox_socket", None) or path
                connection = Sandbox(path)
                stack.callback(connection.close)
                self.sandboxes[mode] = connection
            self.resources = stack.pop_all()

    def close(self):
        self.resources.close()

    def run(self, *, sandbox, system, prompt, model=None, max_steps=None, max_calls=None,
            options=None, background=(), debug=True, require_first_tool=False, server_tools=(),
            pending_work=None, max_tool_result_chars=None, return_messages=False):
        """Start a fresh session. Only the write workspace persists between sessions."""
        opts = copy(options if options is not None else self.options)
        if model is not None:
            opts.llm_model = model
        opts.max_steps = max_steps if max_steps is not None else getattr(opts, "max_steps", 16)
        opts.max_calls = max_calls if max_calls is not None else getattr(opts, "max_calls", 24)
        if opts.max_steps < 2 or opts.max_calls < 1:
            raise ValueError("expected max_steps >= 2 and max_calls >= 1")
        if not hasattr(opts, "tools"):
            opts.tools = ["bash"]
        if not hasattr(opts, "model_timeout"):
            opts.model_timeout = 120
        messages = [{"role": "system", "content": system}]
        messages.extend({"role": "user", "content": text} for text in background)
        messages.append({"role": "user", "content": prompt})
        worker = self.sandboxes[sandbox]
        if not server_tools and pending_work is None and max_tool_result_chars is None:
            return run_agent(opts, worker, messages, debug=debug, require_first_tool=require_first_tool,
                             return_messages=return_messages)

        schemas = [schema(name) for name in opts.tools]
        handlers = {}
        for spec, handler in server_tools:
            name = spec["function"]["name"]
            if name in opts.tools or name in handlers:
                raise ValueError(f"duplicate tool: {name}")
            schemas.append(spec)
            handlers[name] = handler
        opts.tools = [*opts.tools, *handlers]

        def dispatch(request):
            handler = handlers.get(request.get("name"))
            return handler(request["args"]) if handler else worker(request)

        return run_agent(opts, dispatch, messages, debug=debug, tool_schemas=schemas,
                         require_first_tool=require_first_tool, pending_work=pending_work,
                         max_tool_result_chars=max_tool_result_chars, return_messages=return_messages)


def run_agent(options, sandbox, messages, *, debug=True, require_first_tool=False, tool_schemas=None,
              max_tool_result_chars=None, pending_work=None, return_messages=False):
    min_calls = getattr(options, "min_calls", 0)
    if not 0 <= min_calls <= options.max_calls:
        raise ValueError("expected 0 <= min_calls <= max_calls")
    started = perf_counter()
    if sandbox({"reset": True}) != {"ok": True}:
        raise APIError(503, "sandbox reset failed")
    tools = [schema(name) for name in options.tools] if tool_schemas is None else tool_schemas
    trace = []
    calls = 0
    executed_calls = 0
    steps = options.max_steps
    keep_final_tool_schemas = getattr(options, "keep_final_tool_schemas", False)
    for step in range(steps):
        remaining_calls = min_calls - executed_calls
        final = step == steps - 1 or calls >= options.max_calls
        if final:
            if remaining_calls > 0:
                raise APIError(502, "tool call minimum not reached before the agent budget was exhausted")
            messages.append({"role": "user", "content": "Give your final answer now using available evidence."})
        elif remaining_calls > 0:
            messages.append({"role": "user", "content": (
                f"Before answering the original question, make at least {remaining_calls} more tool call(s) "
                "to gather or verify relevant evidence. Use the next tool call to investigate the available data."
            )})
        required = not final and (remaining_calls > 0 or (require_first_tool and step == 0))
        if final and keep_final_tool_schemas:
            response = complete(options, messages, tools, tool_choice="none")
        else:
            response = complete(options, messages, [] if final else tools,
                                tool_choice="required" if required else "auto")
        choice = response["choices"][0]
        finish_reason = choice.get("finish_reason")
        if response.get("error") or choice.get("error") or finish_reason == "error":
            raise APIError(502, "model returned a completion error")
        msg = choice["message"]
        record = {"usage": response.get("usage"), "tools": []}
        trace.append(record)
        requests = msg.get("tool_calls") or []
        if not requests:
            if remaining_calls > 0:
                # Retry within the existing step budget, including reasoning-only length completions.
                continue
            if required:
                raise APIError(502, "model did not request a required tool")
            answer = msg.get("content")
            if answer is not None and not isinstance(answer, str):
                raise APIError(502, "invalid model answer")
            if not final and pending_work and (reminder := pending_work()):
                messages.append({"role": "assistant", "content": answer or ""})
                messages.append({"role": "user", "content": reminder})
                continue
            empty = answer is None or not answer.strip()
            result = {"answer": "" if empty else answer}
            if return_messages:
                result["messages"] = [*messages, {"role": "assistant", "content": result["answer"]}]
            if debug:
                result["extra"] = dict(steps=trace, model=options.llm_model, tools=options.tools,
                                       answer_seconds=perf_counter() - started)
            if empty:
                result.setdefault("extra", {})["empty_completion"] = (
                    "length" if finish_reason == "length" else "stop"
                )
            return result
        if final:
            raise APIError(502, "model requested tools on final step")
        messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": requests})
        for call in requests:
            tool_started = perf_counter()
            func = call["function"]
            if calls >= options.max_calls:
                result = {"error": "tool budget exhausted"}
            elif func["name"] not in options.tools:
                result = {"error": "unknown tool"}
            else:
                calls += 1
                try:
                    args = json.loads(func["arguments"])
                except ValueError:
                    result = {"error": "invalid JSON arguments"}
                else:
                    result = sandbox({"name": func["name"], "args": args})
                    executed_calls += 1
            content = json.dumps(result, ensure_ascii=False)
            if max_tool_result_chars is not None and len(content) > max_tool_result_chars:
                content = content[:max_tool_result_chars - 4] + " ..."
                result = content
            record["tools"].append({
                "tool_call_id": call["id"], "function": func, "result": result,
                "start_seconds": tool_started - started,
                "duration_seconds": perf_counter() - tool_started,
            })
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": content})
