"""Loopback proxy for OpenAI-compatible model requests."""

import base64
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import signal
from threading import Lock, Thread
from time import perf_counter

import httpx

from .recorder import Recorder


def body_value(data):
    try:
        return json.loads(data)
    except ValueError:
        return {"raw_base64": base64.b64encode(data).decode()}


def public_headers(headers):
    return {key: value for key, value in headers.items()
            if key.lower() in {"content-type", "content-length", "user-agent", "date",
                               "retry-after", "x-request-id", "server-timing", "x-ttft-ms"}
            or key.lower().startswith("x-ratelimit-")}


def require_strict_schema_support(body):
    response_format = body.get("response_format")
    if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
        return False
    schema = response_format.get("json_schema")
    if not isinstance(schema, dict) or schema.get("strict") is not True:
        return False
    provider = body.setdefault("provider", {})
    if not isinstance(provider, dict) or "require_parameters" in provider:
        return False
    provider["require_parameters"] = True
    return True


class Proxy(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 128

    def __init__(self):
        super().__init__(("127.0.0.1", int(os.environ["LLM_PROXY_PORT"])), Handler)
        root = os.getenv("LLM_PROXY_ROOT")
        self.recorder = Recorder(Path(root) if root else None)
        self.owner_pid = int(os.getenv("LLM_PROXY_OWNER_PID", "0"))
        self.routes = {}
        self.routes_lock = Lock()
        self.log_embeddings = os.getenv("LLM_LOG_EMBEDDINGS", "off") == "full"
        self.openrouter_proxy = os.getenv("OPENROUTER_PROXY") or None
        self.clients = {
            "local": httpx.Client(trust_env=False, timeout=3600),
            "openrouter": httpx.Client(trust_env=False, timeout=3600,
                                       proxy=self.openrouter_proxy),
        }

    def stop(self, *_):
        Thread(target=self.shutdown, daemon=True).start()

    def service_actions(self):
        if self.owner_pid and os.getppid() != self.owner_pid:
            self.stop()

    def register(self, data):
        model = data.get("model")
        backend = data.get("backend")
        client = backend
        if not isinstance(model, str) or not model:
            raise ValueError("invalid model")
        if backend == "local":
            port = int(data["port"])
            if not 0 < port < 65536 or port == self.server_port:
                raise ValueError("invalid vLLM port")
            url = f"http://127.0.0.1:{port}/v1"
            key = os.environ["LLM_VLLM_KEY"]
        elif backend == "openrouter":
            url = "https://openrouter.ai/api/v1"
            key = data.get("api_key", os.getenv("OPENROUTER_KEY"))
            if not isinstance(key, str) or not key:
                raise ValueError("OPENROUTER_KEY is required for the OpenRouter backend")
            proxy = data.get("proxy", self.openrouter_proxy) or None
            if proxy is not None and not isinstance(proxy, str):
                raise ValueError("invalid OpenRouter proxy")
            if proxy != self.openrouter_proxy:
                client = (backend, proxy)
        else:
            raise ValueError("invalid backend")
        route = (backend, url, key, client)
        with self.routes_lock:
            if self.routes.get(model, route) != route and data.get("replace") is not True:
                raise ValueError("model already registered with different routing settings")
            if client not in self.clients:
                self.clients[client] = httpx.Client(trust_env=False, timeout=3600, proxy=proxy)
            self.routes[model] = route


class Handler(BaseHTTPRequestHandler):
    server: Proxy
    timeout = 300

    def reply(self, status, data, headers=None):
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Type", (headers or {}).get("content-type", "application/json"))
        for name, value in (headers or {}).items():
            if name in {"retry-after", "x-request-id", "x-should-retry"} or name.startswith("x-ratelimit-"):
                self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/admin/health":
            self.reply(200, json.dumps({"pid": os.getpid()}, separators=(",", ":")).encode())
        elif self.path == "/v1/models":
            models = [{"id": name, "object": "model"} for name in self.server.routes.copy()]
            self.reply(200, json.dumps({"object": "list", "data": models}).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        start = perf_counter()
        started_at = datetime.now(UTC).isoformat()
        admin = self.path.startswith("/admin/")
        if not self.headers.get("Content-Length", "").isdigit():
            self.send_error(411)
            return
        if admin:
            try:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not isinstance(payload, dict):
                    raise ValueError("expected object")
                if self.path == "/admin/logging":
                    self.server.recorder.switch(payload["directory"])
                elif self.path == "/admin/logging/root":
                    self.server.recorder.set_root(payload["root"])
                elif self.path == "/admin/models/stop":
                    with self.server.routes_lock:
                        self.server.routes.clear()
                    self.server.recorder.switch(None)
                elif self.path == "/admin/models":
                    self.server.register(payload)
                else:
                    self.send_error(404)
                    return
            except (ValueError, KeyError, TypeError) as exc:
                self.send_error(400, str(exc))
            except OSError:
                logging.exception("Cannot switch request directory")
                self.send_error(500, "request logging failed")
            else:
                root = self.server.recorder.root
                self.reply(200, json.dumps({"root": str(root) if root is not None else None}).encode())
            return

        endpoint = self.path.removeprefix("/v1")
        if self.path not in {"/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/responses"}:
            self.send_error(404)
            return
        timing = {}
        record = dict(schema_version=1, started_at=started_at, endpoint=self.path,
                      timing_ms=timing, error=None, response=None,
                      request=dict(method="POST", headers=public_headers(self.headers)))
        directory = None
        if endpoint != "/embeddings" or self.server.log_embeddings:
            try:
                directory = self.server.recorder.begin(record, self.headers)
            except ValueError as exc:
                self.send_error(400, str(exc))
                return

        def mark(event):
            timing[event] = round((perf_counter() - start) * 1000, 3)

        try:
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            mark("request_received")
            body = body_value(raw)
            record["request"]["body"] = body
            model = body.get("model") if isinstance(body, dict) else None
            record["model"] = model
            headers = {}
            route = self.server.routes.get(model) if isinstance(model, str) else None
            if route is None:
                status, result = 400, b'{"error":{"message":"unknown model"}}'
            elif body.get("stream"):
                status, result = 400, b'{"error":{"message":"streaming is disabled"}}'
            else:
                backend, base, key, client = route
                record["backend"] = backend
                if (backend == "openrouter" and endpoint == "/chat/completions"
                        and require_strict_schema_support(body)):
                    raw = json.dumps(body).encode()
                outgoing = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
                for name in ("OpenAI-Beta", "X-Request-ID", "Idempotency-Key", "HTTP-Referer", "X-Title"):
                    if name in self.headers:
                        outgoing[name] = self.headers[name]
                mark("upstream_sent")
                chunks = []
                try:
                    with self.server.clients[client].stream(
                        "POST", base + endpoint, content=raw, headers=outgoing,
                    ) as response:
                        mark("response_headers")
                        status, headers = response.status_code, response.headers
                        for chunk in response.iter_bytes():
                            if not chunks:
                                mark("first_body_bytes")
                            chunks.append(chunk)
                        mark("response_complete")
                    result = b"".join(chunks)
                except httpx.HTTPError as exc:
                    record["error"] = type(exc).__name__
                    if chunks:
                        record["partial_response"] = body_value(b"".join(chunks))
                    status = 504 if isinstance(exc, httpx.TimeoutException) else 502
                    headers = {}
                    result = json.dumps({"error": {"message": record["error"]}}).encode()
            if directory:
                record["response"] = dict(status=status, headers=public_headers(headers),
                                          body=body_value(result))
            self.reply(status, result, headers)
            mark("client_sent")
        except OSError as exc:
            record["client_error"] = type(exc).__name__
        finally:
            if directory:
                mark("finished")
                self.server.recorder.submit(directory, record)


def main():
    with Proxy() as server:
        try:
            if directory := os.getenv("LLM_PROXY_LOG_DIRECTORY"):
                server.recorder.switch(directory)
            signal.signal(signal.SIGTERM, server.stop)
            signal.signal(signal.SIGINT, server.stop)
            server.serve_forever()
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    server.recorder.pool.shutdown()
    for client in server.clients.values():
        client.close()
    if server.recorder.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
