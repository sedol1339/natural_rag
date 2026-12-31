"""Manage model servers and route OpenAI-compatible requests to local models and OpenRouter."""

import argparse
import base64
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
from pathlib import Path
import secrets
import signal
import sqlite3
from threading import Event, Lock, Thread
from time import monotonic, perf_counter, sleep

import httpx

from .cache import ResponseCache, cacheable_response, request_key
from .control import token_path
from .models import LocalModel, Spec
from .recorder import Recorder
from .warm import IDLE_SECONDS, WarmRun, checkout_revision, isolate_qwen4_chat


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

    def __init__(self, *, openrouter_ttft=None):
        self.openrouter_ttft = (os.getenv("LLM_PROXY_OPENROUTER_TTFT", "0") != "0"
                                if openrouter_ttft is None else openrouter_ttft)
        default_cache_path = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "natural-rag/model-cache.sqlite3"
        cache_path = os.getenv("LLM_PROXY_CACHE_PATH", str(default_cache_path))
        self.cache = ResponseCache(Path(cache_path).expanduser().resolve()) if cache_path else None
        super().__init__(("127.0.0.1", int(os.getenv("LLM_PROXY_PORT", "8100"))), Handler)
        root = os.getenv("LLM_PROXY_ROOT")
        self.recorder = Recorder(Path(root) if root else None)
        self.token = secrets.token_hex()
        self.local_models = {}
        self.cancelled = Event()
        self.closing = False
        self.stop_lock = Lock()
        self.released = False
        self.revision = checkout_revision()
        self.warm_run = None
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
        self.closing = True
        self.cancelled.set()
        Thread(target=self.shutdown, daemon=True).start()

    def service_actions(self):
        if self.routes_lock.acquire(blocking=False):
            try:
                self.reap()
                if (self.warm_run and self.warm_run.expires_at is not None
                        and monotonic() >= self.warm_run.expires_at):
                    self.clear_models()
            finally:
                self.routes_lock.release()

    def reap(self):
        for name, instance in list(self.local_models.items()):
            if instance.process.poll() is not None:
                logging.error("Model server exited for %s", name)
                self.routes.pop(name, None)
                self.local_models.pop(name).stop()

    def warm_start(self, data):
        with self.routes_lock:
            if self.closing or self.cancelled.is_set():
                raise RuntimeError("Model shutdown in progress")
            self.reap()
            incoming = WarmRun.from_request(data, self.server_port, self.revision)
            reuse = data.get("reuse") is True
            if reuse:
                if (not self.released or not self.warm_run or not self.warm_run.can_reuse(incoming)
                        or not self.warm_models_ready(incoming)):
                    raise ValueError("No matching healthy released warm model pool")
            elif self.routes or self.local_models:
                raise ValueError("Warm pool cold start requires an empty model service")
            self.recorder.set_root(incoming.root)
            self.log_embeddings = data.get("log_embeddings", self.log_embeddings)
            self.released = False
            self.warm_run = incoming
            logging.info("Warm Qwen4 Dense pool: %s; isolated APC enabled", "reused" if reuse else "loading")

    def warm_models_ready(self, session):
        if set(self.routes) != session.specs.keys() or set(self.local_models) != session.specs.keys():
            return False
        for name, spec in session.specs.items():
            instance = self.local_models[name]
            if instance.spec != spec or instance.process.poll() is not None:
                return False
            try:
                response = self.clients["local"].get(
                    f"http://127.0.0.1:{instance.port}/health",
                    headers={"Authorization": f"Bearer {instance.key}"}, timeout=2,
                )
                if not response.is_success:
                    return False
            except httpx.HTTPError:
                return False
        return True

    def clear_models(self):
        self.routes.clear()
        for instance in self.local_models.values():
            instance.stop()
        self.local_models.clear()
        self.warm_run = None
        self.released = False
        self.recorder.switch(None)

    def check_root(self, data):
        if data.get("root") and str(self.recorder.root) != data["root"]:
            raise ValueError("The proxy is serving a different request directory")

    def configure(self, data):
        with self.routes_lock:
            if self.routes and not self.released:
                self.check_root(data)
            if self.warm_run and self.released:
                self.clear_models()
            if str(self.recorder.root) != data["root"]:
                self.recorder.set_root(data["root"])
            self.released = False
            self.log_embeddings = data.get("log_embeddings", self.log_embeddings)

    def release(self, data):
        with self.routes_lock:
            self.check_root(data)
            if self.warm_run and not self.warm_models_ready(self.warm_run):
                self.clear_models()
                return
            self.recorder.switch(None)
            if self.warm_run:
                self.warm_run.expires_at = monotonic() + IDLE_SECONDS
            self.released = True

    def stop_models(self, data):
        with self.stop_lock:
            self.check_root(data)
            self.cancelled.set()
            try:
                with self.routes_lock:
                    self.check_root(data)
                    self.clear_models()
            finally:
                if not self.closing:
                    self.cancelled.clear()

    def register(self, data):
        with self.routes_lock:
            if self.closing or self.cancelled.is_set():
                raise RuntimeError("Model shutdown in progress")
            self.check_root(data)
            self.reap()
            if self.warm_run and self.warm_run.specs.get(data.get("model")) != Spec.parse(data, self.server_port):
                raise ValueError("Registration does not match the warm pool model plan")
            self._register(data)
            self.released = False

    def _register(self, data):
        model = data.get("model")
        backend = data.get("backend")
        client = backend
        if not isinstance(model, str) or not model:
            raise ValueError("invalid model")
        if backend in {"local", "llama"}:
            client = "local"
            spec = Spec.parse(data, self.server_port)
            if model in self.routes:
                if model in self.local_models and self.local_models[model].spec == spec:
                    return
                raise ValueError("The model is already registered with different parameters")
            instance = LocalModel.launch(spec, self.clients["local"], self.cancelled)
            self.local_models[model] = instance
            url = f"http://127.0.0.1:{instance.port}/v1"
            key = instance.key
            identity = (backend, spec.path, spec.args)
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
            identity = (backend, url, key)
        else:
            raise ValueError("invalid backend")
        route = (backend, url, key, client, identity)
        if self.routes.get(model, route) != route:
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
            if self.path != "/admin/logging" and not secrets.compare_digest(
                self.headers.get("Authorization", "").encode(), ("Bearer " + self.server.token).encode()
            ):
                self.reply(403, b'{"error":"invalid admin token"}')
                return
            try:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not isinstance(payload, dict):
                    raise ValueError("expected object")
                if self.path == "/admin/logging":
                    self.server.check_root(payload)
                    self.server.recorder.switch(payload["directory"])
                elif self.path == "/admin/logging/root":
                    self.server.configure(payload)
                elif self.path == "/admin/models/warm":
                    self.server.warm_start(payload)
                elif self.path == "/admin/models/release":
                    self.server.release(payload)
                elif self.path == "/admin/models/stop":
                    self.server.stop_models(payload)
                elif self.path == "/admin/models":
                    self.server.register(payload)
                else:
                    self.send_error(404)
                    return
            except (ValueError, KeyError, TypeError) as exc:
                self.reply(400, json.dumps({"error": str(exc)}, ensure_ascii=False).encode())
            except (OSError, RuntimeError) as exc:
                logging.exception("Model service error")
                self.reply(500, json.dumps({"error": str(exc)}, ensure_ascii=False).encode())
            else:
                root = self.server.recorder.root
                self.reply(200, json.dumps({"root": str(root) if root is not None else None}).encode())
            return

        endpoint = self.path.removeprefix("/v1")
        if self.path not in {
            "/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/responses", "/v1/rerank",
        }:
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
        cache = self.server.cache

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
            warm_run = self.server.warm_run
            route = self.server.routes.get(model) if isinstance(model, str) else None
            if warm_run and warm_run.expires_at is not None:
                status, result = 503, b'{"error":{"message":"Warm model pool is idle"}}'
            elif route is None:
                status, result = 400, b'{"error":{"message":"unknown model"}}'
            elif body.get("stream"):
                status, result = 400, b'{"error":{"message":"streaming is disabled"}}'
            else:
                backend, base, key, client, identity = route
                record["backend"] = backend
                if (backend == "openrouter" and endpoint == "/chat/completions"
                        and require_strict_schema_support(body)):
                    raw = json.dumps(body).encode()
                outgoing = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
                for name in ("OpenAI-Beta", "X-Request-ID", "Idempotency-Key", "HTTP-Referer", "X-Title"):
                    if name in self.headers:
                        outgoing[name] = self.headers[name]
                try:
                    cache_key = request_key(identity, self.path, raw, outgoing) if cache else None
                    saved = cache.get(cache_key) if cache else None
                    if saved is not None:
                        status, headers, result = saved
                    else:
                        upstream_body = isolate_qwen4_chat(
                            raw, body, backend, self.path, model, warm_run,
                        )
                        if upstream_body is not raw:
                            record["isolated_apc"] = True
                        status, headers, result = self.forward(
                            client, base + endpoint, upstream_body, outgoing, record, mark,
                        )
                        if cache and cacheable_response(status, headers, result):
                            saved = cache.store(cache_key, status, headers, result)
                            if saved is not None:
                                status, headers, result = saved
                    if cache:
                        record["cache_hit"] = saved is not None
                    if (backend == "openrouter" and self.server.openrouter_ttft
                            and endpoint in {"/chat/completions", "/completions", "/responses"}
                            and not record.get("cache_hit") and cacheable_response(status, headers, result)):
                        result = self.openrouter_metrics(client, base, outgoing, result, started_at, timing, mark)
                except sqlite3.Error:
                    logging.exception("Model response cache failed")
                    record["error"] = "Model response cache failed"
                    status, headers = 500, {}
                    result = b'{"error":{"message":"Model response cache failed; see proxy log"}}'
            if directory:
                response_body = body_value(result)
                if route is not None and route[0] == "llama" and status == 200 and not record.get("cache_hit"):
                    # Estimate first-token time from the end of decoding, including queueing.
                    timings = response_body.get("timings", {}) if isinstance(response_body, dict) else {}
                    decode_ms = timings.get("predicted_ms")
                    end_ms = timing.get("response_headers")
                    if (type(decode_ms) in (int, float) and end_ms is not None
                            and 0 <= decode_ms <= end_ms - timing["upstream_sent"]):
                        first = datetime.fromisoformat(started_at) + timedelta(milliseconds=end_ms - decode_ms)
                        response_body["metrics"] = {
                            "first_token_at": first.isoformat(),
                            "first_token_source": "llama_decode_end_estimate",
                        }
                record["response"] = dict(status=status, headers=public_headers(headers),
                                          body=response_body)
            self.reply(status, result, headers)
            mark("client_sent")
        except OSError as exc:
            record["client_error"] = type(exc).__name__
        finally:
            if directory:
                mark("finished")
                self.server.recorder.submit(directory, record)

    def openrouter_metrics(self, client, base, outgoing, result, started_at, timing, mark):
        body = json.loads(result)
        generation_id = body.get("id")
        if not isinstance(generation_id, str) or not generation_id.startswith("gen-"):
            return result
        mark("generation_metadata_sent")
        try:
            # Generation metadata may appear well after the completion is returned.
            deadline = perf_counter() + 30
            while True:
                response = self.server.clients[client].get(
                    base + "/generation", params={"id": generation_id},
                    headers={"Authorization": outgoing["Authorization"]},
                    timeout=min(5, max(0.001, deadline - perf_counter())),
                )
                remaining = deadline - perf_counter()
                if response.status_code != 404 or remaining <= 0:
                    break
                sleep(min(2, remaining))
                if perf_counter() >= deadline:
                    break
            response.raise_for_status()
            data = response.json()["data"]
            latency = data.get("latency")
            if (type(latency) not in (int, float) or not math.isfinite(latency)
                    or not 0 <= latency <= timing["response_complete"] - timing["upstream_sent"]):
                logging.warning("Invalid OpenRouter latency for %s", generation_id)
                return result
            first = datetime.fromisoformat(started_at) + timedelta(milliseconds=timing["upstream_sent"] + latency)
            metrics = body.get("metrics")
            if not isinstance(metrics, dict):
                metrics = {}
            metrics.update(first_token_at=first.isoformat(), first_token_source="openrouter_latency_estimate",
                           time_to_first_token_ms=latency, openrouter_latency_ms=latency,
                           openrouter_generation_time_ms=data.get("generation_time"))
            body["metrics"] = metrics
            return json.dumps(body, ensure_ascii=False).encode()
        except httpx.HTTPStatusError as exc:
            logging.warning("OpenRouter generation metadata unavailable for %s: HTTP %s",
                            generation_id, exc.response.status_code)
            return result
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
            logging.warning("OpenRouter generation metadata unavailable for %s: %s", generation_id, type(exc).__name__)
            return result
        finally:
            mark("generation_metadata_complete")

    def forward(self, client, url, body, outgoing, record, mark):
        mark("upstream_sent")
        chunks = []
        try:
            with self.server.clients[client].stream("POST", url, content=body, headers=outgoing) as response:
                mark("response_headers")
                status, headers = response.status_code, response.headers
                for chunk in response.iter_bytes():
                    if not chunks:
                        mark("first_body_bytes")
                    chunks.append(chunk)
                mark("response_complete")
            return status, headers, b"".join(chunks)
        except httpx.HTTPError as exc:
            record["error"] = type(exc).__name__
            if chunks:
                record["partial_response"] = body_value(b"".join(chunks))
            status = 504 if isinstance(exc, httpx.TimeoutException) else 502
            return status, {}, json.dumps({"error": {"message": record["error"]}}).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openrouter-ttft", action=argparse.BooleanOptionalAction, default=None,
                        help="Fetch OpenRouter generation latency (default: disabled)")
    args = parser.parse_args()
    try:
        server = Proxy(openrouter_ttft=args.openrouter_ttft)
    except (OSError, sqlite3.Error) as exc:
        raise SystemExit(f"Cannot start model proxy: {exc}") from exc
    with server:
        try:
            if directory := os.getenv("LLM_PROXY_LOG_DIRECTORY"):
                server.recorder.switch(directory)
            signal.signal(signal.SIGTERM, server.stop)
            signal.signal(signal.SIGINT, server.stop)
            path = token_path(server.server_port)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.unlink(missing_ok=True)
            with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as key:
                key.write(server.token)
            try:
                server.serve_forever()
            finally:
                path.unlink(missing_ok=True)
                server.closing = True
                server.stop_models({})
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    server.recorder.pool.shutdown()
    for client in server.clients.values():
        client.close()
    if server.recorder.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
