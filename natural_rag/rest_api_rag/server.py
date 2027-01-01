"""HTTP server for a single Natural RAG engine index."""

from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import signal
import sys

from natural_rag.rest_api_rag.protocol import json_bytes, validate_agent_description, validate_answer_input


class APIError(ValueError):
    """Report an engine error with a specific HTTP status."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def require_question(request, manifest, *, mismatch="missing or mismatched index",
                     invalid="expected non-empty question"):
    if manifest is None or request.get("index_id") != manifest["index_id"]:
        raise APIError(409, mismatch)
    question = request.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(invalid)
    return question


def parse_json(data):
    value = json.loads(data.decode("utf-8"))
    json_bytes(value)  # Reject non-finite numbers, including overflowing exponents.
    return value


class RequestHandler(BaseHTTPRequestHandler):
    def log_date_time_string(self):
        return datetime.now(timezone.utc).isoformat()

    def setup(self):
        self.timeout = self.server.request_timeout
        super().setup()

    def respond(self, status, response):
        body = json_bytes(response)
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.log_message("Client disconnected before receiving the response")

    def do_GET(self):
        if self.path != "/v1/health":
            self.respond(404, {"error": "unknown endpoint"})
            return
        try:
            health = self.server.health()
        except APIError as exc:
            self.respond(exc.status, {"error": str(exc)})
        else:
            if self.server.answer_input:
                health = {**health, "answer_input": self.server.answer_input}
            self.respond(200, health)

    def do_POST(self):
        if self.path == "/v1/index":
            operation = self.server.build
        elif self.path == "/v1/answer":
            operation = self.server.answer
        else:
            self.respond(404, {"error": "unknown endpoint"})
            return
        try:
            limit = self.server.max_request_bytes
            length = int(self.headers.get("Content-Length", "0"))
            if length > limit:
                raise APIError(413, f"request exceeds {limit} bytes")
            if length <= 0:
                raise ValueError("expected a JSON request body")
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("incomplete request body")
            request = parse_json(body)
            if not isinstance(request, dict):
                raise ValueError("request must be an object")
            if self.path == "/v1/index":
                validate_agent_description(request.get("agent_description"))
            else:
                validate_answer_input(request, self.server.answer_input)
            response = operation(request)
            if self.path == "/v1/answer":
                # Non-streaming engines expose the entire answer at once.
                ready_at = datetime.now(timezone.utc).isoformat()
                response = {**response, "answer_ready_at": ready_at}
        except APIError as exc:
            self.respond(exc.status, {"error": str(exc)})
        except (ValueError, RecursionError) as exc:
            self.respond(400, {"error": str(exc)})
        else:
            self.respond(200, response)


class EngineServer(HTTPServer):
    """Single-threaded HTTP server whose adapter defines health, build and answer."""

    answer_input = None

    max_request_bytes = 16 * 1024 * 1024
    request_timeout = 30

    def __init__(self, address, *, bind_and_activate=True):
        self._server_resources = ExitStack()
        super().__init__(address, RequestHandler, bind_and_activate=bind_and_activate)

    @contextmanager
    def startup(self):
        """For deferred binding, acquire resources before accepting connections."""
        try:
            yield self._server_resources
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        try:
            super().server_close()
        finally:
            self._server_resources.close()


def run_server(create_server):
    """Serve on the main thread and finish the active request on SIGINT or SIGTERM."""
    if path := os.environ.get("NATURAL_RAG_SERVER_LOG"):
        # Write engine output before sending the response, independently of Docker's log forwarding.
        with open(path, "ab") as log:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)

    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signals = (signal.SIGTERM, signal.SIGINT)
    previous_handlers = {sig: signal.getsignal(sig) for sig in signals}
    try:
        for sig in signals:
            signal.signal(sig, stop)
        with create_server() as server:
            server.timeout = 0.25
            while not stopping:
                server.handle_request()
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
