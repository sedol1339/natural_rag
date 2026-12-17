"""Persist captured model HTTP exchanges for the active experiment phase."""

import gzip
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time

from mitmproxy import http
from mitmproxy.net import server_spec


runtime = Path(os.environ["RAG_REQUEST_LOG_RUNTIME"])
root = Path(os.environ["RAG_REQUEST_LOG_ROOT"])
model_ports = {int(port) for port in os.environ["RAG_MODEL_PORTS"].split()}
probe = os.environ["RAG_REQUEST_LOG_PROBE"]
proxy_url = os.environ.get("OPENROUTER_PROXY")
openrouter_proxy = server_spec.parse(proxy_url, "http") if proxy_url else None
logger = logging.getLogger(__name__)


def requestheaders(flow: http.HTTPFlow) -> None:
    request = flow.request
    openrouter = request.pretty_host.lower() == "openrouter.ai"
    local_model = request.host in {"127.0.0.1", "::1"} and request.port in model_ports
    if not (openrouter or local_model):
        return
    if openrouter and openrouter_proxy:
        # Tunnel to the original hostname through the configured upstream proxy.
        request.host = "openrouter.ai"
        flow.server_conn.via = openrouter_proxy
    try:
        phase = (runtime / "request-phase").read_text().strip()
    except FileNotFoundError:
        return
    if phase in {"index", "infer"}:
        flow.metadata["rag_phase"] = phase


def request(flow: http.HTTPFlow) -> None:
    if flow.request.path == f"/__natural_rag_capture_probe/{probe}":
        flow.response = http.Response.make(200, probe.encode())


def responseheaders(flow: http.HTTPFlow) -> None:
    response = flow.response
    if not response or "rag_phase" not in flow.metadata:
        return
    if response.headers.get("content-type", "").split(";", 1)[0].strip().lower() == "text/event-stream":
        captured = flow.metadata["rag_stream"] = bytearray()

        def capture(chunk: bytes) -> bytes:
            captured.extend(chunk)
            return chunk

        response.stream = capture


def body(message: http.Message):
    content = message.get_text(strict=False)
    if content is None:
        return None
    try:
        return json.loads(content)
    except ValueError:
        return content


def save(flow: http.HTTPFlow) -> None:
    phase = flow.metadata.pop("rag_phase", None)
    if phase is None:
        return
    reply = flow.response
    if reply is not None and (captured := flow.metadata.pop("rag_stream", None)) is not None:
        reply = reply.copy()
        reply.raw_content = bytes(captured)
    started = flow.request.timestamp_start
    record = {
        "phase": phase,
        "started_at": started,
        "duration_ms": round((time() - started) * 1000, 3),
        "upstream": flow.request.pretty_url,
        "request": {"method": flow.request.method, "body": body(flow.request)},
        "response": {"status_code": reply.status_code, "body": body(reply)} if reply is not None else None,
        "error": flow.error.msg if flow.error else None,
    }
    directory = root / f"requests_{phase}" / "raw"
    temporary = None
    try:
        with NamedTemporaryFile(dir=directory, prefix=f"{int(started * 1_000_000)}-", suffix=".tmp",
                                delete=False) as file:
            temporary = Path(file.name)
            with gzip.GzipFile(fileobj=file, mode="wb", compresslevel=3, mtime=0) as compressed:
                compressed.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode())
        temporary.replace(temporary.with_suffix(".json.gz"))
    except (OSError, ValueError):
        logger.exception("Could not save captured model request")
        (runtime / "request-logging.failed").touch()
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def response(flow: http.HTTPFlow) -> None:
    save(flow)


def error(flow: http.HTTPFlow) -> None:
    save(flow)
