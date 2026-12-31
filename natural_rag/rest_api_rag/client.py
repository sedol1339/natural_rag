"""HTTP client for the Natural RAG engine API."""

from __future__ import annotations

from datetime import datetime
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
import math
import time
from typing import Any
from urllib.parse import urlparse, urlsplit


_ALLOWED_SCHEMES = ("http", "https")


def assert_http_url(url: str, *, what: str = "endpoint URL") -> str:
    """Return *url* unchanged if its scheme is http/https, else raise."""
    scheme = urlparse(url).scheme
    if scheme not in _ALLOWED_SCHEMES:
        raise ValueError(
            f"Refusing {what} {url!r}: only {'/'.join(_ALLOWED_SCHEMES)} is allowed"
        )
    return url


class EngineAPIError(RuntimeError):
    """The engine request failed or returned an invalid response."""


class EngineHTTPError(EngineAPIError):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


class EngineTransportError(EngineAPIError):
    """The HTTP exchange ended without a complete response."""


class EngineClient:
    def __init__(
        self,
        url: str,
        *,
        request_timeout: float = 30,
        index_timeout: float = 600,
        answer_timeout: float | None = None,
    ):
        endpoint = urlsplit(assert_http_url(url, what="engine URL"))
        if (
            not endpoint.hostname
            or endpoint.username is not None
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("use an engine URL with a host and an optional base path")
        if answer_timeout is None:
            answer_timeout = request_timeout
        for timeout in (request_timeout, answer_timeout):
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("engine timeouts must be positive and finite")
        if not math.isfinite(index_timeout) or index_timeout < 0:
            raise ValueError("index timeout must be non-negative and finite")
        self.host = endpoint.hostname
        self.port = endpoint.port
        self.base_path = endpoint.path.rstrip("/")
        self.connection_type = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
        self.request_timeout = request_timeout
        self.index_timeout = index_timeout or None
        self.answer_timeout = answer_timeout

    def _request(
        self,
        method: str,
        path: str,
        timeout: float | None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        body = None
        if payload is not None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        connection = self.connection_type(self.host, self.port, timeout=timeout)
        try:
            connection.request(method, self.base_path + path, body=body, headers=headers)
            response = connection.getresponse()
            raw = response.read()
        except TimeoutError as exc:
            detail = f" after {timeout:g} s" if timeout is not None else ""
            raise EngineTransportError(f"{method} {path}: timed out{detail}") from exc
        except (OSError, HTTPException) as exc:
            raise EngineTransportError(f"{method} {path}: {exc}") from exc
        finally:
            connection.close()

        try:
            result = json.loads(raw)
        except (ValueError, RecursionError):
            result = None
        if not 200 <= response.status < 300:
            message = result.get("error") if isinstance(result, dict) else None
            if not isinstance(message, str):
                message = response.reason
            raise EngineHTTPError(response.status, message)
        if not isinstance(result, dict):
            raise EngineAPIError(f"{method} {path}: expected a JSON object in response")
        return result

    def health(self, *, timeout: float | None = None) -> dict[str, Any]:
        if timeout is None:
            timeout = self.request_timeout
        result = self._request("GET", "/v1/health", timeout)
        if not isinstance(result.get("engine"), str) or result.get("state") not in ("empty", "ready"):
            raise EngineAPIError("invalid health response: expected an engine and an empty or ready state")
        if result["state"] == "ready":
            for key in ("index_id", "engine_version", "corpus_fingerprint"):
                if not isinstance(result.get(key), str) or not result[key]:
                    raise EngineAPIError(f"invalid health response: missing {key}")
            if not isinstance(result.get("params"), dict):
                raise EngineAPIError("invalid health response: expected index params")
        return result

    def wait_for_health(self, *, startup_timeout: float = 30) -> dict[str, Any]:
        if not math.isfinite(startup_timeout) or startup_timeout <= 0:
            raise ValueError("startup timeout must be positive and finite")
        deadline = time.monotonic() + startup_timeout
        last_error = None
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                return self.health(timeout=min(self.request_timeout, remaining))
            except EngineHTTPError as exc:
                if exc.status not in (502, 503, 504):
                    raise
                last_error = exc
            except EngineTransportError as exc:
                last_error = exc
            time.sleep(max(0, min(0.25, deadline - time.monotonic())))
        detail = f" ({last_error})" if last_error else ""
        raise EngineAPIError(f"engine unavailable after {startup_timeout:g} s{detail}") from last_error

    def _post(self, path: str, payload: dict[str, Any], timeout: float | None) -> dict[str, Any]:
        try:
            return self._request("POST", path, timeout, payload)
        except EngineTransportError as exc:
            # The engine might have accepted the operation before the disconnect.
            try:
                health = self.health()
            except EngineAPIError as health_error:
                detail = f"health check failed: {health_error}"
            else:
                detail = f"engine state: {health['state']}"
                if health["state"] == "ready":
                    detail += f", index_id: {health['index_id']}"
            raise EngineTransportError(
                f"{exc}. Operation outcome is unknown. {detail}."
            ) from exc

    def build(
        self, documents: list[dict[str, Any]], params: dict[str, Any], *,
        agent_description: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"documents": documents, "params": params}
        if agent_description is not None:
            payload["agent_description"] = agent_description
        result = self._post("/v1/index", payload, self.index_timeout)
        index_id = result.get("index_id")
        count = result.get("count")
        if not isinstance(index_id, str) or not index_id or type(count) is not int or count < 0:
            raise EngineAPIError("invalid index response: expected an index_id and a document count")
        if "index_seconds" in result:
            seconds = result["index_seconds"]
            if type(seconds) not in (int, float) or not 0 <= seconds < math.inf:
                raise EngineAPIError("invalid index response: index_seconds must be finite and non-negative")
        return result

    def answer(
        self, index_id: str, question: str, params: dict[str, Any], *,
        context: list[dict[str, str]] | None = None, reference_answer: str | None = None,
    ) -> dict[str, Any]:
        payload = {"index_id": index_id, "question": question, "params": params}
        if context is not None:
            payload["context"] = context
        if reference_answer is not None:
            payload["reference_answer"] = reference_answer
        result = self._post("/v1/answer", payload, self.answer_timeout)
        if not isinstance(result.get("answer"), str):
            raise EngineAPIError("invalid answer response: expected an answer string")
        stamp = result.get("answer_ready_at")
        if stamp is not None:
            try:
                if not isinstance(stamp, str) or "T" not in stamp or not stamp.endswith("+00:00"):
                    raise ValueError
                datetime.fromisoformat(stamp)
            except ValueError as exc:
                raise EngineAPIError("invalid answer response: expected UTC answer_ready_at") from exc
        unknown = result.keys() - {"answer", "extra", "answer_ready_at"}
        if unknown:
            raise EngineAPIError(f"invalid answer response: unexpected fields {', '.join(sorted(unknown))}")
        return result
