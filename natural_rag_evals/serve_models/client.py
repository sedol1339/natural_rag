"""The CLI owns the directory layout. The proxy only receives a relative path."""

from contextlib import contextmanager
import gzip
import json
import logging
import os
from pathlib import Path
import shutil
from urllib.request import ProxyHandler, Request, build_opener

from natural_rag_evals.utils import lock_output


def set_directory(directory: str | None) -> None:
    if not (url := os.getenv("LLM_PROXY_URL")):
        return
    request = Request(
        url + "/admin/logging",
        data=json.dumps({"directory": directory, "root": os.environ["LLM_PROXY_ROOT"]}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({})).open(request, timeout=600) as response:
        if json.load(response)["root"] != os.environ["LLM_PROXY_ROOT"]:
            raise ValueError("Proxy and CLI have different request directories")


@contextmanager
def recording(stage: str, *, directory: str | None = None):
    if not os.getenv("LLM_PROXY_URL"):
        yield
        return
    root = Path(os.environ["LLM_PROXY_ROOT"])
    with lock_output(root / ".recording.lock"):
        set_directory(None)  # Drain previous writes before clearing this stage.
        target = root / stage
        if target.exists():
            shutil.rmtree(target)
        if directory is not None:
            set_directory(directory)
        try:
            yield
        finally:
            set_directory(None)


def logged_first_token(index: int, answer: str) -> str | None:
    """Only attribute a generation to an engine that returned its text verbatim."""
    if not os.getenv("LLM_PROXY_URL") or not answer.strip():
        return None
    set_directory(None)  # Wait for the recorder's background writes.
    directory = Path(os.environ["LLM_PROXY_ROOT"]) / "infer" / str(index) / "raw"
    matches = []
    for path in directory.glob("*.json.gz"):
        try:
            with gzip.open(path) as stream:
                record = json.load(stream)
            response = record.get("response") or {}
            if record.get("client_error") or response.get("status") != 200:
                continue
            body = response["body"]
            for choice in body.get("choices", []):
                message = choice.get("message") or {}
                content = message.get("content")
                if (isinstance(content, str) and content.strip() == answer.strip()
                        and not message.get("tool_calls")):
                    metrics = body.get("metrics") or {}
                    measured_generation = record.get("backend") in {"local", "llama", "openrouter"} and not record.get("cache_hit")
                    matches.append(metrics.get("first_token_at") if measured_generation else None)
        except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError):
            logging.warning("Cannot identify final generation in %s", path)
            return None
    return matches[0] if len(matches) == 1 else None
