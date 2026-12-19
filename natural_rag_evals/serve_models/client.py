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


def set_directory(directory: str | None, *, cache_index: bool = False) -> None:
    if not (url := os.getenv("LLM_PROXY_URL")):
        if cache_index:
            raise ValueError("--cache-model-requests requires the model proxy (LLM_PROXY_URL)")
        return
    root = os.getenv("LLM_PROXY_ROOT")
    if not root:
        raise ValueError("Set LLM_PROXY_ROOT before using the model proxy")
    payload = {"directory": directory, "root": root}
    if cache_index:
        payload["cache_index"] = True
    request = Request(
        url + "/admin/logging",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({})).open(request, timeout=600) as response:
        settings = json.load(response)
        if settings["root"] != root:
            raise ValueError("Proxy and CLI have different request directories")
        if cache_index and settings.get("cache_index") is not True:
            set_directory(None)
            raise ValueError("The model proxy needs to be updated and restarted to cache index requests")


@contextmanager
def recording(stage: str, *, directory: str | None = None, cache_index: bool = False):
    if not os.getenv("LLM_PROXY_URL"):
        if cache_index:
            raise ValueError("--cache-model-requests requires the model proxy (LLM_PROXY_URL)")
        yield
        return
    if not (configured_root := os.getenv("LLM_PROXY_ROOT")):
        raise ValueError("Set LLM_PROXY_ROOT before using the model proxy")
    root = Path(configured_root)
    with lock_output(root / ".recording.lock"):
        set_directory(None)  # Drain previous writes before clearing this stage.
        target = root / stage
        if target.exists():
            shutil.rmtree(target)
        if directory is not None:
            set_directory(directory, cache_index=cache_index)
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
                    matches.append(metrics.get("first_token_at") if record.get("backend") in {"local", "llama"} else None)
        except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError):
            logging.warning("Cannot identify final generation in %s", path)
            return None
    return matches[0] if len(matches) == 1 else None
