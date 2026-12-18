"""The CLI owns the directory layout. The proxy only receives a relative path."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
from urllib.request import ProxyHandler, Request, build_opener

from natural_rag_evals.utils import lock_output


JUDGE_QUESTION_HEADER = "X-Natural-RAG-Judge-Question"


def _admin_request(endpoint: str, payload: dict) -> None:
    request = Request(
        os.environ["LLM_PROXY_URL"] + "/admin/" + endpoint,
        data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + os.environ["LLM_PROXY_ADMIN_KEY"],
                 "Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({})).open(request, timeout=600) as response:
        if json.load(response)["root"] != os.environ["LLM_PROXY_ROOT"]:
            raise ValueError("Proxy and CLI have different request directories")


def set_directory(directory: str | None) -> None:
    if os.getenv("LLM_PROXY_URL"):
        _admin_request("logging", {"directory": directory})


def register_openrouter_model(model: str) -> None:
    _admin_request("models", {"backend": "openrouter", "model": model})


@contextmanager
def recording(stage: str):
    if not os.getenv("LLM_PROXY_URL"):
        yield
        return
    root = Path(os.environ["LLM_PROXY_ROOT"])
    with lock_output(root / ".recording.lock"):
        set_directory(None)  # Drain previous writes before clearing this stage.
        target = root / stage
        if target.exists():
            shutil.rmtree(target)
        try:
            yield
        finally:
            set_directory(None)
