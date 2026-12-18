"""The CLI owns the directory layout. The proxy only receives a relative path."""

from contextlib import contextmanager
import json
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
