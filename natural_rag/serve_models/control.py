"""Command-line client for the per-user model service."""

import argparse
import os
from pathlib import Path
import sys

import httpx

from .presets import resolve_model


def token_path(port):
    directory = Path(os.getenv("XDG_RUNTIME_DIR") or Path.home() / ".cache")
    return directory / f"natural-rag-models-{port}.key"


def main(command, *args):
    port = int(os.getenv("LLM_PROXY_PORT", "8100"))
    payload = {}
    endpoint = command
    if command == "serve":
        parser = argparse.ArgumentParser(prog="serve_models", allow_abbrev=False)
        parser.add_argument("backend", choices=("openrouter", "vllm", "llamacpp"))
        parser.add_argument("name")
        parser.add_argument("--alias")
        options = parser.parse_args(args)
        payload = resolve_model(options.backend, options.name, port, alias=options.alias)
        endpoint = "models"
    elif command == "warm-start":
        revision, job, mode, *presets = args
        if mode not in {"reuse", "cold"} or len(presets) != 2:
            raise ValueError("Expected warm-start REVISION JOB reuse|cold QWEN_PRESET GTE_PRESET")
        payload.update(
            revision=revision, job=job, reuse=mode == "reuse",
            models=[resolve_model("vllm", preset, port) for preset in presets],
            log_embeddings=os.getenv("LLM_LOG_EMBEDDINGS") == "full",
        )
        endpoint = "models/warm"
    elif command == "logging/root":
        payload["log_embeddings"] = os.getenv("LLM_LOG_EMBEDDINGS") == "full"
    elif command not in {"models/stop", "models/release"}:
        raise ValueError("unknown command")
    post(port, endpoint, payload, timeout=30 if command == "warm-start" else None)


def post(port, endpoint, payload, *, timeout=None):
    token = token_path(port).read_text()
    payload["root"] = os.getenv("LLM_PROXY_ROOT") or None
    response = httpx.post(f"http://127.0.0.1:{port}/admin/{endpoint}", json=payload,
                          headers={"Authorization": "Bearer " + token},
                          trust_env=False, timeout=timeout)
    if not response.is_success:
        raise SystemExit(response.text)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (OSError, KeyError, ValueError, httpx.HTTPError) as exc:
        raise SystemExit(f"Model control failed: {exc}") from exc
