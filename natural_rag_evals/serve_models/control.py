"""Command-line client for the per-user model service."""

import os
from pathlib import Path
import sys

import httpx

from .presets import resolve_presets


def token_path(port):
    directory = Path(os.getenv("XDG_RUNTIME_DIR") or Path.home() / ".cache")
    return directory / f"natural-rag-models-{port}.key"


def main(command, *args):
    port = int(os.getenv("LLM_PROXY_PORT", "8100"))
    if command in {"check-presets", "serve-presets"}:
        models = resolve_presets(args, port)
        if command == "serve-presets":
            for model in models:
                post(port, "models", model)
        return
    payload = {}
    endpoint = command
    if command == "serve":
        backend, model, *options = args
        endpoint = "models"
        payload.update(model=model, backend=backend)
        if backend in {"local", "llama"}:
            path = os.getenv("MODEL_PATH")
            if not path:
                if not os.getenv("MODELS_DIR"):
                    raise ValueError("Укажите MODELS_DIR или MODEL_PATH")
                path = Path(os.environ["MODELS_DIR"]) / model
            payload.update(path=str(Path(path).resolve()), port=int(os.getenv("MODEL_PORT") or 0),
                           gpus=os.getenv("MODEL_GPUS", os.getenv("CUDA_VISIBLE_DEVICES", "0")),
                           args=options)
        elif backend == "openrouter":
            payload.update(api_key=os.getenv("OPENROUTER_KEY"), proxy=os.getenv("OPENROUTER_PROXY"))
    elif command == "logging/root":
        payload["log_embeddings"] = os.getenv("LLM_LOG_EMBEDDINGS") == "full"
    elif command not in {"models/stop", "models/release"}:
        raise ValueError("unknown command")
    post(port, endpoint, payload)


def post(port, endpoint, payload):
    token = token_path(port).read_text()
    payload["root"] = os.getenv("LLM_PROXY_ROOT") or None
    response = httpx.post(f"http://127.0.0.1:{port}/admin/{endpoint}", json=payload,
                          headers={"Authorization": "Bearer " + token},
                          trust_env=False, timeout=None)
    if not response.is_success:
        raise SystemExit(response.text)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (OSError, KeyError, ValueError, httpx.HTTPError) as exc:
        raise SystemExit(f"Ошибка управления моделями: {exc}") from exc
