"""Resolve a complete set of vLLM presets before starting any servers."""

import os
from pathlib import Path
import re

from .models import Spec


def qwen_args(tools):
    args = [
        "--dtype", "bfloat16", "--language-model-only",
        "--gpu-memory-utilization", os.getenv("LLM_GPU_MEMORY_UTILIZATION") or "0.92",
        "--max-model-len", os.getenv("LLM_CONTEXT_SIZE") or "32768", "--max-num-seqs", "1",
        "--disable-prefix-caching", "--default-chat-template-kwargs", '{"enable_thinking":false}',
        "--generation-config", "vllm",
        "--override-generation-config",
        '{"temperature":1.0,"top_k":20,"top_p":0.95,"min_p":0.0,"repetition_penalty":1.0}',
        "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}',
    ]
    if tools:
        args.extend(["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"])
    return args


def resolve_presets(names, proxy_port):
    tools = "--tools" in names
    models = []
    for name in names:
        if name == "--tools":
            continue
        preset, separator, alias = name.partition("=")
        if preset == "Qwen3.6-35B-A3B":
            role, default_port = "LLM", "8000"
            args = qwen_args(tools)
        elif preset == "gte-multilingual-base":
            role, default_port = "EMBEDDING", "8002"
            args = [
                "--gpu-memory-utilization", os.getenv("EMBEDDING_GPU_MEMORY_UTILIZATION") or "0.05",
                "--hf-overrides", '{"architectures":["GteNewModel"]}', "--trust-remote-code",
            ]
        else:
            raise ValueError(f"Неизвестный пресет модели: {preset}")

        path = os.getenv(f"{role}_MODEL_PATH")
        if not path:
            if not os.getenv("MODELS_DIR"):
                raise ValueError(f"Укажите MODELS_DIR или {role}_MODEL_PATH")
            path = Path(os.environ["MODELS_DIR"]) / preset
        port = os.getenv(f"{role}_PORT") or default_port
        if not re.fullmatch("[1-9][0-9]{0,4}", port):
            raise ValueError(f"Недопустимый порт модели: {port}")
        model = alias if separator else preset
        if not model or any(item["model"] == model for item in models):
            raise ValueError(f"Пустое или повторное имя модели: {model}")
        if any(item["port"] == int(port) for item in models):
            raise ValueError("Для моделей нужны разные порты")
        data = dict(model=model, backend="local", path=str(Path(path).resolve()), port=int(port),
                    gpus=os.getenv(f"{role}_GPUS", os.getenv("CUDA_VISIBLE_DEVICES", "0")), args=args)
        Spec.parse(data, proxy_port)
        models.append(data)
    if not models:
        raise ValueError("Укажите пресет модели")
    return models
