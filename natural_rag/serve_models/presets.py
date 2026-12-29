"""Local model presets and proxy registration parameters."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
import json
import os
from pathlib import Path
import re

from .models import Spec


def qwen_args(*, thinking=False, tools=False):
    args = [
        "--dtype", "bfloat16", "--language-model-only",
        "--gpu-memory-utilization", os.getenv("LLM_GPU_MEMORY_UTILIZATION") or "0.92",
        "--max-model-len", os.getenv("LLM_CONTEXT_SIZE") or "32768",
        "--max-num-seqs", os.getenv("LLM_MAX_NUM_SEQS") or "1",
        "--enable-prefix-caching", "--enable-prompt-tokens-details",
        "--default-chat-template-kwargs",
        '{"enable_thinking":true}' if thinking else '{"enable_thinking":false}',
        "--generation-config", "vllm",
        "--override-generation-config",
        '{"temperature":1.0,"top_k":20,"top_p":0.95,"min_p":0.0,"repetition_penalty":1.0}',
        "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}',
    ]
    if thinking:
        args.extend(["--reasoning-parser", "qwen3"])
    if thinking or tools:
        args.extend(["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"])
    return args


def qwen4_args(*, thinking=False, tools=False):
    args = [
        "--gpu-memory-utilization", os.getenv("LLM_GPU_MEMORY_UTILIZATION") or "0.94",
        "--max-model-len", os.getenv("LLM_CONTEXT_SIZE") or "1048576",
        "--max-num-seqs", os.getenv("LLM_MAX_NUM_SEQS") or "1",
        "--max-num-batched-tokens", "8192",
        "--enable-prefix-caching", "--enable-prompt-tokens-details",
        "--engram-config", '{"cpu_offload":true}',
        "--disable-flashinfer-autotune", "--reasoning-parser", "qwen4",
        "--default-chat-template-kwargs",
        '{"reasoning_effort":"high","enable_thinking":true}' if thinking
        else '{"reasoning_effort":"off","enable_thinking":false}',
        "--trust-remote-code",
    ]
    if thinking or tools:
        args.extend(["--enable-auto-tool-choice", "--tool-call-parser", "qwen4"])
    return args


def qwen3_2507_instruct_args():
    return [
        "--dtype", "bfloat16",
        "--gpu-memory-utilization", os.getenv("LLM_GPU_MEMORY_UTILIZATION") or "0.92",
        "--max-model-len", os.getenv("LLM_CONTEXT_SIZE") or "32768",
        "--max-num-seqs", os.getenv("LLM_MAX_NUM_SEQS") or "1",
        "--enable-prefix-caching", "--enable-prompt-tokens-details",
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
    ]


def gte_args():
    return [
        "--dtype", "float16",
        "--gpu-memory-utilization", os.getenv("EMBEDDING_GPU_MEMORY_UTILIZATION") or "0.05",
        "--hf-overrides", '{"architectures":["GteNewModel"]}', "--trust-remote-code",
    ]


def reranker_args():
    return [
        "--runner", "pooling", "--dtype", "bfloat16",
        "--gpu-memory-utilization", os.getenv("RERANKER_GPU_MEMORY_UTILIZATION") or "0.025",
        "--max-model-len", "2048", "--max-num-seqs", "4", "--enforce-eager",
        "--hf-overrides", '{"architectures":["Qwen3ForSequenceClassification"],'
        '"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}',
        "--chat-template", str(Path(__file__).with_name("qwen3_reranker.jinja")),
    ]


def llama_args():
    return ["--ctx-size", os.getenv("LLM_CONTEXT_SIZE") or "32768"]


@dataclass(frozen=True)
class Preset:
    model: str
    path: str  # Relative to MODELS_DIR: a vLLM directory or a GGUF file.
    role: str
    port: int
    args: Callable[[], list[str]]
    qwen4: bool = False


def hybrid_llm_presets(model, name, *, reasoning_parser, memory_fraction, qwen_sampling=None):
    def args(mode):
        thinking = mode == "thinking"
        result = [
            "--dtype", "bfloat16",
            "--gpu-memory-utilization", os.getenv("LLM_GPU_MEMORY_UTILIZATION") or memory_fraction,
            "--max-model-len", os.getenv("LLM_CONTEXT_SIZE") or "32768",
            "--max-num-seqs", os.getenv("LLM_MAX_NUM_SEQS") or "1",
            "--enable-prefix-caching", "--enable-prompt-tokens-details",
            "--default-chat-template-kwargs", json.dumps({"enable_thinking": thinking}),
        ]
        if qwen_sampling is not None:
            temperature, top_p = (1.0, 0.95) if thinking else qwen_sampling
            result.extend([
                "--language-model-only", "--override-generation-config",
                json.dumps({"temperature": temperature, "top_p": top_p, "top_k": 20}),
            ])
        if mode:
            result.extend([
                "--reasoning-parser", reasoning_parser,
                "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
            ])
        return result

    return {
        ("vllm", f"{name}-{mode}" if mode else name): Preset(
            model=model, path=model, role="LLM", port=8000, args=partial(args, mode),
        )
        for mode in ("", "thinking", "tools")
    }


PRESETS = {
    ("vllm", "Qwen4-35B-A3B-FP8"): Preset(
        model="Qwen4-35B-A3B", path="Qwen4-35B-A3B-FP8", role="LLM", port=8000,
        args=qwen4_args, qwen4=True,
    ),
    ("vllm", "Qwen4-35B-A3B-FP8-thinking"): Preset(
        model="Qwen4-35B-A3B", path="Qwen4-35B-A3B-FP8", role="LLM", port=8000,
        args=lambda: qwen4_args(thinking=True), qwen4=True,
    ),
    ("vllm", "Qwen4-35B-A3B-FP8-tools"): Preset(
        model="Qwen4-35B-A3B", path="Qwen4-35B-A3B-FP8", role="LLM", port=8000,
        args=lambda: qwen4_args(tools=True), qwen4=True,
    ),
    ("vllm", "Qwen3.6-35B-A3B-BF16"): Preset(
        model="Qwen3.6-35B-A3B", path="Qwen3.6-35B-A3B", role="LLM", port=8000, args=qwen_args,
    ),
    ("vllm", "Qwen3.6-35B-A3B-BF16-thinking"): Preset(
        model="Qwen3.6-35B-A3B", path="Qwen3.6-35B-A3B", role="LLM", port=8000,
        args=lambda: qwen_args(thinking=True),
    ),
    ("vllm", "Qwen3.6-35B-A3B-BF16-tools"): Preset(
        model="Qwen3.6-35B-A3B", path="Qwen3.6-35B-A3B", role="LLM", port=8000,
        args=lambda: qwen_args(tools=True),
    ),
    ("vllm", "Qwen3-30B-A3B-Instruct-2507-BF16"): Preset(
        model="Qwen3-30B-A3B-Instruct-2507", path="Qwen3-30B-A3B-Instruct-2507",
        role="LLM", port=8000, args=qwen3_2507_instruct_args,
    ),
    **hybrid_llm_presets(
        "Qwen3.5-4B", "Qwen3.5-4B-BF16", reasoning_parser="qwen3",
        memory_fraction="0.40", qwen_sampling=(0.7, 0.8),
    ),
    **hybrid_llm_presets(
        "Qwen3.5-0.8B", "Qwen3.5-0.8B-BF16", reasoning_parser="qwen3",
        memory_fraction="0.40", qwen_sampling=(1.0, 1.0),
    ),
    **hybrid_llm_presets(
        "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        reasoning_parser="nemotron_v3", memory_fraction="0.90",
    ),
    ("vllm", "gte-multilingual-base-FP16"): Preset(
        model="gte-multilingual-base", path="gte-multilingual-base", role="EMBEDDING", port=8002,
        args=gte_args,
    ),
    ("vllm", "Qwen3-Reranker-0.6B-BF16"): Preset(
        model="Qwen3-Reranker-0.6B", path="Qwen3-Reranker-0.6B", role="RERANKER",
        port=8004, args=reranker_args,
    ),
    ("llamacpp", "Qwen3.6-35B-A3B-Q4_K_M"): Preset(
        model="Qwen3.6-35B-A3B", path="Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q4_K_M.gguf",
        role="LLM", port=8000, args=llama_args,
    ),
}


def resolve_model(backend, name, proxy_port, *, alias=None):
    if backend == "openrouter":
        if alias is not None or not re.fullmatch(r"[^/\s]+/[^/\s]+", name):
            raise ValueError("For OpenRouter, specify only the full provider/model name")
        return dict(backend=backend, model=name, api_key=os.getenv("OPENROUTER_KEY"),
                    proxy=os.getenv("OPENROUTER_PROXY"))

    preset = PRESETS.get((backend, name))
    if preset is None:
        raise ValueError(f"Unknown preset: {backend} {name}")
    if alias is not None and not alias.strip():
        raise ValueError("The model alias is empty")

    role = preset.role
    path = os.getenv(f"{role}_MODEL_PATH")
    if not path:
        if not os.getenv("MODELS_DIR"):
            raise ValueError(f"Set MODELS_DIR or {role}_MODEL_PATH")
        path = Path(os.environ["MODELS_DIR"]) / preset.path
    path = Path(path).resolve()
    port = os.getenv(f"{role}_PORT") or str(preset.port)
    if not re.fullmatch("[1-9][0-9]{0,4}", port):
        raise ValueError(f"Invalid model port: {port}")

    args = preset.args()
    if backend == "llamacpp":
        if path.is_dir():
            path /= Path(preset.path).name
        if not path.is_file() or path.suffix.lower() != ".gguf":
            raise ValueError(f"GGUF file not found: {path}")
        args.extend(["--model", f"/models/{path.name}"])
        path = path.parent

    # Keep the daemon protocol compatible with existing proxy processes.
    data = dict(model=alias or preset.model, backend="local" if backend == "vllm" else "llama",
                path=str(path), port=int(port),
                gpus=os.getenv(f"{role}_GPUS", os.getenv("CUDA_VISIBLE_DEVICES", "0")), args=args)
    if role == "RERANKER":
        data["rerank"] = True
    if preset.qwen4:
        data["qwen4"] = True
    Spec.parse(data, proxy_port)
    return data
