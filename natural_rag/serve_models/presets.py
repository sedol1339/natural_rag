"""Local model presets and proxy registration parameters."""

from collections.abc import Callable
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

from .models import Spec


def qwen_args(*, thinking=False, tools=False, context_size="32768", generation_config=None,
              num_speculative_tokens=3):
    args = [
        "--dtype", "bfloat16", "--language-model-only",
        "--gpu-memory-utilization", os.getenv("LLM_GPU_MEMORY_UTILIZATION") or "0.92",
        "--max-model-len", os.getenv("LLM_CONTEXT_SIZE") or context_size,
        "--max-num-seqs", os.getenv("LLM_MAX_NUM_SEQS") or "1",
        "--enable-prefix-caching", "--enable-prompt-tokens-details",
        "--default-chat-template-kwargs",
        '{"enable_thinking":true}' if thinking else '{"enable_thinking":false}',
        "--generation-config", "vllm",
        "--override-generation-config",
        generation_config or '{"temperature":1.0,"top_k":20,"top_p":0.95,"min_p":0.0,"repetition_penalty":1.0}',
        "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": num_speculative_tokens},
                                           separators=(",", ":")),
    ]
    if thinking:
        args.extend(["--reasoning-parser", "qwen3"])
    if thinking or tools:
        args.extend(["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"])
    return args


def qwen35_args(*, thinking=False, tools=False, generation_config=None, num_speculative_tokens=3):
    return qwen_args(thinking=thinking, tools=tools, context_size="65536", generation_config=generation_config,
                     num_speculative_tokens=num_speculative_tokens)


def qwen35_9b_args(*, thinking=False, tools=False):
    generation_config = json.dumps({
        "temperature": 1.0 if thinking else 0.7,
        "top_p": 0.95 if thinking else 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_new_tokens": 16384,
    })
    return qwen35_args(thinking=thinking, tools=tools, generation_config=generation_config, num_speculative_tokens=2)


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


def phi4_args():
    return [
        "--dtype", "bfloat16",
        "--gpu-memory-utilization", os.getenv("LLM_GPU_MEMORY_UTILIZATION") or "0.85",
        "--max-model-len", "16384",
        "--max-num-seqs", os.getenv("LLM_MAX_NUM_SEQS") or "1",
        "--enable-prefix-caching", "--enable-prompt-tokens-details",
    ]


def t_lite_args():
    return [
        "--dtype", "bfloat16",
        "--gpu-memory-utilization", os.getenv("LLM_GPU_MEMORY_UTILIZATION") or "0.70",
        "--max-model-len", os.getenv("LLM_CONTEXT_SIZE") or "32768",
        "--max-num-seqs", os.getenv("LLM_MAX_NUM_SEQS") or "1",
        "--enable-prefix-caching", "--enable-prompt-tokens-details",
        "--override-generation-config", '{"max_new_tokens":4096,"presence_penalty":1.0}',
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
    ]


def gpt_oss_args():
    # vLLM applies native Harmony parsing with medium reasoning by default.
    return [
        "--gpu-memory-utilization", os.getenv("LLM_GPU_MEMORY_UTILIZATION") or "0.85",
        "--max-model-len", os.getenv("LLM_CONTEXT_SIZE") or "32768",
        "--max-num-seqs", os.getenv("LLM_MAX_NUM_SEQS") or "1",
        "--enable-prefix-caching", "--enable-prompt-tokens-details",
        "--override-generation-config", '{"max_new_tokens":8192}',
        "--enable-auto-tool-choice", "--tool-call-parser", "openai",
    ]


def lfm25_args():
    # The checkpoint's template always opens a reasoning block.
    return [
        "--gpu-memory-utilization", os.getenv("LLM_GPU_MEMORY_UTILIZATION") or "0.85",
        "--max-model-len", os.getenv("LLM_CONTEXT_SIZE") or "32768",
        "--max-num-seqs", os.getenv("LLM_MAX_NUM_SEQS") or "1",
        "--enable-prefix-caching", "--enable-prompt-tokens-details",
        "--override-generation-config", '{"max_new_tokens":8192}',
        "--reasoning-parser", "qwen3",
        "--enable-auto-tool-choice", "--tool-call-parser", "lfm2",
    ]


def gemma4_args(*, thinking=False, tools=False):
    args = [
        "--language-model-only", "--reasoning-parser", "gemma4",
        "--gpu-memory-utilization", os.getenv("LLM_GPU_MEMORY_UTILIZATION") or "0.85",
        "--max-model-len", os.getenv("LLM_CONTEXT_SIZE") or "32768",
        "--max-num-seqs", os.getenv("LLM_MAX_NUM_SEQS") or "1",
        "--enable-prefix-caching", "--enable-prompt-tokens-details",
        "--override-generation-config", '{"max_new_tokens":8192}',
    ]
    if thinking:
        args.extend(["--default-chat-template-kwargs", '{"enable_thinking":true}'])
    if thinking or tools:
        args.extend(["--enable-auto-tool-choice", "--tool-call-parser", "gemma4"])
    return args


def gte_args():
    return [
        "--dtype", "float16",
        "--gpu-memory-utilization", os.getenv("EMBEDDING_GPU_MEMORY_UTILIZATION") or "0.05",
        "--hf-overrides", '{"architectures":["GteNewModel"]}', "--trust-remote-code",
    ]


def dense_embedding_args(*, context_size="2048", dtype="float16"):
    return [
        "--runner", "pooling", "--dtype", dtype,
        "--gpu-memory-utilization", os.getenv("EMBEDDING_GPU_MEMORY_UTILIZATION") or "0.05",
        "--max-model-len", context_size, "--max-num-seqs", "32",
    ]


def jina_v5_nano_embedding_args():
    return [
        *dense_embedding_args(dtype="bfloat16"),
        "--trust-remote-code",
        "--hf-overrides", '{"architectures":["JinaEmbeddingsV5Model"]}',
        "--pooler-config", '{"seq_pooling_type":"LAST","use_activation":true}',
    ]


def qwen3_4b_embedding_args():
    return [
        "--runner", "pooling", "--dtype", "bfloat16",
        "--gpu-memory-utilization", os.getenv("EMBEDDING_GPU_MEMORY_UTILIZATION") or "0.125",
        "--max-model-len", "512", "--max-num-seqs", "1",
        "--max-num-batched-tokens", "512", "--enforce-eager",
    ]


def pooling_reranker_args(*, memory="0.025"):
    return [
        "--runner", "pooling", "--dtype", "bfloat16",
        "--gpu-memory-utilization", os.getenv("RERANKER_GPU_MEMORY_UTILIZATION") or memory,
        "--max-model-len", "2048", "--max-num-seqs", "4", "--enforce-eager",
    ]


def qwen3_reranker_args():
    return pooling_reranker_args() + [
        "--hf-overrides", '{"architectures":["Qwen3ForSequenceClassification"],'
        '"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}',
        "--chat-template", str(Path(__file__).with_name("qwen3_reranker.jinja")),
    ]


def gte_reranker_args():
    # The legacy checkpoint (8215cf0) declares the generic NewForSequenceClassification.
    return pooling_reranker_args(memory="0.04") + [
        "--hf-overrides", '{"architectures":["GteNewForSequenceClassification"]}',
        "--trust-remote-code",
    ]


def mxbai_reranker_args():
    return pooling_reranker_args(memory="0.04") + [
        "--hf-overrides", '{"architectures":["Qwen2ForSequenceClassification"],'
        '"classifier_from_token":["0","1"],"method":"from_2_way_softmax"}',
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
    score_template: str | None = None  # Relative to the local checkpoint.


PRESETS = {
    # t-tech/T-lite-it-2.1 at d125c970c553de58fcee3c937d5e4867d4a448d8.
    ("vllm", "T-lite-it-2.1-BF16"): Preset(
        model="T-lite-it-2.1", path="T-lite-it-2.1", role="LLM", port=8000, args=t_lite_args,
    ),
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
    ("vllm", "Qwen3.5-2B-BF16"): Preset(
        model="Qwen3.5-2B", path="Qwen3.5-2B", role="LLM", port=8000, args=qwen35_args,
    ),
    ("vllm", "Qwen3.5-2B-BF16-thinking"): Preset(
        model="Qwen3.5-2B", path="Qwen3.5-2B", role="LLM", port=8000,
        args=lambda: qwen35_args(thinking=True),
    ),
    ("vllm", "Qwen3.5-2B-BF16-tools"): Preset(
        model="Qwen3.5-2B", path="Qwen3.5-2B", role="LLM", port=8000,
        args=lambda: qwen35_args(tools=True),
    ),
    ("vllm", "Qwen3.5-4B-BF16"): Preset(
        model="Qwen3.5-4B", path="Qwen3.5-4B", role="LLM", port=8000, args=qwen35_args,
    ),
    ("vllm", "Qwen3.5-4B-BF16-thinking"): Preset(
        model="Qwen3.5-4B", path="Qwen3.5-4B", role="LLM", port=8000,
        args=lambda: qwen35_args(thinking=True),
    ),
    ("vllm", "Qwen3.5-4B-BF16-tools"): Preset(
        model="Qwen3.5-4B", path="Qwen3.5-4B", role="LLM", port=8000,
        args=lambda: qwen35_args(tools=True),
    ),
    # Qwen/Qwen3.5-9B at c202236235762e1c871ad0ccb60c8ee5ba337b9a.
    ("vllm", "Qwen3.5-9B-BF16"): Preset(
        model="Qwen3.5-9B", path="Qwen3.5-9B", role="LLM", port=8000, args=qwen35_9b_args,
    ),
    ("vllm", "Qwen3.5-9B-BF16-thinking"): Preset(
        model="Qwen3.5-9B", path="Qwen3.5-9B", role="LLM", port=8000,
        args=lambda: qwen35_9b_args(thinking=True),
    ),
    ("vllm", "Qwen3.5-9B-BF16-tools"): Preset(
        model="Qwen3.5-9B", path="Qwen3.5-9B", role="LLM", port=8000,
        args=lambda: qwen35_9b_args(tools=True),
    ),
    ("vllm", "Qwen3-30B-A3B-Instruct-2507-BF16"): Preset(
        model="Qwen3-30B-A3B-Instruct-2507", path="Qwen3-30B-A3B-Instruct-2507",
        role="LLM", port=8000, args=qwen3_2507_instruct_args,
    ),
    ("vllm", "phi-4-BF16"): Preset(
        model="phi-4", path="phi-4", role="LLM", port=8000, args=phi4_args,
    ),
    ("vllm", "gpt-oss-20b-MXFP4"): Preset(
        model="gpt-oss-20b", path="gpt-oss-20b", role="LLM", port=8000, args=gpt_oss_args,
    ),
    # LiquidAI/LFM2.5-24B-A2B-FP8 at f54bf39547fd5b7955abb9fe8d1b151e31fbbddb.
    ("vllm", "LFM2.5-24B-A2B-FP8"): Preset(
        model="LFM2.5-24B-A2B-FP8", path="LFM2.5-24B-A2B-FP8", role="LLM", port=8000, args=lfm25_args,
    ),
    ("vllm", "gemma-4-26B-A4B-it-qat-w4a16-ct"): Preset(
        model="gemma-4-26B-A4B-it-qat-w4a16-ct", path="gemma-4-26B-A4B-it-qat-w4a16-ct",
        role="LLM", port=8000, args=gemma4_args,
    ),
    ("vllm", "gemma-4-26B-A4B-it-qat-w4a16-ct-thinking"): Preset(
        model="gemma-4-26B-A4B-it-qat-w4a16-ct", path="gemma-4-26B-A4B-it-qat-w4a16-ct",
        role="LLM", port=8000, args=lambda: gemma4_args(thinking=True),
    ),
    ("vllm", "gemma-4-26B-A4B-it-qat-w4a16-ct-tools"): Preset(
        model="gemma-4-26B-A4B-it-qat-w4a16-ct", path="gemma-4-26B-A4B-it-qat-w4a16-ct",
        role="LLM", port=8000, args=lambda: gemma4_args(tools=True),
    ),
    ("vllm", "gte-multilingual-base-FP16"): Preset(
        model="gte-multilingual-base", path="gte-multilingual-base", role="EMBEDDING", port=8002,
        args=gte_args,
    ),
    ("vllm", "Qwen3-Embedding-0.6B-FP16"): Preset(
        model="Qwen3-Embedding-0.6B", path="Qwen3-Embedding-0.6B", role="EMBEDDING",
        port=8002, args=dense_embedding_args,
    ),
    # Engine scripts use the -FP16 serving key for the embedding role.
    ("vllm", "Qwen3-Embedding-4B-FP16"): Preset(
        model="Qwen3-Embedding-4B", path="Qwen3-Embedding-4B", role="EMBEDDING",
        port=8002, args=qwen3_4b_embedding_args,
    ),
    ("vllm", "bge-m3-FP16"): Preset(
        model="bge-m3", path="bge-m3", role="EMBEDDING", port=8002,
        args=dense_embedding_args,
    ),
    ("vllm", "multilingual-e5-large-instruct-FP16"): Preset(
        model="multilingual-e5-large-instruct", path="multilingual-e5-large-instruct",
        role="EMBEDDING", port=8002, args=lambda: dense_embedding_args(context_size="512"),
    ),
    # jinaai/jina-embeddings-v5-text-nano-retrieval at ac5d898c8d382b17167c33e5c8af644a3519b47d.
    ("vllm", "jina-embeddings-v5-text-nano-retrieval-FP16"): Preset(
        model="jina-embeddings-v5-text-nano-retrieval", path="jina-embeddings-v5-text-nano-retrieval",
        role="EMBEDDING", port=8002, args=jina_v5_nano_embedding_args,
    ),
    ("vllm", "Qwen3-Reranker-0.6B-BF16"): Preset(
        model="Qwen3-Reranker-0.6B", path="Qwen3-Reranker-0.6B", role="RERANKER",
        port=8004, args=qwen3_reranker_args,
    ),
    ("vllm", "bge-reranker-v2-m3-BF16"): Preset(
        model="bge-reranker-v2-m3", path="bge-reranker-v2-m3", role="RERANKER",
        port=8004, args=lambda: pooling_reranker_args(memory="0.04"),
    ),
    ("vllm", "gte-multilingual-reranker-base-BF16"): Preset(
        model="gte-multilingual-reranker-base", path="gte-multilingual-reranker-base",
        role="RERANKER", port=8004, args=gte_reranker_args,
    ),
    # mixedbread-ai/mxbai-rerank-base-v2 at 3ea9d4dffa7d12a4f366be8e275c349de9fc9865.
    ("vllm", "mxbai-rerank-base-v2-BF16"): Preset(
        model="mxbai-rerank-base-v2", path="mxbai-rerank-base-v2", role="RERANKER",
        port=8004, args=mxbai_reranker_args, score_template="chat_template.jinja",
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
    if preset.score_template:
        template = path / preset.score_template
        if not template.is_file():
            raise ValueError(f"Score template not found: {template}")
        args.extend(["--chat-template", str(template)])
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
