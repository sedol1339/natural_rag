from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from natural_rag.serve_models import control
from natural_rag.serve_models.presets import PRESETS, resolve_model


QWEN = "Qwen3.6-35B-A3B-BF16"
QWEN_THINKING = "Qwen3.6-35B-A3B-BF16-thinking"
QWEN_TOOLS = "Qwen3.6-35B-A3B-BF16-tools"
GTE = "gte-multilingual-base-FP16"
GGUF = "Qwen3.6-35B-A3B-Q4_K_M"


class PresetTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"MODELS_DIR": str(self.root)}, clear=True))
        for name in ("Qwen3.6-35B-A3B", "gte-multilingual-base"):
            (self.root / name).mkdir()

    def test_aliases_and_defaults(self):
        llm = resolve_model("vllm", QWEN, 8100, alias="answer")
        embed = resolve_model("vllm", GTE, 8100)
        self.assertEqual((llm["model"], llm["port"]), ("answer", 8000))
        self.assertEqual(llm["path"], str(self.root / "Qwen3.6-35B-A3B"))
        self.assertEqual(embed["model"], "gte-multilingual-base")
        self.assertEqual(embed["port"], 8002)
        self.assertIn('{"method":"mtp","num_speculative_tokens":3}', llm["args"])
        self.assertIn("--enable-prefix-caching", llm["args"])
        self.assertIn("--enable-prompt-tokens-details", llm["args"])
        self.assertNotIn("--disable-prefix-caching", llm["args"])
        self.assertNotIn("--tool-call-parser", llm["args"])
        self.assertIn('{"enable_thinking":false}', llm["args"])
        self.assertIn('{"architectures":["GteNewModel"]}', embed["args"])
        self.assertEqual(embed["args"][embed["args"].index("--dtype") + 1], "float16")

    def test_phi4_uses_native_generation(self):
        (self.root / "phi-4").mkdir()
        model = resolve_model("vllm", "phi-4-BF16", 8100)
        self.assertEqual((model["model"], model["port"]), ("phi-4", 8000))
        args = model["args"]
        for flag, value in (("--dtype", "bfloat16"), ("--max-model-len", "16384"),
                            ("--gpu-memory-utilization", "0.85")):
            self.assertEqual(args[args.index(flag) + 1], value)
        for flag in ("--chat-template", "--default-chat-template-kwargs", "--reasoning-parser",
                     "--enable-auto-tool-choice", "--tool-call-parser", "--speculative-config"):
            self.assertNotIn(flag, args)
        with patch.dict(os.environ, LLM_GPU_MEMORY_UTILIZATION="0.8"):
            args = resolve_model("vllm", "phi-4-BF16", 8100)["args"]
            self.assertEqual(args[args.index("--gpu-memory-utilization") + 1], "0.8")

    def test_bge_pooling_roles(self):
        for model, dtype, port, role, memory in (
            ("bge-m3", "float16", 8002, "EMBEDDING", "0.05"),
            ("bge-reranker-v2-m3", "bfloat16", 8004, "RERANKER", "0.04"),
        ):
            preset = f"{model}-{'FP16' if role == 'EMBEDDING' else 'BF16'}"
            with self.subTest(model=model):
                (self.root / model).mkdir()
                spec = resolve_model("vllm", preset, 8100)
                self.assertEqual((spec["model"], spec["port"]), (model, port))
                self.assertEqual(spec["path"], str(self.root / model))
                self.assertEqual(spec.get("rerank", False), role == "RERANKER")
                args = spec["args"]
                self.assertEqual(args[args.index("--runner") + 1], "pooling")
                self.assertEqual(args[args.index("--dtype") + 1], dtype)
                self.assertNotIn("--hf-overrides", args)
                self.assertNotIn("--chat-template", args)
                self.assertEqual(args[args.index("--gpu-memory-utilization") + 1], memory)
                with patch.dict(os.environ, {f"{role}_GPU_MEMORY_UTILIZATION": "0.06"}):
                    args = resolve_model("vllm", preset, 8100)["args"]
                    self.assertEqual(args[args.index("--gpu-memory-utilization") + 1], "0.06")

    def test_qwen_context_lengths(self):
        for model in ("Qwen3.5-2B", "Qwen3.5-4B"):
            (self.root / model).mkdir()
        for name, length in ((QWEN, "32768"), ("Qwen3.5-2B-BF16", "65536"), ("Qwen3.5-4B-BF16", "65536")):
            for suffix in ("", "-thinking", "-tools"):
                with self.subTest(preset=name + suffix):
                    args = resolve_model("vllm", name + suffix, 8100)["args"]
                    self.assertEqual(args[args.index("--max-model-len") + 1], length)
                    with patch.dict(os.environ, LLM_CONTEXT_SIZE="40960"):
                        args = resolve_model("vllm", name + suffix, 8100)["args"]
                        self.assertEqual(args[args.index("--max-model-len") + 1], "40960")

    def test_qwen4_fp8(self):
        name = "Qwen4-35B-A3B-FP8"
        (self.root / name).mkdir()
        model = resolve_model("vllm", name, 8100)
        self.assertEqual(model["model"], "Qwen4-35B-A3B")
        self.assertEqual(model["path"], str(self.root / name))
        args = model["args"]
        self.assertEqual(args[args.index("--max-model-len") + 1], "1048576")
        self.assertEqual(args[args.index("--engram-config") + 1], '{"cpu_offload":true}')
        self.assertIn("--enable-prefix-caching", args)
        self.assertNotIn("--speculative-config", args)
        self.assertNotIn("--enable-auto-tool-choice", args)
        self.assertIn('{"reasoning_effort":"off","enable_thinking":false}', args)
        agent = resolve_model("vllm", name + "-thinking", 8100)
        self.assertEqual(agent["model"], model["model"])
        self.assertEqual(agent["path"], model["path"])
        self.assertTrue(agent["qwen4"])
        tools = agent["args"]
        self.assertIn('{"reasoning_effort":"high","enable_thinking":true}', tools)
        self.assertIn("--enable-auto-tool-choice", tools)
        self.assertEqual(tools[tools.index("--tool-call-parser") + 1], "qwen4")
        os.environ["LLM_CONTEXT_SIZE"] = "620000"
        self.assertIn("620000", resolve_model("vllm", name, 8100)["args"])

    def test_agent_overrides(self):
        del os.environ["MODELS_DIR"]
        os.environ.update(LLM_MODEL_PATH=str(self.root), LLM_GPUS="2", LLM_CONTEXT_SIZE="4096")
        llm = resolve_model("vllm", QWEN_THINKING, 8100)
        self.assertEqual(llm["model"], "Qwen3.6-35B-A3B")
        self.assertEqual(llm["gpus"], "2")
        self.assertIn("4096", llm["args"])
        self.assertIn("qwen3_coder", llm["args"])
        self.assertIn('{"enable_thinking":true}', llm["args"])
        self.assertEqual(llm["args"].count("--default-chat-template-kwargs"), 1)
        self.assertEqual(llm["args"][llm["args"].index("--reasoning-parser") + 1], "qwen3")

    def test_tools_without_thinking(self):
        llm = resolve_model("vllm", QWEN_TOOLS, 8100)
        self.assertIn('{"enable_thinking":false}', llm["args"])
        self.assertIn("--enable-auto-tool-choice", llm["args"])
        self.assertIn("qwen3_coder", llm["args"])
        self.assertNotIn("--reasoning-parser", llm["args"])

    def test_shared_gguf(self):
        preset = PRESETS["llamacpp", GGUF]
        weights = self.root / preset.path
        weights.parent.mkdir()
        weights.touch()
        other = replace(preset, args=lambda: ["--ctx-size", "8192"])
        with patch.dict(PRESETS, {("llamacpp", "other"): other}):
            a = resolve_model("llamacpp", GGUF, 8100)
            b = resolve_model("llamacpp", "other", 8100)
        self.assertEqual(a["path"], b["path"])
        self.assertIn("/models/" + weights.name, a["args"])
        self.assertIn("/models/" + weights.name, b["args"])
        self.assertNotEqual(a["args"], b["args"])

    def test_invalid_args(self):
        for port in ("0", "8080", "8123", "65536", "abc", "08002"):
            with self.subTest(port=port), patch.dict(os.environ, EMBEDDING_PORT=port):
                with self.assertRaises(ValueError):
                    resolve_model("vllm", GTE, 8123)
        for backend, name in (("openrouter", "short"), ("llamacpp", QWEN), ("vllm", GGUF),
                              ("llamacpp", GGUF)):
            with self.subTest(backend=backend, name=name), self.assertRaises(ValueError):
                resolve_model(backend, name, 8100)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            control.main("serve", "vllm", QWEN, GTE)

    def test_openrouter(self):
        os.environ.clear()
        name = "deepseek/deepseek-v4.1-flash-1214"
        self.assertEqual(resolve_model("openrouter", name, 8100)["model"], name)
