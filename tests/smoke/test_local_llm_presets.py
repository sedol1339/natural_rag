import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from natural_rag.model_presets import models_for
from natural_rag.serve_models.presets import resolve_model


ROOT = Path(__file__).resolve().parents[2]
NEMOTRON = "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
LOCAL_MODELS = (
    ("Qwen 3.5 4B Local", "Qwen3.5-4B", "Qwen3.5-4B-BF16", "qwen3"),
    ("Qwen 3.5 0.8B Local", "Qwen3.5-0.8B", "Qwen3.5-0.8B-BF16", "qwen3"),
    ("Nemotron 3.5 Lightning 30B BF16", NEMOTRON, NEMOTRON, "nemotron_v3"),
)


class LocalLlmPresetsTest(unittest.TestCase):
    def test_local_serve_modes(self):
        script = r'''
source runs/common.sh
serve_models() { printf "%s\n" "$@"; }
serve_llm "$1" "$2"
'''
        for experiment, model, base_preset, parser in LOCAL_MODELS:
            self.assertEqual(models_for(experiment, {"INDEXING_LLM", "INFERENCE_LLM"}), {
                "INDEXING_LLM": model, "INFERENCE_LLM": model,
            })
            for mode in ("", "tools", "thinking"):
                with self.subTest(model=model, mode=mode), tempfile.TemporaryDirectory() as models_dir:
                    preset = f"{base_preset}-{mode}" if mode else base_preset
                    invocation = subprocess.check_output(
                        ["bash", "-euc", script, "bash", model, mode], cwd=ROOT, text=True,
                    )
                    self.assertEqual(invocation.splitlines(), ["vllm", preset])
                    model_path = Path(models_dir).resolve() / model
                    model_path.mkdir()
                    with patch.dict(os.environ, {"MODELS_DIR": models_dir}, clear=True):
                        route = resolve_model("vllm", preset, 8100)
                    self.assertEqual(route["model"], model)
                    self.assertEqual(Path(route["path"]), model_path)
                    args = route["args"]
                    kwargs = args[args.index("--default-chat-template-kwargs") + 1]
                    self.assertEqual(json.loads(kwargs)["enable_thinking"], mode == "thinking")
                    self.assertEqual("--enable-auto-tool-choice" in args, bool(mode))
                    self.assertEqual("--language-model-only" in args, model != NEMOTRON)
                    if mode:
                        self.assertEqual(args[args.index("--reasoning-parser") + 1], parser)
                        self.assertEqual(args[args.index("--tool-call-parser") + 1], "qwen3_coder")
