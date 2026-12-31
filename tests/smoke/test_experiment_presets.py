import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from natural_rag.model_presets import (
    MODEL_PRESETS, ROLES, compatible_index_presets, config_roles, load_presets, models_for,
)

QWEN = "Qwen 3.6 35B"
QWEN4 = "Qwen 4 35B"
ASTRA = "Astra 6.3"


class ExperimentPresetsTest(unittest.TestCase):
    def test_default_and_overrides(self):
        defaults = {role: role.lower() for role in ROLES}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "presets.yaml"
            path.write_text(f"_default: {defaults}\nBase: {{}}\nOther: {{INFERENCE_LLM: cloud}}\n")
            self.assertEqual(load_presets(path), {
                "Base": defaults, "Other": defaults | {"INFERENCE_LLM": "cloud"},
            })
            path.write_text("_default: {INFERENCE_LLM: cloud}\nBase: {}\n")
            with self.assertRaisesRegex(ValueError, "_default"):
                load_presets(path)

    def test_models(self):
        for name in (QWEN, QWEN4, ASTRA):
            models = MODEL_PRESETS[name]
            with self.subTest(name=name):
                self.assertEqual(set(models), set(ROLES))
                self.assertEqual(models["INDEXING_HEAVY_LLM"], "moonshotai/kimi-k3")
                self.assertEqual(models["EMBEDDER"], "gte-multilingual-base")
                self.assertEqual(models["RERANKER"], "Qwen3-Reranker-0.6B")
                expected = "Qwen4-35B-A3B" if name == QWEN4 else "Qwen3.6-35B-A3B"
                self.assertEqual(models["INDEXING_LLM"], expected)
                if name in (QWEN, QWEN4):
                    self.assertEqual(models["INFERENCE_LLM"], expected)
                else:
                    self.assertIn("/", models["INFERENCE_LLM"])

    def test_flags_and_partial_presets(self):
        roles = config_roles("USE_INDEX=(plain:/index)\nUSE_INFERENCE_LLM=1\nUSE_EMBEDDER=0")
        self.assertEqual(roles, {"INFERENCE_LLM"})
        with patch.dict(MODEL_PRESETS, partial={"INFERENCE_LLM": "cloud/test"}):
            self.assertEqual(models_for("partial", roles), {"INFERENCE_LLM": "cloud/test"})
            with self.assertRaisesRegex(ValueError, "EMBEDDER"):
                models_for("partial", roles | {"EMBEDDER"})
        with self.assertRaisesRegex(ValueError, "Unknown"):
            models_for("../preset", frozenset())
        for script in ("USE_LLM=1", "USE_RERANKER=yes", "USE_EMBEDDER=0\nUSE_EMBEDDER=1"):
            with self.assertRaises(ValueError):
                config_roles(script)

    def test_index_compatibility(self):
        for flags in ("", "USE_INFERENCE_LLM=1", "USE_EMBEDDER=1", "USE_INDEXING_HEAVY_LLM=1"):
            candidates = compatible_index_presets(QWEN4, config_roles(flags))
            self.assertEqual(candidates[0], QWEN4)
            roles = config_roles(flags) & {"INDEXING_LLM", "INDEXING_HEAVY_LLM", "EMBEDDER"}
            self.assertEqual(set(candidates), {
                name for name, models in MODEL_PRESETS.items()
                if all(models[role] == MODEL_PRESETS[QWEN4][role] for role in roles)
            })
        graph = config_roles("USE_INDEXING_LLM=1\nUSE_EMBEDDER=1\nUSE_INFERENCE_LLM=1")
        self.assertIn(QWEN, compatible_index_presets(ASTRA, graph))
        self.assertNotIn(QWEN4, compatible_index_presets(ASTRA, graph))
        with patch.dict(MODEL_PRESETS, other={**MODEL_PRESETS[ASTRA], "EMBEDDER": "other"},
                        partial={"INDEXING_LLM": "Qwen3.6-35B-A3B"}):
            candidates = compatible_index_presets(ASTRA, graph)
            self.assertNotIn("other", candidates)
            self.assertNotIn("partial", candidates)

    def test_bash_reload(self):
        with TemporaryDirectory() as directory:
            config = Path(directory) / "config.sh"
            config.write_text("USE_INFERENCE_LLM=1\nUSE_INDEXING_LLM=0\n")
            result = subprocess.run(
                ["bash", "-euc", """
                source runs/common.sh
                source "$1"
                load_model_preset "Astra 6.3" "$1"
                [[ $INFERENCE_LLM == openai/gpt-6.3-astra && $USE_INFERENCE_LLM == 1 ]]
                [[ $USE_INDEXING_LLM == 0 && ! -v INDEXING_LLM ]]
                load_model_preset "Qwen 4 35B" /dev/null
                [[ $MODEL_PRESET == "Qwen 4 35B" && ! -v INFERENCE_LLM && $USE_INFERENCE_LLM == 0 ]]
                if load_model_preset absent "$1"; then exit 1; fi
                [[ ! -v MODEL_PRESET && ! -v INFERENCE_LLM ]]
                """, "bash", str(config)],
                env={**os.environ, "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"},
                text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Unknown model preset", result.stderr)
