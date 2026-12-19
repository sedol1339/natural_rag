import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from natural_rag_evals.serve_models.presets import resolve_presets


QWEN = "Qwen3.6-35B-A3B"
GTE = "gte-multilingual-base"


class PresetTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"MODELS_DIR": str(self.root)}, clear=True))
        for name in (QWEN, GTE):
            (self.root / name).mkdir()

    def test_aliases_and_defaults(self):
        llm, embed = resolve_presets([QWEN + "=answer", GTE + "=text-embedding-" + GTE], 8100)
        self.assertEqual((llm["model"], llm["path"], llm["port"]), ("answer", str(self.root / QWEN), 8000))
        self.assertEqual(embed["path"], str(self.root / GTE))
        self.assertEqual(embed["port"], 8002)
        self.assertIn('{"method":"mtp","num_speculative_tokens":3}', llm["args"])
        self.assertNotIn("--tool-call-parser", llm["args"])
        self.assertIn('{"architectures":["GteNewModel"]}', embed["args"])

    def test_agent_overrides(self):
        del os.environ["MODELS_DIR"]
        os.environ.update(LLM_MODEL_PATH=str(self.root), LLM_GPUS="2", LLM_CONTEXT_SIZE="4096")
        llm, = resolve_presets([QWEN, "--tools"], 8100)
        self.assertEqual(llm["gpus"], "2")
        self.assertIn("4096", llm["args"])
        self.assertIn("qwen3_coder", llm["args"])

    def test_invalid_pair(self):
        for port in ("0", "8000", "8080", "8123", "65536", "abc", "08002"):
            with self.subTest(port=port), patch.dict(os.environ, EMBEDDING_PORT=port):
                with self.assertRaises(ValueError):
                    resolve_presets([QWEN, GTE], 8123)
        (self.root / GTE).rmdir()
        with self.assertRaises(ValueError):
            resolve_presets([QWEN, GTE], 8123)
