"""Verify the standalone Baseline runner with deterministic model substitutes."""

import asyncio
import json
import pickle
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
ENGINE = str(ROOT / "engines/baseline")
DATASET = ROOT / "tests/fixtures/demo"


class FixtureIndex:
    def __init__(self):
        self.names = []

    def add(self, name, texts):
        self.names.append(name)

    def search(self, query, n):
        return [(1.0, name) for name in reversed(self.names)][:n]


class FixtureLLM:
    def __init__(self, client, model_name):
        pass

    async def chat_completion(self, messages):
        request = json.loads(messages[-1]["content"])
        if set(request) != {"question", "entries"}:
            raise AssertionError(request)
        if [entry["name"] for entry in request["entries"]] != ["root entry", "child"]:
            raise AssertionError(request)
        return "fixture answer"


class BaselineLegacyTest(unittest.TestCase):
    def test_answer_only_cli_reads_old_and_current_pickles(self):
        with patch.object(sys, "path", [ENGINE, *sys.path]):
            import baseline_run
            from entry_models import Entry

        modules = {name: ModuleType(name) for name in (
            "ragu", "ragu.models", "ragu.models.llm", "ragu.models.openai",
        )}
        modules["ragu.models.llm"].LLMOpenAI = FixtureLLM
        modules["ragu.models.openai"].CachedAsyncOpenAI = lambda **kwargs: None
        entries = {
            entry.name: entry for entry in (
                Entry(name="root entry", text="root", summary="root", keywords=[], parent=""),
                Entry(name="child", text="child", summary="child", keywords=[], parent="root entry"),
            )
        }
        # Protocol 0 exposes the same module/class lookup without rewriting frame lengths.
        original_pickle = pickle.dumps(entries, protocol=0)
        self.assertIn(b"entry_models\nEntry\n", original_pickle)
        for module_name in ("natural_rag.baseline.struct", "struct", "entry_models"):
            with self.subTest(module=module_name), TemporaryDirectory() as output:
                root = Path(output) / DATASET.name
                index = root / "index" / "entries.pkl"
                index.parent.mkdir(parents=True)
                data = (
                    pickle.dumps(entries)
                    if module_name == "entry_models"
                    else original_pickle.replace(
                        b"entry_models\nEntry\n", f"{module_name}\nEntry\n".encode(),
                    )
                )
                index.write_bytes(data)
                args = SimpleNamespace(
                    dataset_path=DATASET, output_dir=Path(output), build_index=False, answer=True,
                    openai_base_url="http://unused", openai_api_key="fixture",
                    openai_rate_min_delay=0, openai_rate_max_simultaneous=1,
                    llm_cache=None, llm_debug_cache=None, max_completion_tokens=64, llm_model="fixture",
                )
                with patch.dict(sys.modules, modules), patch("tree.VectorIndex", FixtureIndex):
                    asyncio.run(baseline_run.run(args))
                self.assertEqual((root / "answers" / "0.txt").read_text(), "fixture answer")
                context = json.loads((root / "answers" / "0.context.json").read_text())
                self.assertEqual([match["name"] for match in context["matches"]], ["child", "root entry"])
                self.assertEqual(index.read_bytes(), data)
                self.assertIs(sys.modules["struct"], struct)


if __name__ == "__main__":
    unittest.main()
