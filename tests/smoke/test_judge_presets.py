from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

from natural_rag.dashboard.api import resolve_config
from natural_rag.datasets.data import HAIKU_5_5, RAGAnswerAndEvals
from natural_rag.datasets.dataset import RAGDataset
from natural_rag.judge_presets import JUDGE_PRESETS, load_presets


class JudgePresetsTest(unittest.TestCase):
    def test_bl_classes(self):
        dataset = RAGDataset(eval_class_name=Path("datasets/bl/eval_class.txt").read_text().strip())
        self.assertIsNot(dataset.eval_class, RAGAnswerAndEvals)
        for key, preset in JUDGE_PRESETS.items():
            expected = RAGAnswerAndEvals if key == "haiku_5_5_no_trim" else dataset.eval_class
            self.assertIs(preset.resolve_class(dataset), expected)
        for key in ("haiku_5_5", "haiku_5_5_no_trim"):
            self.assertEqual(JUDGE_PRESETS[key].llm, HAIKU_5_5)

    def test_dashboard_labels(self):
        meta = yaml.safe_load(Path("engines/dashboard_metainfo.yaml").read_text())
        self.assertEqual(meta["judge_labels"].keys(), JUDGE_PRESETS.keys())
        self.assertEqual(resolve_config("nocorpus", meta), ("nocorpus", "Haiku 5.5"))
        self.assertEqual(resolve_config("oracle judgeQwen", meta), ("oracle", "Qwen 3.6 35B"))

    def test_invalid_presets(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "judges.yaml"
            for value in ("{}", "../bad: {llm: x, eval_class: default_for_dataset}",
                          "bad: {llm: x}", "bad: {llm: x, eval_class: unknown}",
                          "bad: {llm: null, eval_class: default_for_dataset}"):
                path.write_text(value)
                with self.subTest(value=value), self.assertRaises(ValueError):
                    load_presets(path)
