import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from natural_rag.datasets.data import Question, RAGAnswerAndEvals, RAGAnswerAndEvalsWithTrimmedAnswer
from natural_rag.datasets.dataset import RAGDataset
from natural_rag.dashboard.api import answer_card, summary
from natural_rag.dashboard.discovery import scan


class DashboardTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.generated = Path(tmp.name)
        self.dataset = RAGDataset(
            eval_class_name=RAGAnswerAndEvalsWithTrimmedAnswer.__name__,
            questions=[Question.model_validate({
                "text": "Question",
                "eval_rules": {"rubrics": {"fact": {"score": 2, "rubric": "Has fact"}}},
            })],
        )
        self.verdict = {"rubrics": {"fact": {"decision": True, "reasoning": "Met", "confidence": "high"}}}
        self.prefix = "я" * self.dataset.eval_class.TRIM_ANSWER_SYMBOLS
        self.suffix = "the rest\non a second line"
        self.excerpt = self.prefix + self.dataset.eval_class.TRIM_ANSWER_NOTE

    def write_stage(self, config, stage, payload, *, done=True):
        directory = self.generated / "small" / config / stage
        directory.mkdir(parents=True)
        (directory / "0.json").write_text(json.dumps(payload), encoding="utf-8")
        if done:
            (directory / ".done").touch()

    def test_config_descriptions(self):
        project = self.generated / "project"
        path = project / "engines/example/configs/plain.sh"
        path.parent.mkdir(parents=True)
        self.write_stage("plain", "answers", {"answer": "test"})
        results = scan("small", self.dataset, self.generated)
        with patch("natural_rag.dashboard.api.PROJECT_ROOT", project):
            self.assertIsNone(summary(results)["runs"][0]["description"])
            path.write_text("CONFIG_NAME=plain\nCONFIG_DESCRIPTION='First\nSecond'\nexit 1\n")
            self.assertEqual(summary(results)["runs"][0]["description"], "First\nSecond")

    def test_judge_variants_inherit_base_description_without_base_run(self):
        project = self.generated / "project"
        path = project / "engines/example/configs/plain.sh"
        path.parent.mkdir(parents=True)
        path.write_text("CONFIG_DESCRIPTION='Base description'\n")
        (project / "engines/dashboard_metainfo.yaml").write_text("""default_judge: haiku_5_5
judge_labels:
  haiku_5_5: default
  astra_6_3: astra
judge_suffixes:
  " judgeAstra": astra_6_3
descriptions:
  oracle: Reference answer
""")
        for config in ("oracle", "oracle judgeAstra", "plain judgeAstra", "plain judgeAstra extra"):
            self.write_stage(config, "answers", {"answer": "test"})
        results = scan("small", self.dataset, self.generated)
        with patch("natural_rag.dashboard.api.PROJECT_ROOT", project):
            runs = summary(results)["runs"]
        self.assertEqual({r["config"]: (r["description"], r["judge"]) for r in runs}, {
            "oracle": ("Reference answer", "default"),
            "oracle judgeAstra": ("Reference answer", "astra"),
            "plain judgeAstra": ("Base description", "astra"),
            "plain judgeAstra extra": (None, "default"),
        })

    def test_config_groups(self):
        project = self.generated / "project"
        path = project / "engines" / "dashboard_metainfo.yaml"
        path.parent.mkdir(parents=True)
        path.write_text("""config_groups:
  Dense: [dense 512, missing, bm25]
  Graph: [lightrag, hipporag]
pareto_excluded_groups: [Graph]
pareto_group_colors:
  Dense: "#1764cb"
""")
        expected = {
            "Dense": ["dense 512", "bm25"],
            "Graph": ["lightrag", "hipporag"],
            "Ungrouped": ["agent_deepseek_4x1_bash", "custom", "dense_new", "llms", "plain", "roc"],
        }
        for configs in expected.values():
            for config in configs:
                self.write_stage(config, "answers", {"answer": "test"})
        results = scan("small", self.dataset, self.generated)
        with patch("natural_rag.dashboard.api.PROJECT_ROOT", project):
            snapshot = summary(results)
        self.assertEqual(list(snapshot["config_groups"].items()), list(expected.items()))
        self.assertEqual(snapshot["pareto_group_colors"], {"Dense": "#1764cb"})
        self.assertEqual(snapshot["pareto_excluded_groups"], ["Graph"])

    def test_config_in_multiple_groups(self):
        project = self.generated / "project"
        path = project / "engines" / "dashboard_metainfo.yaml"
        path.parent.mkdir(parents=True)
        path.write_text("""config_groups:
  Dense: [dense 512]
  Comparison: [dense 512]
""")
        for config in ("dense 512", "plain"):
            self.write_stage(config, "answers", {"answer": "test"})
        results = scan("small", self.dataset, self.generated)
        with patch("natural_rag.dashboard.api.PROJECT_ROOT", project):
            snapshot = summary(results)
        self.assertEqual(list(snapshot["config_groups"].items()), [
            ("Dense", ["dense 512"]),
            ("Comparison", ["dense 512"]),
            ("Ungrouped", ["plain"]),
        ])
        self.assertEqual([run["config"] for run in snapshot["runs"]], ["dense 512", "plain"])

    def test_verdict_formats_and_missing_original(self):
        full = self.prefix + self.suffix
        evaluation = {"answer": self.excerpt, "rubric_evals": self.verdict}
        for config in ("current", "legacy", "unfinished", "without-source"):
            if config != "without-source":
                self.write_stage(config, "answers", {"answer": full})
            self.write_stage(config, "evals", self.verdict if config == "legacy" else evaluation,
                             done=config != "unfinished")

        results = scan("small", self.dataset, self.generated)
        runs = {run["config"]: run for run in summary(results)["runs"]}
        self.assertEqual(set(runs), {"current", "legacy", "unfinished", "without-source"})
        for config, run in runs.items():
            with self.subTest(config=config):
                card = answer_card(results, results.runs[config], 0)
                cell = run["cells"][0]
                self.assertEqual(cell["has_answer"], config != "without-source")
                if config == "unfinished":
                    self.assertIsNone(run["mean"])
                    self.assertIsNone(cell["score"])
                    self.assertIsNone(card["verdicts"])
                else:
                    self.assertEqual(run["mean"], 1)
                    self.assertEqual(cell["score"], {"actual": 2, "maximum": 2})
                    self.assertEqual(card["verdicts"], self.verdict["rubrics"])
                if config == "current":
                    self.assertEqual(card["answer"], self.prefix)
                    self.assertEqual(card["unevaluated_tail"], self.suffix)
                else:
                    self.assertEqual(card["answer"], self.excerpt if config == "without-source" else full)
                    self.assertIsNone(card["unevaluated_tail"])

    def test_only_confirmed_truncation_is_highlighted(self):
        full = self.prefix + self.suffix
        trimmed = RAGAnswerAndEvalsWithTrimmedAnswer
        for i, (cls, answer, evaluated) in enumerate((
            (trimmed, self.prefix, self.prefix),
            (trimmed, self.excerpt, self.excerpt),
            (trimmed, full, self.prefix),
            (trimmed, full, "x" + self.excerpt[1:]),
            (RAGAnswerAndEvals, full, self.excerpt),
        )):
            with self.subTest(eval_class=cls.__name__, length=len(answer), evaluated_length=len(evaluated)):
                config = str(i)
                self.write_stage(config, "answers", {"answer": answer})
                self.write_stage(config, "evals", {"answer": evaluated, "rubric_evals": self.verdict})
                dataset = RAGDataset(questions=self.dataset.questions, eval_class_name=cls.__name__)
                results = scan("small", dataset, self.generated)
                card = answer_card(results, results.runs[config], 0)
                self.assertEqual(card["answer"], answer)
                self.assertIsNone(card["unevaluated_tail"])
