import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ReportResultsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output_dir = Path(directory.name)
        self.run_dir = self.output_dir / "demo"
        self.run_dir.mkdir()
        self.report = self.output_dir / "report.md"

    def write_results(self, name, data):
        (self.run_dir / name).write_text(json.dumps(data), encoding="utf-8")

    def generate_report(self, *args):
        subprocess.run(
            [
                sys.executable, "-m", "natural_rag_evals.report_results",
                "--dataset-path", "tests/fixtures/demo", "--output-dir", str(self.output_dir),
                "--out", str(self.report), *args,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return self.report.read_text(encoding="utf-8")

    def test_report_from_offline_evaluation_without_generation(self):
        self.write_results("eval_results.json", {"summary": {"n": 2, "em": 1, "f1": 0.75}})
        answers = self.run_dir / "answers"
        answers.mkdir()
        (answers / "0.txt").write_text("answer", encoding="utf-8")
        (answers / "notes.txt").write_text("notes", encoding="utf-8")

        report = self.generate_report()

        self.assertIn("Сохранено ответов **1**", report)
        self.assertIn("| **всего** | 2 | 1.000 | 0.750 |", report)
        self.assertNotIn("## Генерация", report)
        self.assertNotIn("## Retrieval", report)
        self.assertNotIn("## Полнота", report)
        self.assertNotIn("gpt-4o-mini", report)

    def test_aggregate_only_results_and_optional_retrieval(self):
        self.write_results("generation_results.json", {
            "Fact Retrieval": {"average_scores": {"rouge_score": 0.7}},
        })
        self.write_results("retrieval_results.json", {
            "Fact Retrieval": {"context_relevancy": 0.5, "evidence_recall": 1},
        })

        report = self.generate_report("--judge-model", "example-model")

        self.assertIn("Судья **example-model**", report)
        self.assertIn("| Fact Retrieval | ? | 0.700 |", report)
        self.assertIn("| Fact Retrieval | 0.500 | 1.000 |", report)
        self.assertNotIn("## Полнота", report)
        self.assertNotIn("Wikontic", report)

    def test_coverage_counts_unusable_recorded_scores(self):
        metric = "rouge_score"
        self.write_results("generation_results.json", {
            "Fact Retrieval": {
                "average_scores": {metric: 0.5},
                "detailed": [
                    {"metrics": {metric: 0.5}},
                    {"metrics": {metric: None}},
                    {"metrics": {metric: float("nan")}},
                ],
            },
        })

        report = self.generate_report()

        self.assertIn("## Полнота", report)
        self.assertIn("2 из 3 значений", report)
