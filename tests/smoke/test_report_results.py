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

    def test_report_from_offline_evaluation(self):
        self.write_results("eval_results.json", {"summary": {"n_rubric": 1, "rubric_score_ratio": 0.75, "n_reference": 1, "judge_accuracy": 1}})
        answers = self.run_dir / "answers"
        answers.mkdir()
        (answers / "0.txt").write_text("answer", encoding="utf-8")
        (answers / "notes.txt").write_text("notes", encoding="utf-8")

        report = self.generate_report()

        self.assertIn("Сохранено ответов **1**", report)
        self.assertIn("| **всего** | 1 | 0.750 | 1 | 1.000 |", report)
        self.assertNotIn("gpt-4o-mini", report)
