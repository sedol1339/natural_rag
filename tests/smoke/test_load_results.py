import json
import unittest
from pathlib import Path

from natural_rag.data import RAGAnswerAndEvals
from natural_rag_evals.load_results import load_eval_results, parse_eval_results


ROOT = Path(__file__).parents[2]
REPORT_PATHS = [
    ROOT / "generated/bl_medium/dense_gigachat/eval_results.json",
    ROOT / "generated/bl_medium/ragu_gigachat_local/eval_results.json",
]


class LoadEvalResultsTest(unittest.TestCase):
    def test_recovers_checklist_for_a_saved_empty_answer(self):
        results = parse_eval_results({"rows": [{
            "q_idx": 0,
            "answer": "",
            "method": "rubric",
            "status": "empty_answer",
            "eval_rules": {"checks": {"fact": {"score": 2}, "error": {"score": -1}}},
        }]})
        self.assertEqual(
            {key: value.decision for key, value in results[0].evals.checks.items()},
            {"fact": False, "error": False},
        )

    def test_real_evaluation_reports(self):
        for path in REPORT_PATHS:
            with self.subTest(report=path):
                if not path.is_file():
                    self.skipTest(f"Real evaluation report is not available: {path}")
                report = json.loads(path.read_text(encoding="utf-8"))
                results = load_eval_results(path)

                self.assertEqual(len(results), report["summary"]["n_answers"])
                self.assertEqual(set(results), {row["q_idx"] for row in report["rows"]})
                self.assertEqual(
                    sum(entry.evals is not None for entry in results.values()),
                    report["summary"]["n_rubric"],
                )
                for row in report["rows"]:
                    entry = results[row["q_idx"]]
                    self.assertIsInstance(entry, RAGAnswerAndEvals)
                    self.assertEqual(entry.answer, row["answer"])
                    self.assertIsNone(entry.prompt)
                    if "checks" in row:
                        self.assertEqual(
                            entry.evals.model_dump(mode="json"),
                            {"checks": row["checks"]},
                        )
                    else:
                        self.assertIsNone(entry.evals)


if __name__ == "__main__":
    unittest.main()
