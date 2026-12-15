import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from natural_rag.data import ChecklistEvaluated, RAGAnswerAndEvals


class DashboardTest(unittest.TestCase):
    def test_pipeline_change_preserves_question(self):
        callbacks = []
        dash = MagicMock()

        def callback(*outputs_and_inputs):
            def decorate(function):
                callbacks.append(function)
                return function
            return decorate

        dash.callback = callback
        module_path = Path(__file__).parents[2] / "natural_rag_evals/dashboard.py"
        spec = importlib.util.spec_from_file_location("dashboard_under_test", module_path)
        dashboard = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", {
            "dash": dash,
            "dash_bootstrap_components": MagicMock(),
        }):
            spec.loader.exec_module(dashboard)

        dataset = SimpleNamespace(questions=[
            SimpleNamespace(eval_rules=None),
            SimpleNamespace(eval_rules=SimpleNamespace(checks={"check": SimpleNamespace(score=2)})),
            SimpleNamespace(eval_rules=None),
        ])
        evaluated = ChecklistEvaluated(checks={
            "check": {"decision": True, "reasoning": "Passed", "confidence": "high"},
        })
        evals = {
            "Pipeline A": {1: RAGAnswerAndEvals(answer="Answer 1", evals=evaluated)},
            "Pipeline B": {2: RAGAnswerAndEvals(answer="Answer 2")},
        }
        dashboard.run_dashboard(dataset, evals)
        update_question_options = callbacks[0]

        table = dash.dash_table.DataTable.call_args.kwargs
        self.assertEqual(table["data"][0]["mean"], "1.000")
        self.assertEqual(table["data"][0]["1"], "2/2")
        self.assertEqual(table["style_cell"]["width"], "44px")
        self.assertIn({
            "if": {"column_id": "1", "row_index": 0},
            "backgroundColor": "rgb(76, 175, 80)",
            "color": "#212529",
        }, table["style_data_conditional"])

        dashboard.ctx.triggered_id = "pipeline-select"
        self.assertEqual(update_question_options("Pipeline A", None, None)[::2], ("Pipeline A", 1))
        self.assertEqual(update_question_options("Pipeline B", None, 2)[::2], ("Pipeline B", 2))
        self.assertEqual(update_question_options("Pipeline A", None, 2)[::2], ("Pipeline A", 2))

        dashboard.ctx.triggered_id = "quality-table"
        selected = update_question_options("Pipeline A", {"row": 1, "column_id": "mean"}, 1)
        self.assertEqual(selected[::2], ("Pipeline A", 1))
        selected = update_question_options("Pipeline A", {"row": 1, "column_id": "2"}, 1)
        self.assertEqual(selected[::2], ("Pipeline B", 2))


if __name__ == "__main__":
    unittest.main()
