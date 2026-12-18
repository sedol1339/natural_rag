import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from natural_rag.data import RAGAnswerAndEvals, RAGAnswerAndEvalsWithTrimmedAnswer, RubricsEvaluated


class DashboardTest(unittest.TestCase):
    def load_dashboard(self, dash):
        module_path = Path(__file__).parents[2] / "natural_rag_evals/dashboard/legacy.py"
        spec = importlib.util.spec_from_file_location("dashboard_under_test", module_path)
        dashboard = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", {
            "dash": dash,
            "dash_bootstrap_components": MagicMock(),
        }):
            spec.loader.exec_module(dashboard)
        return dashboard

    def test_discover_runs_uses_dataset_directory(self):
        dashboard = self.load_dashboard(MagicMock())
        question = SimpleNamespace(eval_rules=SimpleNamespace(rubrics={"fact": object()}))
        datasets = {
            "small": SimpleNamespace(questions=[question, SimpleNamespace(eval_rules=None)],
                                     eval_class=RAGAnswerAndEvalsWithTrimmedAnswer),
            "large": SimpleNamespace(questions=[question, question], eval_class=RAGAnswerAndEvals),
        }
        verdict = {"rubrics": {"fact": {"decision": True, "reasoning": "Met", "confidence": "high"}}}
        eval_class = RAGAnswerAndEvalsWithTrimmedAnswer
        prefix = "я" * eval_class.TRIM_ANSWER_SYMBOLS
        suffix = "the rest\non a second line"
        excerpt = prefix + eval_class.TRIM_ANSWER_NOTE
        with TemporaryDirectory() as tmp:
            dataset_root = Path(tmp) / "datasets"
            generated = Path(tmp) / "generated"
            for name in datasets:
                dataset_dir = dataset_root / name
                dataset_dir.mkdir(parents=True)
                (dataset_dir / "questions.yaml").touch()
                (dataset_dir / "corpus_info.yaml").touch()
            for name, config in (("small", "config"), ("small", "legacy"), ("small", "unfinished"),
                                 ("small", "without-source"), ("unknown", "config")):
                run = generated / name / config
                (run / "answers").mkdir(parents=True)
                (run / "evals").mkdir()
                if config != "without-source":
                    (run / "answers" / "0.json").write_text(
                        json.dumps({"answer": prefix + suffix}), encoding="utf-8",
                    )
                payload = verdict if config == "legacy" else {"answer": excerpt, "rubric_evals": verdict}
                (run / "evals" / "0.json").write_text(json.dumps(payload), encoding="utf-8")
                if config != "unfinished":
                    (run / "evals" / ".done").touch()

            with patch.object(dashboard.RAGDataset, "load_from_dir",
                              side_effect=lambda path, **kwargs: datasets[path.name]):
                runs = dashboard._discover_runs(generated, dataset_root)

        self.assertEqual(list(runs), ["small"])
        dataset, evals = runs["small"]
        self.assertIs(dataset, datasets["small"])
        self.assertEqual(list(evals), ["small/config", "small/legacy", "small/without-source"])
        self.assertEqual(evals["small/config"][0].answer, prefix + suffix)
        self.assertEqual(evals["small/legacy"][0].answer, prefix + suffix)
        self.assertEqual(evals["small/without-source"][0].answer, excerpt)
        for entries in evals.values():
            self.assertIsInstance(entries[0], RAGAnswerAndEvalsWithTrimmedAnswer)
            self.assertTrue(entries[0].rubric_evals.rubrics["fact"].decision)

        dashboard._render_answer(evals["small/config"][0].answer, dataset.eval_class)
        dashboard.html.Span.assert_called_once_with(suffix, className="text-danger")
        self.assertEqual(dashboard.html.Div.call_args.args[0][0], prefix)

        for answer, selected_class in ((prefix, eval_class), (excerpt, eval_class),
                                       (prefix + suffix, RAGAnswerAndEvals)):
            with self.subTest(length=len(answer), eval_class=selected_class):
                dashboard._render_answer(answer, selected_class)
                dashboard.dcc.Markdown.assert_called_with(answer)

    def test_pipeline_change_preserves_question(self):
        callbacks = []
        dash = MagicMock()

        def callback(*outputs_and_inputs):
            def decorate(function):
                callbacks.append(function)
                return function
            return decorate

        dash.callback = callback
        dashboard = self.load_dashboard(dash)

        dataset = SimpleNamespace(questions=[
            SimpleNamespace(eval_rules=None),
            SimpleNamespace(eval_rules=SimpleNamespace(rubrics={"rubric": SimpleNamespace(score=2)})),
            SimpleNamespace(eval_rules=None),
        ])
        evaluated = RubricsEvaluated(rubrics={
            "rubric": {"decision": True, "reasoning": "Passed", "confidence": "high"},
        })
        evals = {
            "Pipeline A": {1: RAGAnswerAndEvals(answer="Answer 1", rubric_evals=evaluated)},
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
