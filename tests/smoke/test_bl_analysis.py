import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from prepare_dataset import bl_analysis as audit


class BlAnalysisTest(unittest.TestCase):
    def test_prompts(self):
        with TemporaryDirectory() as tmp, patch.object(audit, "DATA", Path(tmp)):
            (audit.DATA / "agent_description.txt").write_text("Help players.")
            (audit.DATA / "questions.yaml").write_text(
                "- text: skip me\n"
                "- text: check me # inline\n  reference_answers: [ref]\n"
                "  metadata: {comment: note}\n  eval_rules: {rubrics: {'0': {score: 1}}}\n"
            )
            run = Path(tmp) / "run"
            for folder, cmd in [(run, "rg foo docs"), (Path(tmp) / "run ND", "rg bar docs")]:
                (folder / "answers").mkdir(parents=True)
                (folder / "evals" / audit.DEFAULT_JUDGE).mkdir(parents=True)
                call = {"function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}
                prefix = "A" * audit.Evaluation.TRIM_ANSWER_SYMBOLS
                answer = {"answer": prefix + "tail", "extra": {"steps": [{"tools": [call]}]}}
                (folder / "answers/1.json").write_text(json.dumps(answer))
                evaluation = {"answer": prefix + audit.Evaluation.TRIM_ANSWER_NOTE, "rubric_evals": {
                    "rubrics": {"0": {"decision": True, "confidence": "high", "reasoning": "ok"}},
                }}
                (folder / "evals" / audit.DEFAULT_JUDGE / "1.json").write_text(json.dumps(evaluation))
            with patch.object(audit, "RUN", run), patch.object(audit, "OUTPUT", Path(tmp)):
                [(index, prompt)] = list(audit.prompts())
            self.assertEqual(index, 1)
            self.assertNotIn("skip me", prompt)
            for part in ["Help players.", "# inline", "comment: note", "rg foo docs", "rg bar docs",
                         "tail", "answer_seen_by_judge", "decision: true"]:
                self.assertIn(part, prompt)

    def test_limit_counts_only_new_questions(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(audit, "DATA", Path(tmp)),
            patch.object(audit, "OUTPUT", Path(tmp)),
            patch.object(audit, "transcript", return_value="ok"),
            patch.object(audit, "Agents"),
            patch.object(audit, "analyze", return_value={"score": 5, "explanation": "OK"}) as analyze,
            patch.dict("os.environ", BL_ANALYSIS_SOCKET="unused", LLM_PROXY_URL="unused"),
            patch("sys.argv", ["bl_analysis", "--limit-questions", "2"]),
            patch("builtins.print"),
        ):
            (audit.DATA / "agent_description.txt").write_text("Help players.")
            sample = "- reference_answers: [ref]\n  eval_rules: {rubrics: {}}\n"
            (audit.DATA / "questions.yaml").write_text(sample + "- text: skip\n" + sample * 3)
            (audit.OUTPUT / "answers").mkdir()
            (audit.OUTPUT / "answers/2.json").write_text('{"score": 4, "explanation": "Done"}')
            audit.main()
            self.assertEqual([call.args[1] for call in analyze.call_args_list], [0, 3])
            audit.main()
            audit.main()
            self.assertEqual([call.args[1] for call in analyze.call_args_list], [0, 3, 4])

    def test_final_exchange(self):
        with TemporaryDirectory() as tmp, patch.object(audit, "OUTPUT", Path(tmp)), patch.object(audit, "recording"):
            raw = Path(tmp) / "requests/infer/4/raw"
            raw.mkdir(parents=True)
            agents = Mock()
            agents.run.return_value = {"answer": "4\n\nReason.\n\nFix."}
            (raw / "000001.json.gz").touch()
            choice = {"message": {"content": "4\n\nReason.\n\nFix."}, "finish_reason": "stop"}
            with gzip.open(raw / "000002.json.gz", "wt") as stream:
                json.dump({"response": {"body": {"choices": [choice]}}}, stream)
            self.assertEqual(audit.analyze(agents, 4, "prompt"), {"score": 4, "explanation": "Reason.\n\nFix."})
            self.assertTrue(agents.run.call_args.kwargs["require_first_tool"])
            self.assertEqual(list(raw.iterdir()), [raw / "000002.json.gz"])

    def test_invalid_verdict(self):
        for answer in ["0\n\nBad", "5\nMissing blank line", "5\n\n", "4\n\nA\n\nB\n\nC"]:
            with self.assertRaises(ValueError):
                audit.parse_answer(answer)
