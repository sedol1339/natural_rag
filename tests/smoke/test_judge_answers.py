import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from natural_rag_evals.__main__ import main


def completion(verdict):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(verdict)))])


def rubric(decision):
    return {"decision": decision, "reasoning": "Checked the answer", "confidence": "high"}


RUBRIC = {"rubrics": {
    "reward": {"rubric": "Accept the first fact", "score": 2},
    "penalty": {"rubric": "Mentions an error", "score": -3},
}}
VERDICT = {"rubrics": {"reward": rubric(True), "penalty": rubric(True)}}


def question(index):
    return {"text": f"Question {index}", "eval_rules": RUBRIC, "reference_answers": ["Background"]}


class JudgeAnswersTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.dataset = root / "dataset"
        self.dataset.mkdir()
        (self.dataset / "corpus_info.yaml").write_text("[]", encoding="utf-8")
        self.answers_dir = root / "answers"
        self.answers_dir.mkdir()
        self.evals_dir = root / "evals"

    def evaluate(self, questions, answers, replies, status=0):
        (self.dataset / "questions.yaml").write_text(json.dumps(questions), encoding="utf-8")
        for index, answer in answers.items():
            (self.answers_dir / f"{index}.json").write_text(json.dumps(answer), encoding="utf-8")

        responses = iter(replies)

        async def respond(**request):
            reply = next(responses)
            if isinstance(reply, Exception):
                raise reply
            return reply(**request) if callable(reply) else reply

        client = MagicMock()
        create = AsyncMock(side_effect=respond)
        client.return_value.__aenter__.return_value.chat.completions.create = create
        fake_openai = SimpleNamespace(AsyncOpenAI=client, OpenAIError=RuntimeError)
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr), patch.dict("sys.modules", {"openai": fake_openai}):
            self.assertEqual(main([
                "evaluate", "--dataset-path", str(self.dataset), "--answers-dir", str(self.answers_dir),
                "--out", str(self.evals_dir), "--judge-model", "test-judge",
                "--concurrency", "1", "--api-key", "test-secret",
            ]), status, stderr.getvalue())
        if replies:
            self.assertEqual(client.call_args.kwargs["max_retries"], 0)
        else:
            client.assert_not_called()
        self.assertEqual(create.await_count, len(replies))
        return stderr.getvalue()

    def test_saves_only_verdict_for_each_question(self):
        def reply(**request):
            prompt = request["messages"][0]["content"]
            self.assertIn("Background", prompt)
            self.assertIn("Mentions an error", prompt)
            return completion(VERDICT)

        stderr = self.evaluate([question(0), {"text": "No rubric"}, question(2)], {
            0: {"answer": "First answer"}, 2: {"answer": "Second answer"},
        }, [reply, reply])
        self.assertEqual(stderr.splitlines(), [
            "Judge 0/2 (judged: 0, failed: 0)",
            "Judge 1/2 (judged: 1, failed: 0)",
            "Judge 2/2 (judged: 2, failed: 0)",
        ])
        self.assertEqual({path.name for path in self.evals_dir.iterdir()}, {"0.json", "2.json", ".done"})
        for index in (0, 2):
            self.assertEqual(json.loads((self.evals_dir / f"{index}.json").read_text()), VERDICT)

    def test_rejects_dataset_without_rubrics_before_judging(self):
        stderr = self.evaluate([{"text": "No rubric", "reference_answers": ["Fact"]}], {
            0: {"answer": "Fact"},
        }, [], status=1)
        self.assertIn("The dataset has no questions with evaluation rubrics", stderr)
        self.assertFalse(self.evals_dir.exists())

    def test_missing_rubric_verdict_is_a_failure(self):
        stderr = self.evaluate([question(0)], {0: {"answer": "Answer"}}, [
            completion({"rubrics": {}}),
        ], status=1)
        self.assertIn("Judge 1/1 (judged: 0, failed: 1)", stderr)
        self.assertIn("Question 0: ValueError: Judge reply did not match the rubric IDs", stderr)
        self.assertFalse(self.evals_dir.exists())

    def test_api_error_stops_before_the_next_question(self):
        self.evals_dir.mkdir()
        flag = self.evals_dir / ".done"
        flag.touch()
        stderr = self.evaluate([question(index) for index in range(3)], {
            index: {"answer": "Answer"} for index in range(3)
        }, [completion(VERDICT), RuntimeError("HTTP 403: test-secret")], status=1)
        self.assertIn("Judge 2/3 (judged: 1, failed: 1)", stderr)
        self.assertIn("Question 1: RuntimeError: HTTP 403: [redacted]", stderr)
        self.assertNotIn("test-secret", stderr)
        self.assertFalse(flag.exists())
        self.assertFalse(list(self.evals_dir.glob("*.json")))

    def test_rejects_missing_and_empty_answers_before_judging(self):
        stderr = self.evaluate([question(index) for index in range(3)], {
            0: {"answer": "Answer"}, 1: {"answer": " \n"},
        }, [], status=1)
        self.assertIn("1/3 answers", stderr)
        self.assertIn("question indices: 1, 2", stderr)
        self.assertFalse(self.evals_dir.exists())

    def test_scores_confirmed_empty_completion_without_calling_the_judge(self):
        self.evaluate([question(0)], {
            0: {"answer": "", "extra": {"empty_completion": "length"}},
        }, [])
        verdict = json.loads((self.evals_dir / "0.json").read_text())
        self.assertEqual({key: value["decision"] for key, value in verdict["rubrics"].items()},
                         {"reward": False, "penalty": False})
