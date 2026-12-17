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


def check(decision):
    return {"decision": decision, "reasoning": "Checked the answer", "confidence": "high"}


class JudgeAnswersTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.dataset = root / "mixed"
        self.dataset.mkdir()
        (self.dataset / "corpus_info.yaml").write_text("[]", encoding="utf-8")
        self.answers_dir = root / "answers"
        self.answers_dir.mkdir()
        self.report_path = root / "metrics" / "judge.json"

    def evaluate(self, questions, answers, replies, status=0):
        (self.dataset / "questions.yaml").write_text(json.dumps(questions), encoding="utf-8")
        for idx, answer in answers.items():
            (self.answers_dir / f"{idx}.txt").write_text(answer, encoding="utf-8")

        client = MagicMock()
        async def respond(**request):
            reply = next(responses)
            if isinstance(reply, Exception):
                raise reply
            return reply(**request) if callable(reply) else reply

        responses = iter(replies)
        create = AsyncMock(side_effect=respond)
        client.return_value.__aenter__.return_value.chat.completions.create = create
        fake_openai = SimpleNamespace(AsyncOpenAI=client, OpenAIError=RuntimeError)
        with redirect_stdout(StringIO()), patch.dict("sys.modules", {"openai": fake_openai}):
            self.assertEqual(main([
                "evaluate", "--dataset-path", str(self.dataset), "--answers-dir", str(self.answers_dir),
                "--out", str(self.report_path), "--judge-model", "test-judge", "--group-by", "reasoning_type",
                "--concurrency", "1", "--api-key", "test-secret",
            ]), status)
        self.assertEqual(client.call_args.kwargs["max_retries"], 0)
        self.assertEqual(create.await_count, len(replies))
        return json.loads(self.report_path.read_text()) if self.report_path.exists() else None

    def test_selects_judging_method_per_question(self):
        questions = [
            {"text": "Question with a checklist", "reference_answers": ["Background"], "eval_rules": {
                "checks": {
                    "reward": {"check": "Accept the first fact", "score": 2},
                    "penalty": {"check": "Mentions an error", "score": -3},
                    "optional": {"check": "Includes optional detail", "score": 0},
                },
            }},
            {"text": "Question with a reference", "reference_answers": ["First"], "eval_rules": {},
             "metadata": {"answer_aliases": ["Alternate"], "reasoning_type": "fact"}},
            {"text": "Question without either", "metadata": {"reasoning_type": "skip"}},
        ]
        verdict = {"checks": {"reward": check(True), "penalty": check(True), "optional": check(False)}}

        def reply(**request):
            prompt = request["messages"][0]["content"]
            if "Question with a checklist" in prompt:
                self.assertIn("Background", prompt)
                self.assertIn("Mentions an error", prompt)
                return completion(verdict)
            self.assertIn("Question with a reference", prompt)
            self.assertIn("Alternate", prompt)
            return completion({"correct": True, "reason": "Matches the alternate answer"})

        # Independent questions may reach the judge in either order.
        answers = {0: "Answer to check", 1: "Alternate", 2: "Unscorable answer"}
        stderr = StringIO()
        with redirect_stderr(stderr):
            report = self.evaluate(questions, answers, [reply, reply])
        self.assertEqual(stderr.getvalue().splitlines(), [
            "Judge 0/2 (judged: 0, failed: 0)",
            "Judge 1/2 (judged: 1, failed: 0)",
            "Judge 2/2 (judged: 2, failed: 0)",
        ])
        rubric, reference, unscorable = report["rows"]
        self.assertEqual(rubric["checks"], verdict["checks"])
        self.assertEqual((rubric["actual_score"], rubric["max_score"], rubric["score_ratio"]), (-1, 2, -0.5))
        self.assertTrue(reference["judge_correct"])
        self.assertEqual(unscorable["status"], "unscorable")
        summary = report["summary"]
        self.assertNotIn("dataset", summary)
        self.assertEqual((summary["n_judged"], summary["n_missing"], summary["n_unscorable"]), (2, 0, 1))
        self.assertEqual((summary["rubric_score_ratio"], summary["judge_accuracy"]), (-0.5, 1.0))
        self.assertEqual(summary["by_group"]["fact"]["n_reference"], 1)
        for record in [summary, *report["rows"]]:
            self.assertNotIn("em", record)
            self.assertNotIn("f1", record)

    def test_incomplete_checklist_is_a_failure(self):
        questions = [{"text": "Rubric only", "eval_rules": {
            "checks": {"required": {"check": "Contains the required fact", "score": 1}},
        }}]
        stderr = StringIO()
        with redirect_stderr(stderr):
            report = self.evaluate(questions, {0: "Answer"}, [completion({"checks": {}})], status=1)
        self.assertIn("Judge 1/1 (judged: 0, failed: 1)", stderr.getvalue())
        self.assertIn("Question 0: ValueError: Judge reply did not match the checklist IDs", stderr.getvalue())
        self.assertIsNone(report)

    def test_api_error_stops_before_the_next_question(self):
        questions = [{"text": f"Question {i}", "reference_answers": ["Answer"]} for i in range(3)]
        self.report_path.parent.mkdir()
        self.report_path.write_text('{"previous": true}', encoding="utf-8")
        flag = self.report_path.with_suffix(".json.done")
        flag.touch()
        staging = self.report_path.with_suffix(".json.tmp")
        staging.write_text('{"partial":', encoding="utf-8")
        stderr = StringIO()
        with redirect_stderr(stderr):
            report = self.evaluate(
                questions, {i: "Answer" for i in range(3)},
                [completion({"correct": True, "reason": "Matches"}), RuntimeError("HTTP 403: test-secret")],
                status=1,
            )
        self.assertIn("Judge 2/3 (judged: 1, failed: 1)", stderr.getvalue())
        self.assertIn("Question 1: RuntimeError: HTTP 403: [redacted]", stderr.getvalue())
        self.assertNotIn("test-secret", stderr.getvalue())
        self.assertIsNone(report)
        self.assertFalse(flag.exists())
        self.assertFalse(staging.exists())

    def test_rejects_missing_and_empty_answers_before_judging(self):
        questions = [{"text": f"Question {i}", "reference_answers": ["Answer"]} for i in range(3)]
        (self.dataset / "questions.yaml").write_text(json.dumps(questions), encoding="utf-8")
        (self.answers_dir / "0.txt").write_text("Answer", encoding="utf-8")
        (self.answers_dir / "1.txt").write_text(" \n", encoding="utf-8")
        stderr = StringIO()
        with redirect_stderr(stderr), patch("natural_rag_evals.judge_answers.judge_all") as judge:
            self.assertEqual(main([
                "evaluate", "--dataset-path", str(self.dataset),
                "--answers-dir", str(self.answers_dir), "--out", str(self.report_path),
            ]), 1)
        judge.assert_not_called()
        self.assertIn("1/3 non-empty answers", stderr.getvalue())
        self.assertIn("question indices: 1, 2", stderr.getvalue())
        self.assertFalse(self.report_path.exists())

    def test_scores_confirmed_empty_completions_without_calling_the_judge(self):
        rubric = {"checks": {
            "fact": {"check": "States the fact", "score": 2},
            "error": {"check": "Contains an incorrect statement", "score": -1},
            "extra": {"check": "Gives extra context", "score": 0},
        }}
        questions = [
            {"text": "Question with an answer", "eval_rules": rubric},
            {"text": "Question with an empty rubric answer", "eval_rules": rubric},
            {"text": "Question with an empty reference answer", "reference_answers": ["Answer"]},
        ]
        (self.answers_dir / "1.json").write_text(
            json.dumps({"answer": "", "extra": {"empty_completion": "length"}}), encoding="utf-8",
        )
        (self.answers_dir / "2.debug.json").write_text(
            json.dumps({"empty_completion": "stop"}), encoding="utf-8",
        )
        report = self.evaluate(
            questions, {0: "The fact", 1: "", 2: ""},
            [completion({"checks": {"fact": check(True), "error": check(False), "extra": check(False)}})],
        )
        summary = report["summary"]
        self.assertEqual((summary["n_judged"], summary["n_empty_answers"]), (1, 2))
        self.assertEqual((summary["rubric_score_ratio"], summary["judge_accuracy"]), (0.5, 0.0))
        _, empty_rubric, empty_reference = report["rows"]
        self.assertEqual(empty_rubric["status"], "empty_answer")
        self.assertEqual(empty_rubric["empty_answer_reason"], "length")
        self.assertEqual(empty_rubric["actual_score"], 0)
        self.assertEqual(
            {key: value["decision"] for key, value in empty_rubric["checks"].items()},
            {"fact": False, "error": False, "extra": False},
        )
        self.assertEqual(empty_reference["status"], "empty_answer")
        self.assertFalse(empty_reference["judge_correct"])
