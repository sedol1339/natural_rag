import gzip
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import urlsplit

import httpx

from natural_rag.datasets.data import RAGAnswerAndEvalsWithTrimmedAnswer
from natural_rag.datasets.dataset import RAGDataset
from natural_rag import QUESTION_INDEX_HEADER
from natural_rag.__main__ import main
from natural_rag.serve_models.__main__ import Proxy
from natural_rag.load_results import load_eval_results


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

    def evaluate(self, questions, answers, replies, status=0, *, base_url="https://api.openai.com/v1", extra_args=()):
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
        judge = client.return_value.__aenter__.return_value
        judge.with_options = MagicMock(return_value=judge)
        judge.base_url = SimpleNamespace(host=urlsplit(base_url).hostname)
        judge.chat.completions.create = create
        fake_openai = SimpleNamespace(AsyncOpenAI=client, OpenAIError=RuntimeError, APIConnectionError=ConnectionError)
        stdout, stderr = StringIO(), StringIO()
        with (
            redirect_stdout(stdout), redirect_stderr(stderr),
            patch.dict("sys.modules", {"openai": fake_openai}),
        ):
            self.assertEqual(main([
                "evaluate", "--dataset-path", str(self.dataset), "--answers-dir", str(self.answers_dir),
                "--out", str(self.evals_dir),
                *(() if "--judge-preset" in extra_args else ("--judge-model", "test-judge")),
                "--concurrency", "1", "--api-key", "test-secret", "--base-url", base_url, *extra_args,
            ]), status, stderr.getvalue())
        if replies:
            self.assertEqual(client.call_args.kwargs["max_retries"], 0)
        else:
            client.assert_not_called()
        self.assertEqual(create.await_count, len(replies))
        return stderr.getvalue()

    def test_saves_evaluated_answer_and_verdict_for_each_question(self):
        second = question(2)
        second["eval_rules"] = {"rubrics": {"criterion-2": RUBRIC["rubrics"]["penalty"]}}
        verdicts = [VERDICT, {"rubrics": {"criterion-2": rubric(False)}}]
        expected = iter(verdicts)

        def reply(**request):
            system, user = request["messages"]
            self.assertEqual(system["role"], "system")
            self.assertIn("# Example", system["content"])
            self.assertNotIn("{agent_description}", system["content"])
            self.assertIn("(no assistant policy were provided)", system["content"])
            self.assertNotIn("Your current question to evaluate", system["content"])
            self.assertEqual(user["role"], "user")
            prompt = user["content"]
            self.assertTrue(prompt.startswith("Your current question to evaluate:"))
            self.assertIn("Background", prompt)
            self.assertIn("Mentions an error", prompt)
            self.assertEqual(request["extra_body"], {"provider": {"require_parameters": True}})
            response_format = request["response_format"]
            self.assertEqual(response_format["type"], "json_schema")
            self.assertIs(response_format["json_schema"]["strict"], True)
            schema = response_format["json_schema"]["schema"]
            self.assertEqual(schema["required"], ["rubrics"])
            rubrics = schema["properties"]["rubrics"]
            verdict = next(expected)
            self.assertEqual(rubrics["properties"].keys(), verdict["rubrics"].keys())
            self.assertCountEqual(rubrics["required"], verdict["rubrics"])
            for object_schema in (schema, rubrics, schema["$defs"]["RubricEvaluated"]):
                self.assertIs(object_schema["additionalProperties"], False)
            return completion(verdict)

        answers = {0: {"answer": "я" * 1201}, 2: {"answer": "Second answer"}}
        stderr = self.evaluate([question(0), {"text": "No rubric"}, second], answers, [reply, reply],
                               base_url="https://openrouter.ai/api/v1")
        self.assertEqual(stderr.splitlines(), [
            "Judge 0/2 (judged: 0, failed: 0)",
            "Judge 1/2 (judged: 1, failed: 0)",
            "Judge 2/2 (judged: 2, failed: 0)",
        ])
        self.assertEqual({path.name for path in self.evals_dir.iterdir()}, {"0.json", "2.json", ".done"})
        for index, verdict in zip((0, 2), verdicts, strict=True):
            saved = json.loads((self.evals_dir / f"{index}.json").read_text())
            self.assertEqual(saved["answer"], answers[index]["answer"])
            self.assertEqual(saved["rubric_evals"], verdict)

    def test_agent_description_in_judge_system_prompt(self):
        description = "Answer in {language}.\nUse the wiki."
        (self.dataset / "agent_description.txt").write_text(description, encoding="utf-8")
        for trimmed in (False, True):
            if trimmed:
                (self.dataset / "eval_class.txt").write_text(
                    RAGAnswerAndEvalsWithTrimmedAnswer.__name__, encoding="utf-8",
                )
            for skip in (False, True):
                with self.subTest(trimmed=trimmed, skip=skip):
                    def reply(**request):
                        system, user = request["messages"]
                        fallback = "(no assistant policy were provided)"
                        self.assertEqual(system["content"].count(description), int(not skip))
                        self.assertEqual(system["content"].count(fallback), int(skip))
                        policy = fallback if skip else description
                        self.assertIn(f"{policy}\n\n# Your goal as a judge", system["content"])
                        self.assertNotIn("{agent_description}", system["content"])
                        self.assertNotIn(description, user["content"])
                        return completion(VERDICT)

                    self.evaluate([question(0)], {0: {"answer": "Answer"}}, [reply],
                                  extra_args=("--no-agent-description",) if skip else ())

    def test_judge_presets_keep_independent_verdicts(self):
        (self.dataset / "eval_class.txt").write_text("RAGAnswerAndEvalsWithTrimmedAnswer")
        answer = "x" * 1200 + "tail"
        for name, model in (("haiku_5_5_no_trim", "anthropic/claude-haiku-5.5"),
                            ("astra_6_3", "openai/gpt-6.3-astra")):
            def reply(**request):
                self.assertEqual(request["model"], model)
                if name == "haiku_5_5_no_trim":
                    self.assertEqual(request["reasoning_effort"], "medium")
                else:
                    self.assertNotIn("reasoning_effort", request)
                return completion(VERDICT)

            self.evaluate([question(0)], {0: {"answer": answer}}, [reply],
                          extra_args=("--judge-preset", name))
        for name in ("haiku_5_5_no_trim", "astra_6_3"):
            directory = self.evals_dir / name
            self.assertTrue((directory / ".done").is_file())
            saved = json.loads((directory / "0.json").read_text())
            self.assertEqual(saved["answer"].endswith("tail"), name == "haiku_5_5_no_trim")
        self.assertFalse((self.evals_dir / ".done").exists())

    def test_eval_class_overrides_dataset_for_one_run(self):
        config = self.dataset / "eval_class.txt"
        config.write_text(RAGAnswerAndEvalsWithTrimmedAnswer.__name__, encoding="utf-8")
        answer = "x" * 1200 + "Include this tail"

        def reply(**request):
            self.assertIn(f"System answer: {answer}\n\nRubrics:", request["messages"][1]["content"])
            return completion(VERDICT)

        self.evaluate([question(0)], {0: {"answer": answer}}, [reply],
                      extra_args=("--eval-class", "RAGAnswerAndEvals"))
        dataset = RAGDataset.load_from_dir(self.dataset, load_texts=False)
        self.assertIs(dataset.eval_class, RAGAnswerAndEvalsWithTrimmedAnswer)
        results = load_eval_results(self.evals_dir, self.answers_dir, dataset)
        self.assertEqual(results[0].answer, answer)

    def test_dataset_can_select_trimmed_answer_evaluation(self):
        class_name = RAGAnswerAndEvalsWithTrimmedAnswer.__name__
        (self.dataset / "eval_class.txt").write_text(class_name + "\n", encoding="utf-8")
        prefix = "я" * 1200
        long_answer = prefix + "Remove this tail"
        trimmed = prefix + "... (The answer was trimmed. Treat this excerpt as the full answer.)"
        expected = iter([prefix, trimmed])

        def reply(**request):
            prompt = request["messages"][1]["content"]
            answer = prompt.split("System answer: ", 1)[1].split("\n\nRubrics: ", 1)[0]
            self.assertEqual(answer, next(expected))
            return completion(VERDICT)

        self.evaluate([question(0), question(1)], {
            0: {"answer": prefix}, 1: {"answer": long_answer},
        }, [reply, reply])
        self.assertEqual(json.loads((self.answers_dir / "1.json").read_text())["answer"], long_answer)
        dataset = RAGDataset.load_from_dir(self.dataset, load_texts=False)
        results = load_eval_results(self.evals_dir, self.answers_dir, dataset)
        self.assertIsInstance(results[1], RAGAnswerAndEvalsWithTrimmedAnswer)
        self.assertEqual(results[1].answer, trimmed)
        self.assertEqual(results[1].rubric_evals.model_dump(), VERDICT)

        copy_dir = self.dataset.with_name("dataset_copy")
        dataset.dump_to_dir(copy_dir)
        self.assertIs(RAGDataset.load_from_dir(copy_dir).eval_class, RAGAnswerAndEvalsWithTrimmedAnswer)

    @unittest.skipUnless(find_spec("openai"), "requires the judge extra")
    def test_proxy_logs_parallel_judge_requests_by_original_question_number(self):
        (self.dataset / "questions.yaml").write_text(json.dumps([
            question(0), {"text": "No rubric"}, question(2),
        ]))
        for index in (0, 2):
            (self.answers_dir / f"{index}.json").write_text(json.dumps({"answer": f"Answer {index}"}))
        requests = self.evals_dir.with_name("requests")
        for stage in ("infer", "evaluate"):
            (requests / stage).mkdir(parents=True)
            (requests / stage / "old.json.gz").touch()
        env = {
            "LLM_PROXY_ROOT": "", "LLM_PROXY_PORT": "0", "LLM_PROXY_CACHE_PATH": "",
            "OPENROUTER_KEY": "", "OPENROUTER_PROXY": "",
            "HTTP_PROXY": "http://127.0.0.1:1", "ALL_PROXY": "http://127.0.0.1:1", "NO_PROXY": "",
        }

        for name in ("haiku_5_5", "astra_6_3"):
            folder = requests / "evaluate" / name
            folder.mkdir()
            (folder / "old.json.gz").touch()
        upstream_bodies = []

        def respond(request):
            self.assertEqual(str(request.url), "https://openrouter.ai/api/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer upstream")
            self.assertNotIn(QUESTION_INDEX_HEADER, request.headers)
            upstream_bodies.append(json.loads(request.content))
            return httpx.Response(200, json={
                "choices": [{"message": {"content": json.dumps(VERDICT)}}],
                "usage": {"total_tokens": 123},
            })

        with patch.dict("os.environ", env), Proxy() as proxy:
            upstream_proxy = "http://127.0.0.1:17890"
            proxy.clients["openrouter", upstream_proxy] = httpx.Client(transport=httpx.MockTransport(respond))
            server = Thread(target=proxy.serve_forever)
            server.start()
            try:
                url = f"http://127.0.0.1:{proxy.server_port}"
                with httpx.Client(base_url=url, trust_env=False,
                                  headers={"Authorization": "Bearer " + proxy.token}) as client:
                    self.assertEqual(client.get("/admin/health").status_code, 200)
                    response = client.post("/admin/logging/root", json={"root": str(requests)})
                    self.assertEqual(response.json(), {"root": str(requests)})
                    response = client.post("/admin/models", json={
                        "model": "anthropic/claude-haiku-5.5", "backend": "openrouter",
                        "api_key": "upstream", "proxy": upstream_proxy,
                    })
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(client.get("/v1/models").json()["data"][0]["id"], "anthropic/claude-haiku-5.5")
                    for options in (
                        {},
                        {"response_format": {"type": "json_object"}},
                        {"response_format": {"type": "json_schema", "json_schema": {"strict": False}}},
                        {"response_format": {"type": "json_schema", "json_schema": {"strict": True}},
                         "provider": {"require_parameters": False}},
                    ):
                        body = {"model": "anthropic/claude-haiku-5.5", **options}
                        self.assertEqual(client.post("/v1/chat/completions", json=body).status_code, 200)
                        self.assertEqual(upstream_bodies[-1], body)
                    response = client.post("/admin/logging", json={
                        "directory": "custom/{header:X-Run}/{header:X-Item}/raw",
                    })
                    self.assertEqual(response.status_code, 200)
                    for item in ("item-2", "../outside"):
                        response = client.post("/v1/chat/completions", json={"model": "unknown"}, headers={
                            "X-Run": "run_1", "X-Item": item,
                        })
                        self.assertEqual(response.status_code, 400)
                    self.assertEqual(client.post("/admin/logging", json={"directory": None}).status_code, 200)
                self.assertTrue((requests / "evaluate" / "old.json.gz").exists())
                from openai import AsyncOpenAI

                with (
                    patch.dict("os.environ", {"LLM_PROXY_URL": url, "LLM_PROXY_ROOT": str(requests),
                                              "OPENAI_API_KEY": "private-key"}),
                    patch("openai.AsyncOpenAI", wraps=AsyncOpenAI) as sdk,
                ):
                    self.assertEqual(main([
                        "evaluate", "--dataset-path", str(self.dataset), "--answers-dir", str(self.answers_dir),
                        "--out", str(self.evals_dir),
                        "--base-url", url + "/v1",
                        "--concurrency", "2",
                    ]), 0)
                self.assertEqual(sdk.call_args.kwargs["api_key"], "local")
                self.assertIsNone(proxy.recorder.directory)
                self.assertEqual(proxy.recorder.active, 0)
                with httpx.Client(base_url=url, trust_env=False,
                                  headers={"Authorization": "Bearer " + proxy.token}) as client:
                    self.assertEqual(client.post("/admin/models/stop", json={}).status_code, 200)
                    self.assertEqual(client.get("/v1/models").json()["data"], [])
                    next_run = requests.with_name("next_run_requests")
                    response = client.post("/admin/logging/root", json={"root": str(next_run)})
                    self.assertEqual(response.json(), {"root": str(next_run)})
                    self.assertEqual(client.get("/admin/health").status_code, 200)
            finally:
                proxy.shutdown()
                server.join()
                proxy.recorder.pool.shutdown()
                for client in proxy.clients.values():
                    client.close()

        self.assertTrue((self.evals_dir / "haiku_5_5/.done").exists())
        self.assertEqual([body["provider"] for body in upstream_bodies[-2:]], [
            {"require_parameters": True}, {"require_parameters": True},
        ])
        self.assertTrue((requests / "infer" / "old.json.gz").exists())
        self.assertEqual(
            {path.parent.relative_to(requests / "custom").as_posix()
             for path in (requests / "custom").rglob("*.json.gz")},
            {"run_1/item-2/raw", "run_1/raw"},
        )
        self.assertTrue((requests / "evaluate/astra_6_3/old.json.gz").exists())
        self.assertTrue((requests / "evaluate/old.json.gz").exists())
        logs = requests / "evaluate/haiku_5_5"
        self.assertEqual({path.name for path in logs.iterdir()}, {"0", "2"})
        for index in (0, 2):
            files = list((logs / str(index) / "raw").iterdir())
            self.assertEqual(len(files), 1)
            with gzip.open(files[0], "rt") as source:
                record = json.load(source)
            self.assertEqual(files[0].name, f"000001-{record['request_id']}.json.gz")
            body = record["request"]["body"]
            self.assertIn(f"Question {index}", body["messages"][1]["content"])
            self.assertEqual(body["reasoning_effort"], "medium")
            self.assertNotIn("temperature", body)
            self.assertEqual(body["provider"], {"require_parameters": True})
            self.assertEqual(record["response"]["body"]["usage"], {"total_tokens": 123})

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

    def test_retry_only_throttled_question(self):
        exc = RuntimeError("in-flight limit")
        exc.status_code = 402
        exc.body = {"metadata": {"reason": "in_flight_budget_exhausted", "headers": {"Retry-After": "120"}}}
        with patch("natural_rag.judge_answers.asyncio.sleep", new_callable=AsyncMock) as sleep:
            log = self.evaluate([question(0), question(1)], {0: {"answer": "A"}, 1: {"answer": "B"}},
                                [completion(VERDICT), exc, completion(VERDICT)])
        sleep.assert_awaited_once_with(120)
        self.assertIn("Judge question 1: 402, retry 1/5 in 120s", log)
        self.assertIn("judged: 2, failed: 0", log)

    def test_no_retry_for_insufficient_balance(self):
        exc = RuntimeError("insufficient credits")
        exc.status_code = 402
        self.evaluate([question(0)], {0: {"answer": "A"}}, [exc], status=1)

    def test_transient_retries_are_bounded(self):
        exc = RuntimeError("unavailable")
        exc.status_code = 503
        with patch("natural_rag.judge_answers.asyncio.sleep", new_callable=AsyncMock) as sleep:
            self.evaluate([question(0)], {0: {"answer": "A"}}, [exc] * 6, status=1)
        self.assertEqual([call.args[0] for call in sleep.await_args_list], [2, 4, 8, 16, 32])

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
        self.evaluate([question(0), question(1)], {
            0: {"answer": "", "extra": {"empty_completion": "length"}},
            1: {"answer": "", "extra": {"answer_error": {"status": 502, "message": "tool call minimum not reached"}}},
        }, [])
        for i in range(2):
            verdict = json.loads((self.evals_dir / f"{i}.json").read_text())["rubric_evals"]
            self.assertEqual({key: value["decision"] for key, value in verdict["rubrics"].items()},
                             {"reward": False, "penalty": False})
