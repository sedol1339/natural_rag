from contextlib import contextmanager, redirect_stderr, redirect_stdout
from hashlib import sha256
from http.client import HTTPConnection
from io import StringIO
import json
import os
from pathlib import Path
import runpy
from shutil import copytree
from socket import SHUT_WR
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from natural_rag_evals.__main__ import main
from natural_rag_evals.rest_api_rag.client import EngineAPIError, EngineClient, EngineHTTPError, EngineTransportError
from natural_rag_evals.rest_api_rag.server import APIError, RequestHandler

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "demo"


class DemoAPITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        demo = runpy.run_path(str(ROOT / "engines/demo/serve.py"))
        cls.server_class = demo["DemoServer"]
        cls.handler_class = RequestHandler
        cls.api_error_class = APIError
        cls.max_request_bytes = cls.server_class.max_request_bytes
        # The YAML fixture uses the JSON subset so the HTTP test needs only stdlib.
        corpus = json.loads((FIXTURE / "corpus_info.yaml").read_text(encoding="utf-8"))
        cls.questions = json.loads((FIXTURE / "questions.yaml").read_text(encoding="utf-8"))
        cls.documents = [
            {
                "id": doc["id"],
                "title": doc.get("title"),
                "text": (FIXTURE / "docs" / f"{doc['id']}.txt").read_text(encoding="utf-8"),
                "metadata": doc.get("metadata", {}),
            }
            for doc in corpus
        ]

    @contextmanager
    def server(self, index_dir, handler_class=None):
        with self.server_class(("127.0.0.1", 0), index_dir) as server:
            if handler_class is not None:
                server.RequestHandlerClass = handler_class
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                yield server.server_port
            finally:
                server.shutdown()
                thread.join()

    def request(self, port, method, path, body=None, *, status=200, declared_length=None):
        connection = HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            payload = None if body is None else json.dumps(body).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if declared_length is not None:
                headers["Content-Length"] = str(declared_length)
            connection.request(method, path, payload, headers)
            if declared_length is not None:
                connection.sock.shutdown(SHUT_WR)
            response = connection.getresponse()
            data = json.loads(response.read())
            self.assertEqual(response.status, status, data)
            self.assertEqual(response.getheader("Content-Type"), "application/json")
            return data
        finally:
            connection.close()

    def cli(self, command, port, dataset, output, *options, status=0):
        argv = [
            command, "--dataset-path", str(dataset),
            *options,
        ]
        if command in {"infer", "evaluate"}:
            argv.extend(["--answers-dir", str(output)])
        if port is not None:
            argv.extend(["--url", f"http://127.0.0.1:{port}"])
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            actual = main(argv)
        self.assertEqual(actual, status, stderr.getvalue())
        return stdout.getvalue() if status == 0 else stderr.getvalue()

    def test_readme_example(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "demo run"
            with self.server(root / "index") as port:
                env = dict(os.environ, DEMO_URL=f"http://127.0.0.1:{port}", ANSWERS_DIR=str(output))
                env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
                result = subprocess.run(
                    ["bash", "examples/demo.sh"], cwd=ROOT, env=env,
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            answers = output
            self.assertEqual(sorted(path.name for path in answers.glob("*.txt")), ["0.txt", "1.txt"])
            for i, question in enumerate(self.questions):
                self.assertEqual((answers / f"{i}.txt").read_text(encoding="utf-8"),
                                 question["reference_answers"][0])

    def test_build_restart_and_answer(self):
        with TemporaryDirectory() as directory:
            index_dir = Path(directory)
            with self.server(index_dir) as port:
                client = EngineClient(f"http://127.0.0.1:{port}")
                self.assertEqual(
                    client.wait_for_health(),
                    {"engine": "demo", "state": "empty"},
                )
                built = client.build(self.documents, {})
                self.assertEqual(built["count"], 2)
                self.assertTrue((index_dir / ".done").is_file())
                self.assertGreater(built["index_seconds"], 0)
                ready = self.request(port, "GET", "/v1/health")
                self.assertEqual(ready["state"], "ready")
                self.assertEqual(ready["index_id"], built["index_id"])
                self.assertEqual(ready["params"], {})
                self.assertTrue(ready["engine_version"])
                canonical = json.dumps(self.documents, sort_keys=True, separators=(",", ":"))
                self.assertEqual(ready["corpus_fingerprint"], sha256(canonical.encode()).hexdigest())
            index_path = index_dir / "index.json"
            original = index_path.read_bytes()
            stored = json.loads(original)
            self.assertEqual(stored["documents"], self.documents)
            with self.server(index_dir) as port:
                client = EngineClient(f"http://127.0.0.1:{port}")
                self.assertEqual(self.request(port, "GET", "/v1/health"), ready)
                answer_request = {"index_id": built["index_id"], "params": {}}
                sample_question = self.questions[0]["text"]
                cases = [
                    ({"index_id": "foreign"}, 409, "index_id"),
                    ({"params": {"bogus_answer": True}}, 400, "bogus_answer"),
                ]
                for overrides, status, message in cases:
                    with self.subTest(message=message):
                        request = {**answer_request, "question": sample_question, **overrides}
                        error = self.request(port, "POST", "/v1/answer", request, status=status)
                        self.assertIn(message, error["error"])
                for question in self.questions:
                    response = client.answer(built["index_id"], question["text"], {})
                    self.assertEqual(response, {"answer": question["reference_answers"][0]})
                self.assertEqual(self.request(port, "GET", "/v1/health"), ready)
            self.assertEqual(index_path.read_bytes(), original)

            manifest = stored["manifest"]
            cases = [
                ({**stored, "manifest": {**manifest, "engine_version": "0"}}, "engine version"),
                ({**stored, "manifest": {**manifest, "params": {"bogus_index": True}}}, "bogus_index"),
                ({**stored, "documents": self.documents[::-1]}, "fingerprint mismatch"),
            ]
            for invalid_index, message in cases:
                with self.subTest(message=message):
                    contents = json.dumps(invalid_index).encode("utf-8")
                    index_path.write_bytes(contents)
                    with self.assertRaisesRegex(ValueError, message):
                        self.server_class(("127.0.0.1", 0), index_dir).server_close()
                    self.assertEqual(index_path.read_bytes(), contents)

    def test_agent_description_is_used_after_restart(self):
        description = "You answer questions about the observatory."
        with TemporaryDirectory() as directory:
            index_dir = Path(directory)
            with self.server(index_dir) as port:
                client = EngineClient(f"http://127.0.0.1:{port}")
                built = client.build(self.documents, {}, agent_description=description)
                self.assertNotIn("agent_description", client.health())
            stored = json.loads((index_dir / "index.json").read_bytes())
            self.assertEqual(stored["manifest"]["agent_description"], description)
            with self.server(index_dir) as port:
                client = EngineClient(f"http://127.0.0.1:{port}")
                response = client.answer(built["index_id"], "When does it open?", {"debug": True})
                self.assertEqual(response["answer"], self.questions[0]["reference_answers"][0])
                self.assertEqual(response["debug"]["document_ids"], ["observatory"])
                response = client.answer(built["index_id"], self.questions[1]["text"], {})
                self.assertEqual(response["answer"], self.questions[1]["reference_answers"][0])

    def test_invalid_build_leaves_index_empty(self):
        index_request = {"documents": self.documents, "params": {}}
        incomplete_length = len(json.dumps(index_request).encode("utf-8")) + 1
        no_text = {key: value for key, value in self.documents[0].items() if key != "text"}
        cases = [
            ({**index_request, "params": {"bogus_index": True}}, None, 400, "bogus_index"),
            ({**index_request, "documents": [no_text]}, None, 400, "observatory has no text"),
            (None, self.max_request_bytes + 1, 413, "request exceeds"),
            (index_request, incomplete_length, 400, "incomplete request body"),
        ]
        with TemporaryDirectory() as directory:
            index_dir = Path(directory)
            with self.server(index_dir) as port:
                for request, length, status, message in cases:
                    with self.subTest(message=message):
                        error = self.request(
                            port, "POST", "/v1/index", request, status=status, declared_length=length
                        )
                        self.assertIn(message, error["error"])
                        self.assertEqual(
                            self.request(port, "GET", "/v1/health"),
                            {"engine": "demo", "state": "empty"},
                        )
                        self.assertEqual(list(index_dir.iterdir()), [])

    def test_index_replaces_partial_and_completed_outputs(self):
        with TemporaryDirectory() as directory:
            index_dir = Path(directory)
            staging_path = index_dir / "index.json.tmp"
            staging_path.write_bytes(b'{"manifest":')
            leftovers = index_dir / "partial" / "nested"
            leftovers.mkdir(parents=True)
            with self.server(index_dir) as port:
                client = EngineClient(f"http://127.0.0.1:{port}")
                self.assertEqual(client.health()["state"], "empty")
                first = client.build(self.documents, {})
                self.assertEqual({p.name for p in index_dir.iterdir()}, {"index.json", ".done"})
                with patch.dict(self.server_class.build.__globals__, {
                    "write_staging_json": unittest.mock.Mock(side_effect=OSError("injected write failure")),
                }), self.assertLogs(level="ERROR"):
                    with self.assertRaises(EngineHTTPError):
                        client.build(self.documents, {})
                self.assertEqual(client.health()["state"], "empty")
                self.assertFalse((index_dir / ".done").exists())
                self.assertFalse((index_dir / "index.json").exists())
                second = client.build(self.documents, {})
                self.assertNotEqual(first["index_id"], second["index_id"])
                self.assertEqual(client.health()["index_id"], second["index_id"])
                self.assertTrue((index_dir / ".done").is_file())

    def test_wait_for_health_times_out(self):
        client = EngineClient("http://127.0.0.1:8080")
        unavailable = EngineHTTPError(503, "starting")
        with patch.object(client, "health", side_effect=unavailable) as health:
            with self.assertRaisesRegex(EngineAPIError, r"unavailable.*HTTP 503"):
                client.wait_for_health(startup_timeout=0.02)
        health.assert_called()
        self.assertLessEqual(health.call_args.kwargs["timeout"], 0.02)

    def test_answer_timeout_is_reported_without_changing_health_timeout(self):
        client = EngineClient("http://127.0.0.1:8080", request_timeout=5, answer_timeout=90)
        with patch.object(client, "connection_type") as connect:
            connection = connect.return_value
            connection.getresponse.side_effect = TimeoutError
            with self.assertRaisesRegex(EngineTransportError, r"POST /v1/answer: timed out after 90 s"):
                client.answer("index-id", "A question", {})
        self.assertEqual([call.kwargs["timeout"] for call in connect.call_args_list], [90, 5])

    def test_index_timeout_can_be_disabled(self):
        client = EngineClient("http://127.0.0.1:8080", index_timeout=0)
        with patch.object(client, "_post", return_value={"index_id": "index", "count": 0}) as post:
            self.assertEqual(client.build([], {}), {"index_id": "index", "count": 0})
        self.assertIsNone(post.call_args.args[2])

    def test_client_checks_health_after_lost_index_response(self):
        health_checks = []
        index_responses = []

        class InterruptedHandler(self.handler_class):
            def do_GET(handler):
                health_checks.append(handler.path)
                if len(health_checks) == 1:
                    handler.respond(503, {"error": "starting"})
                else:
                    super().do_GET()

            def respond(handler, status, response):
                if handler.path == "/v1/index":
                    index_responses.append(status)
                    return
                super().respond(status, response)

        with TemporaryDirectory() as directory:
            with self.server(Path(directory), InterruptedHandler) as port:
                client = EngineClient(f"http://127.0.0.1:{port}")
                self.assertEqual(client.wait_for_health(startup_timeout=2)["state"], "empty")
                with self.assertRaisesRegex(
                    EngineTransportError, r"outcome is unknown.*engine state: ready, index_id:"
                ):
                    client.build(self.documents, {})
        self.assertEqual(index_responses, [200])
        self.assertEqual(health_checks, ["/v1/health"] * 3)

    def test_question_params_override_debug_and_rerun_replaces_sidecars(self):
        answer_requests = []
        engine_answer = self.server_class.answer

        def answer(server, request):
            answer_requests.append(request)
            return engine_answer(server, request)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "results"
            index_params = root / "index.json"
            index_params.write_text("{}", encoding="utf-8")
            question_params = root / "questions.json"
            question_params.write_text('{"0": {"debug": true}}', encoding="utf-8")
            with self.server(root / "index") as port:
                built = json.loads(self.cli(
                    "index", port, FIXTURE, output, "--params-file", str(index_params),
                ))
                with patch.object(self.server_class, "answer", answer):
                    self.cli(
                        "infer", port, FIXTURE, output,
                        "--params", '{"debug": false}',
                        "--question-params", str(question_params),
                    )
                answers = output
                debug = json.loads((answers / "0.debug.json").read_text(encoding="utf-8"))
                self.assertEqual(debug["fragments"], [self.documents[0]["text"]])
                self.assertEqual(debug["document_ids"], [self.questions[0]["relevant"][0]["doc_id"]])
                self.assertGreaterEqual(debug["answer_seconds"], 0)
                self.assertFalse((answers / "1.debug.json").exists())
                self.assertEqual(answer_requests, [
                    {
                        "index_id": built["index_id"],
                        "question": question["text"],
                        "params": {"debug": index == 0},
                    }
                    for index, question in enumerate(self.questions)
                ])
                self.assertTrue(all("reference_answers" not in request for request in answer_requests))
                self.cli("infer", port, FIXTURE, output, "--params", '{"debug": false}')
                self.assertFalse((answers / "0.debug.json").exists())
                self.assertTrue((answers / ".done").is_file())

    def test_infer_restarts_after_an_answer_failure(self):
        answer_requests = []
        engine_answer = self.server_class.answer
        api_error = self.api_error_class

        def answer(server, request):
            answer_requests.append(request)
            if len(answer_requests) == 2:
                raise api_error(500, "injected answer failure")
            return {**engine_answer(server, request), "context": ["retrieved text"]}

        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = copytree(FIXTURE, root / "dataset")
            base = root / "results"
            output = answers = base / "answers"
            with self.server(root / "index") as port:
                built = json.loads(self.cli("index", port, dataset, output))
                error = self.cli("infer", port, dataset, output, "--limit-docs", "1", status=1)
                self.assertIn("corpus fingerprint", error)
                self.assertFalse(output.exists())
                error = self.cli(
                    "infer", port, dataset, root / "bad-params",
                    "--params", '{"unknown_option": true}', status=1,
                )
                self.assertIn("HTTP 400: unknown answer parameter: unknown_option", error)

                with patch.object(self.server_class, "answer", answer):
                    error = self.cli("infer", port, dataset, output, status=1)
                    self.assertIn("Question 1: HTTP 500: injected answer failure", error)
                    self.assertEqual(
                        (answers / "0.txt").read_text(encoding="utf-8"),
                        self.questions[0]["reference_answers"][0],
                    )
                    self.assertEqual(
                        json.loads((answers / "0.context.json").read_text(encoding="utf-8")),
                        {"context": ["retrieved text"]},
                    )
                    self.assertFalse((answers / "1.txt").exists())
                    self.assertFalse((answers / ".done").exists())
                    (answers / "99.txt").write_text("stale", encoding="utf-8")
                    summary = self.cli("infer", port, dataset, output)
                    self.assertIn("2 answers", summary)
                    self.assertFalse((answers / "99.txt").exists())
                    self.assertTrue((answers / ".done").is_file())
                    self.assertEqual(
                        (answers / "1.txt").read_text(encoding="utf-8"),
                        self.questions[1]["reference_answers"][0],
                    )
                self.assertEqual(answer_requests, [
                    {"index_id": built["index_id"], "question": self.questions[i]["text"], "params": {}}
                    for i in [0, 1, 0, 1]
                ])
            with self.server(root / "replacement") as port:
                replacement = json.loads(self.cli("index", port, dataset, output))
                self.cli("infer", port, dataset, output)
                manifest = json.loads((answers / "run.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["index_id"], replacement["index_id"])

            async def judge_correct(rows, *_):
                for row in rows:
                    self.assertEqual(row["method"], "reference")
                    self.assertEqual(row["references"], [row["answer"]])
                    row.update(status="judged", judge_correct=True, judge_reason="Matches the reference")

            report_path = root / "metrics" / "scores.json"
            with patch("natural_rag_evals.judge_answers.judge_all", side_effect=judge_correct) as judge:
                self.cli("evaluate", None, dataset, output, "--out", str(report_path))
                judge.assert_awaited_once()
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report_path.with_suffix(".json.done").is_file())
            self.assertEqual(report["summary"]["n_answers"], 2)
            self.assertEqual(report["summary"]["n_missing"], 0)
            self.assertEqual(report["summary"]["n_judged"], 2)
            self.assertEqual(report["summary"]["judge_accuracy"], 1.0)
            self.assertEqual([row["q_idx"] for row in report["rows"]], [0, 1])
