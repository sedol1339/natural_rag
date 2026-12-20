"""Exercise the shared CLI with HippoRAG and a fixed OpenAI-compatible provider."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from shutil import copytree
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from uuid import uuid4

from natural_rag_evals.rest_api_rag.client import EngineClient, EngineHTTPError


ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "engines/hipporag"
DATASET = ROOT / "tests/fixtures/demo"
AGENT_DESCRIPTION = "You answer questions about visitor attractions. Tickets cost $5."
ANSWERS = {
    "When does the observatory open?": "The observatory opens at dusk.",
    "When does the garden close?": "The garden closes at sunset.",
}
FACTS = {
    "observatory": ["observatory", "opens at", "dusk"],
    "garden": ["garden", "closes at", "sunset"],
}


def model_output(prompt):
    if prompt.startswith("Wikipedia Title:"):
        context, question = prompt.rsplit("\nQuestion: ", 1)
        answer = ANSWERS[question.splitlines()[0]]
        if answer not in context:
            raise ValueError(f"Expected retrieved text in model context: {answer}")
        return f"Thought: The passage supplies the time.\nAnswer: {answer}"
    fact = FACTS["observatory" if "observatory" in prompt.lower() else "garden"]
    if prompt.startswith("[[ ## question ## ]]"):
        question = prompt.splitlines()[1].lower()
        chosen = FACTS["observatory" if "observatory" in question else "garden"]
        return "[[ ## fact_after_filter ## ]]\n" + json.dumps({"fact": [chosen]})
    if prompt.startswith("Convert the paragraph into a JSON dict"):
        return json.dumps({"triples": [fact]})
    if prompt.startswith(("Title:", "The garden")):
        return json.dumps({"named_entities": [fact[0], fact[2]]})
    raise ValueError(f"Unexpected prompt: {prompt[:150]}")


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, request))
        if self.path == "/v1/embeddings":
            if any(len(text.split()) > 8192 for text in request["input"]) and (
                request.get("truncate_prompt_tokens") != -1
                or request.get("truncation_side") != "right"
            ):
                self.send_error(400, "Embedding input exceeds the context limit")
                return
            vectors = [
                [1.0, 0.1, 0.1] if any(word in text.lower() for word in ("observatory", "dusk"))
                else [0.1, 1.0, 0.1]
                for text in request["input"]
            ]
            result = {"object": "list", "model": request["model"], "data": [{"index": i, "embedding": vector} for i, vector in enumerate(vectors)]}
        elif self.path == "/v1/chat/completions":
            try:
                output = model_output(request["messages"][-1]["content"])
            except (KeyError, ValueError) as exc:
                self.server.errors.append(str(exc))
                self.send_error(400, str(exc))
                return
            result = {
                "id": "fixture", "object": "chat.completion", "created": 0, "model": request["model"],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": output,
                }}],
            }
        else:
            self.send_error(404)
            return
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def provider():
    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        server.calls = []
        server.errors = []
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def run(command, env, cwd):
    result = subprocess.run(command, env=env, cwd=cwd, text=True, capture_output=True, timeout=90)
    if result.returncode:
        raise AssertionError(f"{command} exited {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result


def server_command(index, port, extra_args):
    image = os.environ.get("NATURAL_RAG_HIPPORAG_IMAGE")
    if not image:
        python = os.environ.get("NATURAL_RAG_HIPPORAG_PYTHON", str(ENGINE / ".venv/bin/python"))
        return [python, str(ENGINE / "serve.py"), "--index-dir", str(index), "--port", str(port), *extra_args], None
    name = f"hipporag-test-{uuid4().hex[:12]}"
    variables = ("OPENAI_BASE_URL", "EMBED_BASE_URL", "OPENAI_API_KEY", "LLM_MODEL", "EMBED_MODEL")
    env_args = [arg for variable in variables for arg in ("--env", variable)]
    security_options = subprocess.check_output(
        ["docker", "info", "--format", "{{json .SecurityOptions}}"], text=True, timeout=15,
    )
    # Container root maps to the calling user on a rootless daemon.
    user_args = [] if "name=rootless" in security_options else ["--user", f"{os.getuid()}:{os.getgid()}"]
    return [
        "docker", "run", "--rm", "--name", name, "--network", "host", *user_args,
        "--mount", f"type=bind,src={index},dst=/index", *env_args, image,
        "--host", "127.0.0.1", "--port", str(port), *extra_args,
    ], name


@contextmanager
def api_server(index, env, cwd, extra_args=()):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command, container = server_command(index, port, extra_args)
    url = f"http://127.0.0.1:{port}"
    with TemporaryDirectory() as logs:
        log = Path(logs) / "server.log"
        with log.open("w") as output:
            process = subprocess.Popen(command, env=env, cwd=cwd, stdout=output, stderr=output)
            try:
                client = EngineClient(url)
                client.wait_for_health(startup_timeout=30)
                yield client, url
            except Exception:
                print(log.read_text(encoding="utf-8"), file=sys.stderr)
                raise
            finally:
                if process.poll() is None:
                    if container:
                        run(["docker", "stop", container], env, cwd)
                    else:
                        process.terminate()
                process.wait(timeout=20)
        if process.returncode:
            raise AssertionError(log.read_text(encoding="utf-8"))


class HippoRAGAPITest(unittest.TestCase):
    def test_build_reopen_infer_and_evaluate(self):
        self.check_build_reopen_infer()

    def test_long_document_with_vllm_embedding_truncation(self):
        self.check_build_reopen_infer(truncation=True)

    def check_build_reopen_infer(self, truncation=False):
        with TemporaryDirectory(prefix="hipporag-api-") as directory, provider() as stub:
            cwd = Path(directory)
            dataset = copytree(DATASET, cwd / DATASET.name)
            extra_args = ("--vllm-embedding-truncation", "--qa-prompt-tokens", "4000") if truncation else ()
            if truncation:
                path = dataset / "docs" / "observatory.txt"
                path.write_text(path.read_text() + " word" * 8200 + " Long document end.", encoding="utf-8")
            (dataset / "agent_description.txt").write_text(AGENT_DESCRIPTION + "\n", encoding="utf-8")
            endpoint = f"http://127.0.0.1:{stub.server_port}/v1"
            env = {
                **os.environ,
                "PYTHONPATH": str(ROOT),
                "OPENAI_BASE_URL": endpoint,
                "EMBED_BASE_URL": endpoint,
                "OPENAI_API_KEY": "fixture",
                "LLM_MODEL": "fixed-llm",
                "EMBED_MODEL": "text-embedding-fixture",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
            run_dir = cwd / "run" / DATASET.name
            index = run_dir / "index"
            index.mkdir(parents=True)
            cli = [sys.executable, "-m", "natural_rag_evals"]
            data = ["--dataset-path", str(dataset)]
            answers_dir = run_dir / "answers"
            with api_server(index, env, cwd, extra_args) as (client, url):
                self.assertEqual(client.health(), {"engine": "hipporag", "state": "empty"})
                with self.assertRaisesRegex(EngineHTTPError, "unknown index parameter: bogus"):
                    client.build([], {"bogus": 1})
                run([*cli, "index", *data, "--url", url], env, cwd)
                ready = client.health()
                self.assertEqual(ready["state"], "ready")
            manifest = (index / "manifest.json").read_bytes()
            stored = json.loads(manifest)
            self.assertEqual(stored["document_ids"], ["observatory", "garden"])
            self.assertEqual(stored["agent_description"], AGENT_DESCRIPTION)
            self.assertTrue(stub.calls)
            for path, request in stub.calls:
                if path == "/v1/chat/completions":
                    self.assertNotIn(AGENT_DESCRIPTION, json.dumps(request["messages"]))
                elif path == "/v1/embeddings":
                    self.check_embedding_options(request, truncation)
            if truncation:
                self.assertTrue(any(
                    len(text.split()) > 8192
                    for path, request in stub.calls if path == "/v1/embeddings"
                    for text in request["input"]
                ))
            stub.calls.clear()

            with api_server(index, env, cwd, extra_args) as (client, url):
                self.assertEqual(client.health(), ready)
                with self.assertRaisesRegex(EngineHTTPError, "unknown answer parameter: bogus"):
                    client.answer(ready["index_id"], next(iter(ANSWERS)), {"bogus": True})
                with self.assertRaisesRegex(EngineHTTPError, "index_id"):
                    client.answer("foreign-index", next(iter(ANSWERS)), {})
                with self.assertRaisesRegex(EngineHTTPError, "documents must be a non-empty array"):
                    client.build([], {})
                self.assertEqual(stub.calls, [])
                question, expected = next(iter(ANSWERS.items()))
                response = client.answer(ready["index_id"], question, {"debug": True})
                self.assertEqual(response["answer"], expected)
                self.assertTrue(any(expected in fragment for fragment in response["extra"]["fragments"]))
                if truncation:
                    self.assertTrue(any("Long document end." in fragment for fragment in response["extra"]["fragments"]))
                self.assertEqual(len(response["extra"]["scores"]), len(response["extra"]["fragments"]))
                self.assertGreaterEqual(response["extra"]["answer_seconds"], 0)
                run([*cli, "infer", *data, "--answers-dir", str(answers_dir), "--url", url], env, cwd)
            self.assertEqual(stub.errors, [])
            for path, request in stub.calls:
                if path == "/v1/embeddings":
                    self.check_embedding_options(request, truncation)
            prompts = [
                request["messages"] for path, request in stub.calls if path == "/v1/chat/completions"
            ]
            qa_prompts = [messages for messages in prompts if messages[-1]["content"].startswith("Wikipedia Title:")]
            # The first question was answered directly and again by infer.
            self.assertEqual(len(qa_prompts), len(ANSWERS) + 1)
            self.assertEqual(qa_prompts[0], qa_prompts[1])
            for prefix in ("[[ ## question ## ]]", "Wikipedia Title:"):
                matching = [messages for messages in prompts if messages[-1]["content"].startswith(prefix)]
                self.assertTrue(matching, prefix)
                for messages in matching:
                    self.assertEqual(messages[0]["role"], "system")
                    self.assertTrue(messages[0]["content"].startswith(AGENT_DESCRIPTION + "\n\n"))
                    if truncation and prefix == "Wikipedia Title:":
                        prompt = messages[-1]["content"]
                        self.assertNotIn("Long document end.", prompt)
                        self.assertLess(len(prompt.split()), 4000)
                        self.assertTrue(any(f"Question: {question}\nThought: " in prompt for question in ANSWERS))
            self.assertEqual((index / "manifest.json").read_bytes(), manifest)
            answers = [
                json.loads((run_dir / "answers" / f"{i}.json").read_text())["answer"]
                for i in range(len(ANSWERS))
            ]
            self.assertEqual(answers, list(ANSWERS.values()))

            stub.calls.clear()
            with api_server(index, env, cwd, extra_args) as (client, _):
                self.assertEqual(client.health(), ready)
                self.assertEqual(stub.calls, [])
                self.assertEqual(client.answer(ready["index_id"], question, {})["answer"], expected)
                self.assertTrue(any(
                    path == "/v1/chat/completions" and request["messages"] == qa_prompts[0]
                    for path, request in stub.calls
                ))

            manifest_path = index / "manifest.json"
            saved = json.loads(manifest_path.read_bytes())
            saved.update(build_settings={"llm_model": "previous-model"}, files={"legacy": "checksum"})
            manifest_path.write_text(json.dumps(saved))
            with api_server(index, env, cwd, extra_args) as (client, _):
                self.assertEqual(client.health()["index_id"], saved["index_id"])

    def check_embedding_options(self, request, truncation):
        if truncation:
            self.assertEqual(request["truncate_prompt_tokens"], -1)
            self.assertEqual(request["truncation_side"], "right")
        else:
            self.assertNotIn("truncate_prompt_tokens", request)
            self.assertNotIn("truncation_side", request)
