"""Exercise the shared CLI with NanoGraphRAG and a fixed OpenAI-compatible provider."""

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
ENGINE = ROOT / "engines/nano_graphrag"
ENGINE_PYTHON = os.environ.get(
    "NATURAL_RAG_NANO_GRAPHRAG_PYTHON", str(ROOT / ".venv/nano-graphrag/bin/python"),
)
DATASET = ROOT / "tests/fixtures/demo"
AGENT_DESCRIPTION = "You answer questions about visitor attractions."
ANSWERS = {
    "When does the observatory open?": "The observatory opens at dusk.",
    "When does the garden close?": "The garden closes at sunset.",
}


def model_output(messages):
    prompt = messages[-1]["content"]
    system = messages[0]["content"] if messages[0]["role"] == "system" else ""
    if prompt.startswith("-Goal-"):
        text = prompt.rsplit("Text:", 1)[1].lower()
        site, time = ("OBSERVATORY", "DUSK") if "observatory" in text else ("GARDEN", "SUNSET")
        return (
            f'("entity"<|>{site}<|>geo<|>{site})##'
            f'("entity"<|>{time}<|>event<|>{time})##'
            f'("relationship"<|>{site}<|>{time}<|>Hours<|>1)<|COMPLETE|>'
        )
    if prompt.startswith("MANY entities were missed"):
        return "<|COMPLETE|>"
    if "Write a comprehensive report of a community" in prompt:
        return json.dumps({"title": "Visiting hours", "summary": "Opening hours", "rating": 5})
    if prompt in ANSWERS:
        answer = ANSWERS[prompt]
        if "Generate a response consisting of a list of key points" in system:
            return json.dumps({"points": [{"description": answer, "score": 100}]})
        if answer not in system:
            raise ValueError(f"Expected retrieved text in model context: {answer}")
        return answer
    raise ValueError(f"Unexpected prompt: {prompt[:150]}")


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, request))
        if self.path == "/v1/embeddings":
            vectors = [
                [1.0, 0.1, 0.1] if any(word in text.lower() for word in ("observatory", "dusk"))
                else [0.1, 1.0, 0.1]
                for text in request["input"]
            ]
            result = {"data": [{"index": i, "embedding": vector} for i, vector in enumerate(vectors)]}
        elif self.path == "/v1/chat/completions":
            if self.server.fail_next_completion:
                self.server.fail_next_completion = False
                self.send_error(400, "injected provider failure")
                return
            if self.server.overflow_next_gleaning and request["messages"][-1]["content"].startswith(
                "MANY entities were missed"
            ):
                self.server.overflow_next_gleaning = False
                body = json.dumps({"error": {
                    "message": "This model's maximum context length is 32768 tokens. "
                               "However, your prompt contains at least 32769 input tokens, "
                               "which exceeds this limit even without any output tokens.",
                    "type": "BadRequestError", "param": "input_tokens", "code": 400,
                }}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            try:
                output = model_output(request["messages"])
            except (KeyError, ValueError) as exc:
                self.server.errors.append(str(exc))
                self.send_error(400, str(exc))
                return
            result = {
                "id": "fixture", "object": "chat.completion", "created": 0, "model": request["model"],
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
        server.fail_next_completion = False
        server.overflow_next_gleaning = False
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


def server_command(index, port, *, truncate_embeddings=False):
    embedding_args = ["--vllm-embedding-truncation"] if truncate_embeddings else []
    image = os.environ.get("NATURAL_RAG_NANO_GRAPHRAG_IMAGE")
    if not image:
        return [
            ENGINE_PYTHON, str(ENGINE / "serve.py"), "--index-dir", str(index), "--port", str(port),
            *embedding_args,
        ], None
    name = f"nano-graphrag-test-{uuid4().hex[:12]}"
    variables = (
        "OPENAI_BASE_URL", "EMBED_BASE_URL", "OPENAI_API_KEY", "LLM_MODEL", "EMBED_MODEL",
        "EMBEDDING_DIM", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
    )
    env_args = [arg for variable in variables for arg in ("--env", variable)]
    security_options = subprocess.check_output(
        ["docker", "info", "--format", "{{json .SecurityOptions}}"], text=True, timeout=15,
    )
    # Container root maps to the calling user on a rootless daemon.
    user_args = [] if "name=rootless" in security_options else ["--user", f"{os.getuid()}:{os.getgid()}"]
    return [
        "docker", "run", "--rm", "--name", name, "--network", "host", *user_args,
        "--mount", f"type=bind,src={index},dst=/index", *env_args, image,
        "--host", "127.0.0.1", "--port", str(port), *embedding_args,
    ], name


@contextmanager
def api_server(index, env, cwd, *, truncate_embeddings=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command, container = server_command(index, port, truncate_embeddings=truncate_embeddings)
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


class NanoGraphRAGAPITest(unittest.TestCase):
    def test_build_reopen_infer_and_evaluate(self):
        with TemporaryDirectory(prefix="nano-graphrag-api-") as directory, provider() as stub:
            cwd = Path(directory)
            dataset = copytree(DATASET, cwd / DATASET.name)
            (dataset / "agent_description.txt").write_text(AGENT_DESCRIPTION + "\n", encoding="utf-8")
            endpoint = f"http://127.0.0.1:{stub.server_port}/v1"
            env = {
                **os.environ,
                "PYTHONPATH": str(ROOT),
                "OPENAI_BASE_URL": endpoint,
                "EMBED_BASE_URL": endpoint,
                "OPENAI_API_KEY": "fixture",
                "LLM_MODEL": "fixed-llm",
                "EMBED_MODEL": "fixed-embedder",
                "EMBEDDING_DIM": "3",
            }
            run_dir = cwd / "run" / DATASET.name
            index = run_dir / "index"
            index.mkdir(parents=True)
            cli = [sys.executable, "-m", "natural_rag_evals"]
            data = ["--dataset-path", str(dataset)]
            answers_dir = run_dir / "answers"
            with api_server(index, env, cwd, truncate_embeddings=True) as (client, url):
                self.assertEqual(client.health(), {"engine": "nano_graphrag", "state": "empty"})
                with self.assertRaisesRegex(EngineHTTPError, "unknown index parameter: bogus"):
                    client.build([], {"bogus": 1})
                stub.overflow_next_gleaning = True
                run([*cli, "index", *data, "--url", url], env, cwd)
                self.assertFalse(stub.overflow_next_gleaning)
                ready = client.health()
                self.assertEqual(ready["state"], "ready")
            manifest = (index / "manifest.json").read_bytes()
            stored = json.loads(manifest)
            self.assertEqual(stored["document_ids"], ["observatory", "garden"])
            self.assertEqual(stored["agent_description"], AGENT_DESCRIPTION)
            self.assertTrue(stub.calls)
            self.assertTrue(stored["build_settings"]["vllm_embedding_truncation"])
            embedding_requests = [request for path, request in stub.calls if path == "/v1/embeddings"]
            self.assertTrue(embedding_requests)
            for request in embedding_requests:
                self.assertEqual(request["truncate_prompt_tokens"], -1)
                self.assertEqual(request["truncation_side"], "right")
            for path, request in stub.calls:
                if path == "/v1/chat/completions":
                    self.assertNotIn(AGENT_DESCRIPTION, json.dumps(request["messages"]))
            stub.calls.clear()

            with api_server(index, env, cwd) as (client, url):
                self.assertEqual(client.health(), ready)
                with self.assertRaisesRegex(EngineHTTPError, "unknown answer parameter: bogus"):
                    client.answer(ready["index_id"], next(iter(ANSWERS)), {"bogus": True})
                with self.assertRaisesRegex(EngineHTTPError, "query_mode"):
                    client.answer(ready["index_id"], next(iter(ANSWERS)), {"query_mode": []})
                with self.assertRaisesRegex(EngineHTTPError, "index_id"):
                    client.answer("foreign-index", next(iter(ANSWERS)), {})
                with self.assertRaisesRegex(EngineHTTPError, "documents must be a non-empty array"):
                    client.build([], {})
                self.assertEqual(stub.calls, [])
                question, expected = next(iter(ANSWERS.items()))
                response = client.answer(ready["index_id"], question, {"debug": True})
                self.assertEqual(response["answer"], expected)
                self.assertTrue(any(expected in fragment for fragment in response["extra"]["fragments"]))
                self.assertGreaterEqual(response["extra"]["answer_seconds"], 0)
                run([*cli, "infer", *data, "--answers-dir", str(answers_dir), "--url", url], env, cwd)
                for mode in ("local", "global"):
                    question, expected = next(iter(ANSWERS.items()))
                    self.assertEqual(
                        client.answer(ready["index_id"], question, {"query_mode": mode})["answer"],
                        expected,
                    )
                stub.fail_next_completion = True
                question, expected = next(iter(ANSWERS.items()))
                with self.assertRaisesRegex(EngineHTTPError, "answer failed"):
                    client.answer(ready["index_id"], question, {})
                self.assertEqual(client.answer(ready["index_id"], question, {})["answer"], expected)
            self.assertEqual(stub.errors, [])
            map_requests = [
                request for path, request in stub.calls
                if path == "/v1/chat/completions"
                and "Generate a response consisting of a list of key points" in request["messages"][0]["content"]
            ]
            self.assertTrue(map_requests)
            for request in map_requests:
                response_format = request["response_format"]
                self.assertEqual(response_format["type"], "json_schema")
                self.assertIs(response_format["json_schema"]["strict"], True)
                schema = response_format["json_schema"]["schema"]
                self.assertEqual(schema["required"], ["points"])
                points = schema["properties"]["points"]
                self.assertEqual(points["type"], "array")
                self.assertEqual(points["items"]["type"], "object")
                self.assertEqual(points["items"]["required"], ["description", "score"])
                self.assertEqual(points["items"]["properties"], {
                    "description": {"type": "string"},
                    "score": {"type": "integer", "minimum": 0, "maximum": 100},
                })
            for path, request in stub.calls:
                if path == "/v1/embeddings":
                    self.assertNotIn("truncate_prompt_tokens", request)
                    self.assertNotIn("truncation_side", request)
            prompts = [
                request["messages"] for path, request in stub.calls if path == "/v1/chat/completions"
            ]
            self.assertTrue(prompts)
            for messages in prompts:
                self.assertEqual(messages[0]["role"], "system")
                self.assertTrue(messages[0]["content"].startswith(AGENT_DESCRIPTION + "\n\n"))
            self.assertEqual((index / "manifest.json").read_bytes(), manifest)
            answers = [
                json.loads((run_dir / "answers" / f"{i}.json").read_text())["answer"]
                for i in range(len(ANSWERS))
            ]
            self.assertEqual(answers, list(ANSWERS.values()))

            self.assertEqual(stub.errors, [])

            manifest_path = index / "manifest.json"
            saved = json.loads(manifest_path.read_bytes())
            saved.update(build_settings={"llm_model": "previous-model"}, files={"legacy": "checksum"})
            manifest_path.write_text(json.dumps(saved))
            with api_server(index, env, cwd) as (client, _):
                self.assertEqual(client.health()["index_id"], saved["index_id"])
