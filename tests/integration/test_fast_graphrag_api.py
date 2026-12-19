"""Exercise the shared CLI with FastGraphRAG and a fixed OpenAI-compatible provider."""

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
ENGINE = ROOT / "engines/fast_graphrag"
DATASET = ROOT / "tests/fixtures/demo"
AGENT_DESCRIPTION = "You answer questions about visitor attractions."
ANSWERS = {
    "When does the observatory open?": "The observatory opens at dusk.",
    "When does the garden close?": "The garden closes at sunset.",
}
GRAPH_EMPTY = {"entities": [], "relationships": [], "other_relationships": []}


def model_output(prompt):
    if "<<DOCUMENT_START>>" in prompt:
        text = prompt.split("<<DOCUMENT_START>>", 1)[1].split("<<DOCUMENT_END>>", 1)[0].lower()
        if "unrelated" in text:
            return GRAPH_EMPTY
        site, time = ("OBSERVATORY", "DUSK") if "observatory" in text else ("GARDEN", "SUNSET")
        return {
            "entities": [{"name": site, "type": "LOCATION", "desc": site},
                         {"name": time, "type": "EVENT", "desc": time}],
            "relationships": [{"source": site, "target": time, "desc": "Hours"}],
            "other_relationships": [],
        }
    if "MANY entities were missed" in prompt:
        return GRAPH_EMPTY
    if "Retrospectively check" in prompt:
        return {"status": "done"}
    if "Given the query below" in prompt:
        query = prompt.split("-INPUT-", 1)[1].lower()
        return {"named": ["OBSERVATORY" if "observatory" in query else "GARDEN"], "generic": []}
    if "# USER QUERY" in prompt:
        context, query = prompt.split("# USER QUERY", 1)
        answer = ANSWERS[query.strip().splitlines()[0]]
        if answer not in context:
            raise ValueError(f"Expected retrieved text in model context: {answer}")
        return {"answer": answer}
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
            try:
                output = model_output(request["messages"][-1]["content"])
            except (KeyError, ValueError) as exc:
                self.server.errors.append(str(exc))
                self.send_error(400, str(exc))
                return
            result = {
                "id": "fixture", "object": "chat.completion", "created": 0, "model": request["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": json.dumps(output),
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


def server_command(index, port):
    image = os.environ.get("NATURAL_RAG_FAST_GRAPHRAG_IMAGE")
    if not image:
        python = os.environ.get("NATURAL_RAG_FAST_GRAPHRAG_PYTHON", str(ENGINE / ".venv/bin/python"))
        return [python, str(ENGINE / "serve.py"), "--index-dir", str(index), "--port", str(port)], None
    name = f"fast-graphrag-test-{uuid4().hex[:12]}"
    variables = ("OPENAI_BASE_URL", "EMBED_BASE_URL", "OPENAI_API_KEY", "LLM_MODEL", "EMBED_MODEL", "EMBEDDING_DIM")
    env_args = [arg for variable in variables for arg in ("--env", variable)]
    security_options = subprocess.check_output(
        ["docker", "info", "--format", "{{json .SecurityOptions}}"], text=True, timeout=15,
    )
    # Container root maps to the calling user on a rootless daemon.
    user_args = [] if "name=rootless" in security_options else ["--user", f"{os.getuid()}:{os.getgid()}"]
    return [
        "docker", "run", "--rm", "--name", name, "--network", "host", *user_args,
        "--mount", f"type=bind,src={index},dst=/index", *env_args, image,
        "--host", "127.0.0.1", "--port", str(port),
    ], name


@contextmanager
def api_server(index, env, cwd):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command, container = server_command(index, port)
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


class FastGraphRAGAPITest(unittest.TestCase):
    def test_build_reopen_infer_and_evaluate(self):
        with TemporaryDirectory(prefix="fast-graphrag-api-") as directory, provider() as stub:
            cwd = Path(directory)
            dataset = copytree(DATASET, cwd / DATASET.name)
            (dataset / "docs/unrelated.txt").write_text("An unrelated note without any named entities.\n")
            corpus_info = dataset / "corpus_info.yaml"
            corpus_info.write_text(corpus_info.read_text().replace(
                '  {"id": "garden"}\n]',
                '  {"id": "garden"},\n  {"id": "unrelated"}\n]',
            ))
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
            with api_server(index, env, cwd) as (client, url):
                self.assertEqual(client.health(), {"engine": "fast_graphrag", "state": "empty"})
                with self.assertRaisesRegex(EngineHTTPError, "unknown index parameter: bogus"):
                    client.build([], {"bogus": 1})
                run([*cli, "index", *data, "--url", url], env, cwd)
                ready = client.health()
                self.assertEqual(ready["state"], "ready")
            manifest = (index / "manifest.json").read_bytes()
            stored = json.loads(manifest)
            self.assertEqual(stored["document_ids"], ["observatory", "garden", "unrelated"])
            self.assertEqual(stored["agent_description"], AGENT_DESCRIPTION)
            self.assertTrue(stub.calls)
            for path, request in stub.calls:
                if path == "/v1/chat/completions":
                    self.assertNotIn(AGENT_DESCRIPTION, json.dumps(request["messages"]))
            stub.calls.clear()

            with api_server(index, env, cwd) as (client, url):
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
                self.assertTrue(any(expected in fragment["text"] for fragment in response["extra"]["fragments"]))
                self.assertGreaterEqual(response["extra"]["answer_seconds"], 0)
                run([*cli, "infer", *data, "--answers-dir", str(answers_dir), "--url", url], env, cwd)
            self.assertEqual(stub.errors, [])
            prompts = [
                request["messages"] for path, request in stub.calls if path == "/v1/chat/completions"
            ]
            for marker in ("Given the query below", "# USER QUERY"):
                matching = [messages for messages in prompts if marker in messages[-1]["content"]]
                self.assertTrue(matching, marker)
                for messages in matching:
                    self.assertTrue(any(
                        message["role"] == "system" and AGENT_DESCRIPTION in message["content"]
                        for message in messages
                    ), marker)
            self.assertEqual((index / "manifest.json").read_bytes(), manifest)
            answers = [
                json.loads((run_dir / "answers" / f"{i}.json").read_text())["answer"]
                for i in range(len(ANSWERS))
            ]
            self.assertEqual(answers, list(ANSWERS.values()))

            manifest_path = index / "manifest.json"
            saved = json.loads(manifest_path.read_bytes())
            saved.update(build_settings={"llm_model": "previous-model"}, files={"legacy": "checksum"})
            manifest_path.write_text(json.dumps(saved))
            with api_server(index, env, cwd) as (client, _):
                self.assertEqual(client.health()["index_id"], saved["index_id"])
