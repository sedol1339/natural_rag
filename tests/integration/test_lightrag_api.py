"""Exercise LightRAG over HTTP with a fixed OpenAI-compatible provider."""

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
ENGINE = ROOT / "engines/lightrag"
ENGINE_PYTHON = os.environ.get("NATURAL_RAG_LIGHTRAG_PYTHON", str(ENGINE / ".venv/bin/python"))
DATASET = ROOT / "tests/fixtures/demo"
AGENT_DESCRIPTION = "You answer questions about visitor attractions."
EXPECTED = {
    "When does the observatory open?": "The observatory opens at dusk.",
    "When does the garden close?": "The garden closes at sunset.",
}


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, request))
        if self.path == "/v1/embeddings":
            data = []
            for index, content in enumerate(request["input"]):
                vector = [1.0, 0.1, 0.1] if "observatory" in content.lower() else [0.1, 1.0, 0.1]
                data.append({"index": index, "object": "embedding", "embedding": vector})
            result = {"object": "list", "model": request["model"], "data": data}
        elif self.path == "/v1/rerank":
            results = [{"index": i, "relevance_score": 1.0 / (i + 1)}
                       for i in range(len(request["documents"]))]
            result = {"results": results[:request.get("top_n")]}
        elif self.path == "/v1/chat/completions":
            message = request["messages"][-1]["content"]
            if message in EXPECTED:
                answer = EXPECTED[message]
            elif "high_level_keywords" in message:
                name = "Observatory" if "observatory" in message.lower() else "Garden"
                answer = json.dumps({"high_level_keywords": ["Location"], "low_level_keywords": [name]})
            else:
                name = "Observatory" if "observatory" in message.lower() else "Garden"
                answer = f"entity<|#|>{name}<|#|>Location<|#|>A place.\n<|COMPLETE|>"
            result = {
                "id": "fixed-response",
                "model": request["model"],
                "object": "chat.completion",
                "created": 0,
                "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": answer},
                }],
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
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def run(args, env, cwd):
    result = subprocess.run(args, env=env, cwd=cwd, text=True, capture_output=True, timeout=90)
    if result.returncode:
        raise AssertionError(f"{args} exited {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result.stdout


@contextmanager
def api_server(index, env, cwd, *engine_args):
    # Allocate an unused port for the child process (or the Linux container).
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    image = os.environ.get("NATURAL_RAG_LIGHTRAG_IMAGE")
    if image:
        name = f"lightrag-parity-{uuid4().hex[:12]}"
        model_variables = (
            "OPENAI_BASE_URL", "EMBED_BASE_URL", "OPENAI_API_KEY", "LLM_MODEL", "EMBED_MODEL",
            "EMBEDDING_DIM", "LLM_CACHE", "MAX_PARALLEL_INSERT", "MAX_GLEANING",
            "QUERY_MODE",
        )
        flags = [flag for variable in model_variables for flag in ("-e", variable)]
        command = [
            "docker", "run", "--rm", "--name", name, "--network", "host",
            "--mount", f"type=bind,src={index},dst=/index", *flags, image,
            "--host", "127.0.0.1", "--port", str(port), *engine_args,
        ]
    else:
        command = [
            ENGINE_PYTHON, str(ENGINE / "serve.py"), "--index-dir", str(index),
            "--port", str(port), *engine_args,
        ]
    with TemporaryDirectory() as logs:
        log_path = Path(logs) / "server.log"
        with log_path.open("w") as log:
            process = subprocess.Popen(command, env=env, cwd=cwd, stdout=log, stderr=log)
            try:
                client = EngineClient(f"http://127.0.0.1:{port}")
                client.wait_for_health(startup_timeout=30)
                yield client
            except Exception:
                print(log_path.read_text(encoding="utf-8"), file=sys.stderr)
                raise
            finally:
                if process.poll() is None:
                    if image:
                        run(["docker", "stop", name], env, cwd)
                    else:
                        process.terminate()
                process.wait(timeout=20)
        if process.returncode:
            raise AssertionError(log_path.read_text(encoding="utf-8"))


def model_calls(calls):
    """Compare model arguments while ignoring retrieval order inside context."""
    return [
        (body["model"], {key: value for key, value in body.items() if key != "messages"})
        for path, body in calls
        if path == "/v1/chat/completions" and body["messages"][-1]["content"] in EXPECTED
    ]


def index_calls(calls):
    return sorted(
        (path, json.dumps(body, sort_keys=True))
        for path, body in calls
        if (path == "/v1/chat/completions" and body["messages"][-1]["content"] not in EXPECTED)
        or (path == "/v1/embeddings" and all(text not in EXPECTED for text in body["input"]))
    )


class LightRAGAPITest(unittest.TestCase):
    def test_build_restart_and_answer(self):
        with TemporaryDirectory(prefix="lightrag-api-") as directory, provider() as stub:
            cwd = Path(directory)
            dataset = copytree(DATASET, cwd / DATASET.name)
            (dataset / "agent_description.txt").write_text(AGENT_DESCRIPTION + "\n", encoding="utf-8")
            url = f"http://127.0.0.1:{stub.server_port}/v1"
            env = {
                **os.environ,
                "PYTHONPATH": str(ROOT),
                "OPENAI_BASE_URL": url,
                "EMBED_BASE_URL": url,
                "OPENAI_API_KEY": "fixture",
                "LLM_MODEL": "fixed-llm",
                "EMBED_MODEL": "fixed-embedder",
                "EMBEDDING_DIM": "3",
                "MAX_PARALLEL_INSERT": "1",
                "MAX_GLEANING": "0",
                "QUERY_MODE": "naive",
                "LLM_CACHE": "false",
                "WORKSPACE": "",
            }
            http = cwd / "http"
            client_cmd = [sys.executable, "-m", "natural_rag_evals"]
            data = ["--dataset-path", str(dataset)]
            index = http / DATASET.name / "index"
            index.mkdir(parents=True)
            with api_server(index, env, cwd) as client:
                self.assertEqual(client.health()["state"], "empty")
                run([*client_cmd, "index", *data,
                     "--url", f"http://127.0.0.1:{client.port}"], env, cwd)
                ready = client.health()
            self.assertEqual(ready["state"], "ready")
            build_calls = index_calls(stub.calls)
            self.assertTrue(build_calls)
            manifest = (index / "manifest.json").read_bytes()
            stored = json.loads(manifest)
            self.assertEqual(stored["agent_description"], AGENT_DESCRIPTION)
            with api_server(index, env, cwd) as client:
                self.assertEqual(client.health(), ready)
                self.assertEqual(stored["document_ids"], ["observatory", "garden"])
                with self.assertRaisesRegex(EngineHTTPError, "bogus"):
                    client.answer(ready["index_id"], next(iter(EXPECTED)), {"bogus": True})
                with self.assertRaisesRegex(EngineHTTPError, "index_id"):
                    client.answer("foreign-index", next(iter(EXPECTED)), {})
                with self.assertRaisesRegex(EngineHTTPError, "documents must be a non-empty array"):
                    client.build([], {})
                run([*client_cmd, "infer", *data, "--answers-dir", str(http / DATASET.name / "answers"), "--params", '{"query_mode":"naive","debug":true}',
                     "--url", f"http://127.0.0.1:{client.port}"], env, cwd)

            debug = json.loads((http / DATASET.name / "answers/0.json").read_bytes())["extra"]
            self.assertTrue(debug["fragments"])
            self.assertGreaterEqual(debug["answer_seconds"], 0)
            self.assertEqual(len(model_calls(stub.calls)), len(EXPECTED))
            for path, body in stub.calls:
                if path == "/v1/chat/completions":
                    messages = body["messages"]
                    self.assertEqual(
                        any(message["role"] == "system" and AGENT_DESCRIPTION in message["content"]
                            for message in messages),
                        messages[-1]["content"] in EXPECTED,
                    )
            self.assertEqual(index_calls(stub.calls), build_calls)
            self.assertEqual((index / "manifest.json").read_bytes(), manifest)
            contents = json.loads((index / "kv_store_full_docs.json").read_bytes())
            self.assertEqual(set(contents), {"observatory", "garden"})
            answers_dir = http / DATASET.name / "answers"
            answers = [
                json.loads((answers_dir / f"{i}.json").read_text())["answer"]
                for i in range(len(EXPECTED))
            ]
            self.assertEqual(answers, list(EXPECTED.values()))
            self.assertFalse(any(path == "/v1/rerank" for path, _ in stub.calls))

            question = next(iter(EXPECTED))
            with api_server(index, env, cwd, "--query-mode", "mix", "--native-rerank-model", "fixed-reranker") as client:
                self.assertEqual(client.health(), ready)
                answer = client.answer(ready["index_id"], question, {})
                self.assertEqual(answer["answer"], EXPECTED[question])
            calls = [body for path, body in stub.calls if path == "/v1/rerank"]
            self.assertTrue(calls)
            self.assertEqual(calls[-1]["model"], "fixed-reranker")
            self.assertEqual(calls[-1]["query"], question)
            self.assertTrue(calls[-1]["documents"])
            self.assertEqual((index / "manifest.json").read_bytes(), manifest)


if __name__ == "__main__":
    unittest.main()
