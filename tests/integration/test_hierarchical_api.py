"""Exercise the shared CLI with Hierarchical, fixed embeddings and completions."""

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
ENGINE = ROOT / "engines/hierarchical"
DATASET = ROOT / "tests/fixtures/demo"
AGENT_DESCRIPTION = "You answer questions about visitor attractions."
ENGINE_PYTHON = os.environ.get("NATURAL_RAG_HIERARCHICAL_PYTHON", str(ENGINE / ".venv/bin/python"))
IMAGE = os.environ.get("NATURAL_RAG_HIERARCHICAL_IMAGE")
ANSWERS = {
    "When does the observatory open?": "The observatory opens at dusk.",
    "When does the garden close?": "The garden closes at sunset.",
}


def model_output(request):
    prompt = request["messages"][-1]["content"]
    schema = request.get("response_format", {}).get("json_schema", {}).get("name")
    if schema == "EntriesList":
        if "The document:\n\n" in prompt:
            text = prompt.split("The document:\n\n", 1)[1].split("<document end>", 1)[0].strip()
            name = text.split()[1]
            return json.dumps({"entries": [
                {"name": "Attractions", "summary": "Attractions", "text": "Visitor guide", "keywords": [], "parent": None},
                {"name": name, "summary": "Hours", "text": text, "keywords": [name], "parent": "Attractions"},
            ]})
        new_entries = prompt.split("New entries:\n\n", 1)[1].split("\n\nThe database excerpt:", 1)[0]
        return json.dumps({"entries": [json.loads(line) for line in new_entries.splitlines()]})
    if schema == "Names":
        return '{"names":[]}'
    if schema == "Changes":
        return '{"changes":[]}'
    if schema is not None:
        raise ValueError(f"Unknown schema {schema}")
    system = request["messages"][0]
    if system["role"] != "system" or not system["content"].startswith(
        AGENT_DESCRIPTION + "\n\nAnswer the question using the provided tree entries."
    ):
        raise ValueError("Answer system prompt is missing the indexed agent description")
    question, _, tree = prompt.removeprefix("Question: ").partition("\n\nTree:\n")
    answer = ANSWERS[question]
    name = answer.split()[1]
    expected = (
        "<root>\n"
        "└── Attractions: Attractions\n"
        "    Visitor guide\n"
        "    ├── (1 more child entries not shown)\n"
        f"    └── {name}: Hours\n        {answer}"
    )
    if tree != expected:
        raise ValueError(f"Unexpected tree for {question}: {tree!r}")
    return answer


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path == "/v1/embeddings":
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.embedding_calls.append(request["model"])
            rows = []
            for index, value in enumerate(request["input"]):
                text = value.lower()
                vector = [float("observatory" in text), float("garden" in text), 0.1]
                rows.append({"object": "embedding", "index": index, "embedding": vector})
            data = json.dumps({"object": "list", "model": request["model"], "data": rows,
                               "usage": {"prompt_tokens": 1, "total_tokens": 1}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(request["model"])
        try:
            output = model_output(request)
        except (ValueError, KeyError) as exc:
            self.server.errors.append(str(exc))
            self.send_error(400, explain=str(exc))
            return
        finish_reason = "stop"
        if request.get("response_format", {}).get("json_schema", {}).get("name") == "Changes":
            self.server.optimization_calls += 1
            if self.server.optimization_calls == 1:
                output = '{"changes": [{"entry": "garden", "new_parent'
                finish_reason = "abort"
        result = {
            "id": "fixture",
            "object": "chat.completion",
            "created": 0,
            "model": request["model"],
            "choices": [{
                "index": 0, "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": output},
            }],
        }
        data = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@contextmanager
def provider():
    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        server.calls = []
        server.optimization_calls = 0
        server.embedding_calls = []
        server.errors = []
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def run(command, env):
    result = subprocess.run(command, env=env, cwd=ROOT, text=True, capture_output=True, timeout=90)
    if result.returncode:
        raise AssertionError(f"{command} exited {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result


@contextmanager
def engine(index, env):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    container = None
    flags = ["--host", "127.0.0.1", "--port", str(port)]
    if IMAGE:
        container = f"hierarchical-test-{uuid4().hex[:12]}"
        docker_env = [
            item for key in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "LLM_MODEL", "ANSWER_MODEL", "EMBED_BASE_URL", "EMBED_API_KEY", "EMBED_MODEL")
            for item in ("--env", key)
        ]
        security = run(["docker", "info", "--format", "{{json .SecurityOptions}}"], env).stdout
        user = [] if "rootless" in security else ["--user", f"{os.getuid()}:{os.getgid()}"]
        command = [
            "docker", "run", "--rm", "--name", container, "--network", "host", *user,
            *docker_env, "--mount", f"type=bind,src={index},dst=/index", IMAGE, *flags,
        ]
    else:
        command = [ENGINE_PYTHON, str(ENGINE / "serve.py"), "--index-dir", str(index), *flags]
    with TemporaryDirectory() as logs:
        log = Path(logs) / "engine.log"
        with log.open("w") as stream:
            process = subprocess.Popen(command, env=env, cwd=ROOT, stdout=stream, stderr=stream)
            try:
                url = f"http://127.0.0.1:{port}"
                client = EngineClient(url)
                client.wait_for_health(startup_timeout=45)
                yield client, url
            except Exception:
                print(log.read_text(), file=sys.stderr)
                raise
            finally:
                if process.poll() is None:
                    if container:
                        run(["docker", "stop", container], env)
                    else:
                        process.terminate()
                process.wait(timeout=20)
        if process.returncode:
            raise AssertionError(log.read_text())


class HierarchicalAPITest(unittest.TestCase):
    def test_build_reopen_infer_and_evaluate(self):
        with TemporaryDirectory(prefix="hierarchical-api-") as directory, provider() as stub:
            out = Path(directory)
            dataset = copytree(DATASET, out / DATASET.name)
            (dataset / "agent_description.txt").write_text(AGENT_DESCRIPTION + "\n", encoding="utf-8")
            index = out / "index"
            index.mkdir()
            env = {
                **os.environ,
                "PYTHONPATH": str(ROOT),
                "OPENAI_BASE_URL": f"http://127.0.0.1:{stub.server_port}/v1",
                "OPENAI_API_KEY": "fixture",
                "LLM_MODEL": "fixture-build",
                "ANSWER_MODEL": "fixture-answer",
                "EMBED_BASE_URL": f"http://127.0.0.1:{stub.server_port}/v1",
                "EMBED_API_KEY": "fixture",
                "EMBED_MODEL": "fixture-embedder",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
            cli = [sys.executable, "-m", "natural_rag_evals"]
            data = ["--dataset-path", str(dataset)]
            answers_dir = out / "results" / DATASET.name / "answers"
            with engine(index, env) as (client, url):
                self.assertEqual(client.health()["state"], "empty")
                with self.assertRaisesRegex(EngineHTTPError, "unknown index parameter: top_k"):
                    client.build([], {"top_k": 1})
                run([*cli, "index", *data, "--url", url], env)
                stages = index / "dump_stages"
                self.assertEqual(sorted(path.name for path in stages.glob("*.txt")),
                                 ["step_0000.txt", "step_0001.txt"])
                self.assertIn("Skipping OPTIMIZING: ValidationError", (stages / "step_0000.log").read_text())
                self.assertEqual(stub.optimization_calls, 2)
                final_tree = (stages / "step_0001.txt").read_text()
                self.assertNotIn("Visitor guide", final_tree)
                self.assertIn("garden", final_tree.lower())
                self.assertIn("observatory", final_tree.lower())
                health = client.health()
                self.assertEqual(health["state"], "ready")
                with self.assertRaisesRegex(EngineHTTPError, "documents must be a non-empty array"):
                    client.build([], {})
                self.assertTrue(stub.calls)
                self.assertEqual(set(stub.calls), {"fixture-build"})
            calls_before_restart = len(stub.calls)
            before = (index / "index.json").read_bytes()
            self.assertEqual(json.loads(before)["manifest"]["agent_description"], AGENT_DESCRIPTION)
            with engine(index, env) as (client, url):
                self.assertEqual(client.health(), health)
                with self.assertRaisesRegex(EngineHTTPError, "index_id does not match"):
                    client.answer("wrong", next(iter(ANSWERS)), {})
                with self.assertRaisesRegex(EngineHTTPError, "top_k must be a positive integer"):
                    client.answer(health["index_id"], next(iter(ANSWERS)), {"top_k": True})
                run([*cli, "infer", *data, "--answers-dir", str(answers_dir), "--url", url, "--params", '{"top_k":1,"debug":true}'], env)
            self.assertEqual(stub.calls[calls_before_restart:], ["fixture-answer", "fixture-answer"])
            self.assertTrue(stub.embedding_calls)
            self.assertEqual(set(stub.embedding_calls), {"fixture-embedder"})
            self.assertFalse(stub.errors, stub.errors)
            self.assertEqual((index / "index.json").read_bytes(), before)
            results = out / "results" / DATASET.name
            for idx, answer in enumerate(ANSWERS.values()):
                record = json.loads((results / "answers" / f"{idx}.json").read_text())
                self.assertEqual(record["answer"], answer)
                context = record["extra"]
                self.assertEqual([entry["name"] for entry in context["context"]], ["Attractions", answer.split()[1]])
                self.assertEqual(context["context"][1]["text"], answer)
                self.assertEqual([match["name"] for match in context["matches"]], [answer.split()[1]])
                debug = context["debug"]
                self.assertEqual(debug["fragments"], context["context"])
                self.assertEqual(debug["matches"], context["matches"])
                self.assertGreaterEqual(debug["answer_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
