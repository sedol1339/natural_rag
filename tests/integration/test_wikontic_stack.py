"""Exercise the shared CLI with real Wikontic, Contriever and Qdrant."""

import ast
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
import time
import unittest
from urllib.request import urlopen

from natural_rag_evals.rest_api_rag.client import EngineClient


ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "engines/wikontic"
DATASET = ROOT / "tests/fixtures/demo"
AGENT_DESCRIPTION = "You answer questions about visitor attractions."
QDRANT = os.environ.get("NATURAL_RAG_WIKONTIC_QDRANT")
MODEL = os.environ.get("NATURAL_RAG_WIKONTIC_CONTRIEVER")
ENGINE_PYTHON = os.environ.get("NATURAL_RAG_WIKONTIC_PYTHON", str(ENGINE / ".venv/bin/python"))
IMAGE = os.environ.get("NATURAL_RAG_WIKONTIC_IMAGE")
FACTS = {
    "observatory": ("opens at", "dusk"),
    "garden": ("closes at", "sunset"),
}


def completion(prompt):
    if prompt.startswith('Text: "') and "Extracted Triplet:" not in prompt:
        subject = next(subject for subject in FACTS if subject in prompt)
        relation, obj = FACTS[subject]
        return json.dumps({"triplets": [{
            "subject": subject, "relation": relation, "object": obj, "qualifiers": [],
        }]})
    if "Original Subject:" in prompt or "Original Object:" in prompt or "Candidate relations:" in prompt:
        return "None"
    if prompt.startswith("Question: "):
        question, _, rest = prompt.partition("\n")
        subject = next(subject for subject in FACTS if subject in question)
        if rest.startswith("Entities: "):
            return "[]"
        if rest.startswith('\nTriplets: "'):
            triplets = ast.literal_eval(rest.removeprefix('\nTriplets: "').removesuffix('"'))
            relation, obj = FACTS[subject]
            if not any((row["subject"], row["relation"], row["object"]) == (subject, relation, obj)
                       for row in triplets):
                raise ValueError(f"Expected a retrieved triplet for {subject}: {triplets}")
            return f"The {subject} {relation} {obj}."
        if not rest:
            return json.dumps([subject])
    raise ValueError(f"Unexpected prompt: {prompt}")


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(request["model"])
        try:
            system, user = request["messages"]
            if system["role"] != "system" or (
                system["content"].startswith(AGENT_DESCRIPTION + "\n\n")
                != (request["model"] == "fixture-answer")
            ):
                raise ValueError("Unexpected agent description in system prompt")
            output = completion(user["content"])
        except (ValueError, KeyError, StopIteration) as exc:
            self.server.errors.append(repr(exc))
            self.send_error(400, "unexpected fixture request")
            return
        data = json.dumps({
            "id": "fixture", "object": "chat.completion", "created": 0, "model": request["model"],
            "choices": [{
                "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": output},
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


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


def run(command, env, *, check=True, cwd=ROOT):
    result = subprocess.run(command, env=env, cwd=cwd, text=True, capture_output=True, timeout=120)
    if check and result.returncode:
        raise AssertionError(f"{command} exited {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def process(command, env, *, stop=None, cwd=ROOT):
    with TemporaryDirectory() as logs:
        log = Path(logs) / "service.log"
        with log.open("w") as stream:
            child = subprocess.Popen(command, env=env, cwd=cwd, stdout=stream, stderr=stream)
            try:
                yield child
            except Exception:
                print(log.read_text(), file=sys.stderr)
                raise
            finally:
                if child.poll() is None:
                    if stop is not None:
                        stop()
                    else:
                        child.terminate()
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                        raise


@contextmanager
def qdrant(storage):
    storage.parent.mkdir(parents=True, exist_ok=True)
    port, grpc = free_port(), free_port()
    while grpc == port:
        grpc = free_port()
    url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "QDRANT__SERVICE__HOST": "127.0.0.1",
        "QDRANT__SERVICE__HTTP_PORT": str(port),
        "QDRANT__SERVICE__GRPC_PORT": str(grpc),
        "QDRANT__STORAGE__STORAGE_PATH": str(storage),
        "QDRANT__TELEMETRY_DISABLED": "true",
    }
    with process([QDRANT], env, cwd=storage.parent) as child:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if child.poll() is not None:
                raise AssertionError(f"Qdrant exited during startup: {child.returncode}")
            try:
                with urlopen(f"{url}/healthz", timeout=1):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise AssertionError("Qdrant did not start")
        yield url


@contextmanager
def engine(index, env):
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    flags = ["--host", "127.0.0.1", "--port", str(port)]
    stop = None
    if IMAGE:
        name = f"wikontic-test-{port}"
        keys = ("WIKONTIC_BASE_URL", "WIKONTIC_API_KEY", "WIKONTIC_MODEL", "ANSWER_MODEL", "WIKONTIC_QDRANT_URL")
        docker_env = [item for key in keys for item in ("--env", key)]
        security = run(["docker", "info", "--format", "{{json .SecurityOptions}}"], env).stdout
        user = [] if "rootless" in security else ["--user", f"{os.getuid()}:{os.getgid()}"]
        command = ["docker", "run", "--rm", "--name", name, "--network", "host", *user, *docker_env,
                   "--mount", f"type=bind,src={index},dst=/index", IMAGE, *flags]

        def stop():
            run(["docker", "stop", name], env)
    else:
        command = [ENGINE_PYTHON, str(ENGINE / "serve.py"), "--index-dir", str(index), *flags]
    with process(command, env, stop=stop, cwd=index.parent):
        client = EngineClient(url)
        client.wait_for_health(startup_timeout=120)
        yield client, url


@unittest.skipUnless(QDRANT and (MODEL or IMAGE), "requires Qdrant and a local Contriever or Wikontic image")
class WikonticStackTest(unittest.TestCase):
    def test_build_reopen_infer_evaluate_and_check_bundle(self):
        with TemporaryDirectory(prefix="wikontic-api-") as directory, provider() as stub:
            out = Path(directory)
            dataset = copytree(DATASET, out / DATASET.name)
            (dataset / "agent_description.txt").write_text(AGENT_DESCRIPTION + "\n", encoding="utf-8")
            index = out / "index"
            index.mkdir()
            storage = out / "qdrant_storage" / "corpus"
            env = {
                **os.environ,
                "PYTHONPATH": str(ROOT),
                "WIKONTIC_BASE_URL": f"http://127.0.0.1:{stub.server_port}/v1",
                "WIKONTIC_API_KEY": "fixture",
                "WIKONTIC_MODEL": "fixture-build",
                "ANSWER_MODEL": "fixture-answer",
                "HF_HUB_OFFLINE": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
            env.pop("WIKONTIC_QDRANT_API_KEY", None)
            if MODEL:
                env["HF_MODEL_PATH"] = MODEL
            cli = [sys.executable, "-m", "natural_rag_evals"]
            data = ["--dataset-path", str(dataset)]
            answers_dir = out / "results" / DATASET.name / "answers"
            with qdrant(storage) as qdrant_url:
                env["WIKONTIC_QDRANT_URL"] = qdrant_url
                with engine(index, env) as (client, url):
                    self.assertEqual(client.health()["state"], "empty")
                    run([*cli, "index", *data, "--url", url], env)
                    health = client.health()
                    self.assertEqual(health["state"], "ready")
                self.assertEqual(set(stub.calls), {"fixture-build"})
            before = len(stub.calls)
            manifest = (index / "manifest.json").read_bytes()
            prefix = json.loads(manifest)["collection_prefix"]
            (out / "manifest.json").write_text(json.dumps({
                "run_id": "corpus", "collection_prefix": prefix, "mode": "dynamic", "scope": "corpus",
            }))
            run([
                sys.executable, str(ENGINE / "analysis/validate_index.py"), "--bundle", str(out),
                "--qdrant-bin", QDRANT,
            ], env, cwd=out)
            self.assertEqual(len(stub.calls), before)
            with qdrant(storage) as qdrant_url:
                env["WIKONTIC_QDRANT_URL"] = qdrant_url
                with engine(index, env) as (client, url):
                    self.assertEqual(client.health(), health)
                    self.assertEqual(len(stub.calls), before)
                    run([*cli, "infer", *data, "--answers-dir", str(answers_dir), "--url", url, "--startup-timeout", "120"], env)
                self.assertEqual(set(stub.calls[before:]), {"fixture-answer"})
            self.assertFalse(stub.errors, stub.errors)
            self.assertEqual((index / "manifest.json").read_bytes(), manifest)
            results = out / "results" / DATASET.name
            for number, (subject, (relation, obj)) in enumerate(FACTS.items()):
                path = results / "answers" / f"{number}.json"
                record = json.loads(path.read_text())
                self.assertEqual(record["answer"], f"The {subject} {relation} {obj}.")
                context = record["extra"]
                self.assertIn(f"{subject} — {relation} — {obj}", context["context"])
