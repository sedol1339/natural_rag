"""Exercise the shared CLI with RAGU and a fixed OpenAI-compatible provider."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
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
ENGINE = ROOT / "engines/ragu"
ENGINE_PYTHON = os.environ.get(
    "NATURAL_RAG_RAGU_PYTHON", str(ENGINE / ".venv/bin/python"),
)
DATASET = ROOT / "tests/fixtures/demo"
AGENT_DESCRIPTION = "Answer questions about the observatory and its garden. {{ literal }}"
AMBIGUOUS_QUESTION = "When does it open?"
ANSWERS = {
    "When does the observatory open?": "The observatory opens at dusk.",
    "When does the garden close?": "The garden closes at sunset.",
}


@contextmanager
def provider():
    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        server.calls = []
        server.errors = []
        server.fail_next_completion = False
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
    image = os.environ.get("NATURAL_RAG_RAGU_IMAGE")
    if not image:
        return [
            ENGINE_PYTHON, str(ENGINE / "serve.py"), "--index-dir", str(index), "--port", str(port),
        ], None
    name = f"ragu-test-{uuid4().hex[:12]}"
    variables = (
        "OPENAI_BASE_URL", "EMBED_BASE_URL", "OPENAI_API_KEY", "LLM_MODEL", "EMBED_MODEL",
        "EMBEDDING_DIM", "DECISION_MODEL_NAME", "OPENAI_RATE_MIN_DELAY",
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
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
        "--host", "127.0.0.1", "--port", str(port),
    ], name


@contextmanager
def api_server(index, env, cwd, *server_args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command, container = server_command(index, port)
    command.extend(server_args)
    url = f"http://127.0.0.1:{port}"
    with TemporaryDirectory() as logs:
        log = Path(logs) / "server.log"
        with log.open("w") as output:
            process = subprocess.Popen(command, env=env, cwd=cwd, stdout=output, stderr=output)
            try:
                client = EngineClient(url)
                client.wait_for_health(startup_timeout=60)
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


def model_output(request):
    messages = request["messages"]
    prompt = messages[-1]["content"]
    schema = request.get("response_format", {}).get("json_schema", {}).get("name")
    question = next((q for q in ANSWERS if q in prompt), None)
    if schema in ("RewriteQuery", "QueryPlan") and AMBIGUOUS_QUESTION in prompt:
        if messages[0]["role"] != "system" or AGENT_DESCRIPTION not in messages[0]["content"]:
            raise ValueError("expected agent description in the search instructions")
        question = next(iter(ANSWERS))
    if schema == "RewriteQuery" and question:
        return json.dumps({"query": f"{question} (in this guide)"})
    if schema == "QueryPlan" and question:
        return json.dumps({"subqueries": [{"id": "q1", "query": question, "depends_on": [], "intent": None}]})
    event, time, relation = (
        ("Observatory opening", "Dusk", "START_TIME") if "The observatory opens at dusk." in prompt
        else ("Garden closing", "Sunset", "END_TIME")
    )
    if schema == "EntitiesExtractionModel":
        return json.dumps({"entities": [
            {"entity_name": event, "entity_type": "EVENT", "description": event},
            {"entity_name": time, "entity_type": "TIME", "description": time},
        ]})
    if schema == "RelationsExtractionModel":
        return json.dumps({"relations": [{
            "source_entity": event, "target_entity": time, "relation_type": relation,
            "description": f"{event} at {time}.", "relationship_strength": 5,
        }]})
    if request.get("logprobs"):
        return "Y"
    if schema is None and question:
        if messages[0] != {"role": "system", "content": AGENT_DESCRIPTION}:
            raise ValueError("expected the literal agent description in the answer prompt")
        answer = ANSWERS[question]
        if answer not in "\n".join(message["content"] for message in messages):
            raise ValueError(f"expected answer evidence in context: {answer}")
        return f"Thought: The source gives the time.\nAnswer: {answer}"
    raise ValueError(f"unexpected chat format {schema!r} for {prompt[-300:]!r}")


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, request))
        if self.path == "/v1/embeddings":
            data = [
                {"index": i, "object": "embedding", "embedding": [1.0, 0.1, 0.1]
                 if any(word in text.lower() for word in ("observatory", "dusk")) else [0.1, 1.0, 0.1]}
                for i, text in enumerate(request["input"])
            ]
            result = {"object": "list", "model": request["model"], "data": data}
        elif self.path == "/v1/chat/completions":
            if self.server.fail_next_completion:
                self.server.fail_next_completion = False
                self.send_error(400, "injected provider failure")
                return
            try:
                output = model_output(request)
            except ValueError as exc:
                self.server.errors.append(str(exc))
                self.send_error(400, str(exc))
                return
            choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": output}}
            if request.get("logprobs"):
                choice["logprobs"] = {"content": [{
                    "token": "Y", "logprob": math.log(0.9), "top_logprobs": [
                        {"token": token, "logprob": math.log(mass)} for token, mass in (("Y", 0.9), ("N", 0.1))
                    ],
                }]}
            result = {"id": "fixture", "object": "chat.completion", "created": 0,
                      "model": request["model"], "choices": [choice]}
        else:
            self.send_error(404)
            return
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class RAGUAPITest(unittest.TestCase):
    def test_build_reopen_infer_replay_and_evaluate(self):
        with TemporaryDirectory(prefix="ragu-api-") as directory, provider() as stub:
            cwd = Path(directory)
            endpoint = f"http://127.0.0.1:{stub.server_port}/v1"
            env = {
                **os.environ,
                "PYTHONPATH": str(ROOT),
                "OPENAI_BASE_URL": endpoint,
                "EMBED_BASE_URL": endpoint,
                "OPENAI_API_KEY": "fixture",
                "LLM_MODEL": "fixed-llm",
                "BUILDER_MODEL_NAME": "fixed-llm",
                "ASSISTANT_MODEL_NAME": "fixed-llm",
                "DECISION_MODEL_NAME": "fixed-decision",
                "EMBED_MODEL": "fixed-embedder",
                "EMBEDDING_MODEL_NAME": "fixed-embedder",
                "EMBEDDING_DIM": "3",
                "OPENAI_RATE_MIN_DELAY": "0",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            }
            env.pop("LLM_CACHE", None)
            env.pop("LLM_DEBUG_CACHE", None)
            cli = [sys.executable, "-m", "natural_rag_evals"]
            dataset = copytree(DATASET, cwd / DATASET.name)
            (dataset / "agent_description.txt").write_text(AGENT_DESCRIPTION + "\n", encoding="utf-8")
            data = ["--dataset-path", str(dataset)]
            index = cwd / "index"
            index.mkdir()
            with api_server(index, env, cwd, "--index-params", '{"simple_chunk_size":1024}',
                            "--query-params", '{"save_context":false}') as (client, url):
                self.assertEqual(client.health()["state"], "empty")
                with self.assertRaisesRegex(EngineHTTPError, "simple_chunk_size"):
                    client.build([], {"simple_chunk_size": False})
                with self.assertRaisesRegex(EngineHTTPError, "HTTP 400: agent_description"):
                    client.build([], {}, agent_description=" ")
                built = json.loads(run(
                    [*cli, "index", *data, "--url", url], env, cwd,
                ).stdout)
                self.assertEqual(built["count"], 2)
                self.assertEqual(client.health()["params"]["simple_chunk_size"], 1024)
                self.assertGreater(built["index_seconds"], 0)
                with self.assertRaises(EngineHTTPError):
                    client.build([], {})
                self.assertEqual(
                    json.loads((index / "manifest.json").read_text())["agent_description"],
                    AGENT_DESCRIPTION,
                )
                response = client.answer(built["index_id"], AMBIGUOUS_QUESTION, {})
                self.assertNotIn("context", response)
                override = client.answer(built["index_id"], AMBIGUOUS_QUESTION, {"save_context": True})
                self.assertIn("context", override)
                self.assertIn(ANSWERS[next(iter(ANSWERS))], response["answer"])
                previous_id = built["index_id"]
                stale = index / "partial" / "nested"
                stale.mkdir(parents=True)
                built = json.loads(run([*cli, "index", *data, "--url", url], env, cwd).stdout)
                self.assertNotEqual(built["index_id"], previous_id)
                self.assertFalse((index / "partial").exists())
                self.assertTrue((index / ".done").is_file())
                with self.assertRaisesRegex(EngineHTTPError, "index_id"):
                    client.answer(previous_id, AMBIGUOUS_QUESTION, {})
            index_id = built["index_id"]
            decision = {
                "query_engine": "decision", "always_answer": True, "reason_first": True,
                "decision_options": {"select_hops": 1, "select_pool_chunks": 30, "select_threshold": 0.1},
            }
            calls_before_restart = len(stub.calls)
            with api_server(index, env, cwd) as (client, url):
                self.assertEqual(client.health()["index_id"], index_id)
                self.assertEqual(len(stub.calls), calls_before_restart)
                question = next(iter(ANSWERS))
                with self.assertRaisesRegex(EngineHTTPError, "index_id"):
                    client.answer("foreign-index", question, {})
                with self.assertRaisesRegex(EngineHTTPError, "unknown decision_options.*typo"):
                    client.answer(index_id, question, decision | {"decision_options": {"typo": 1}})
                stub.fail_next_completion = True
                with self.assertRaisesRegex(EngineHTTPError, "RAGU answer failed"):
                    client.answer(index_id, question, {})
                for mode in ("local", "naive", "query_plan", "query_plan_decision"):
                    options = {"query_engine": mode, "reason_first": True}
                    response = client.answer(index_id, AMBIGUOUS_QUESTION, options)
                    self.assertEqual(response["answer"], ANSWERS[question], mode)
                    self.assertTrue(response["context"]["context"], mode)
                    if mode == "query_plan_decision":
                        self.assertGreater(response["context"]["metrics"]["decision_usage"]["calls"], 0)
                debug_options = {
                    "query_engine": "decision", "decision_stub": "cosine",
                    "reason_first": True, "save_context": False, "debug": True,
                }
                response = client.answer(index_id, question, debug_options)
                self.assertEqual(set(response), {"answer", "debug"})
                self.assertEqual(response["answer"], ANSWERS[question])
                self.assertIn(ANSWERS[question], "".join(response["debug"]["fragments"]))
                self.assertGreaterEqual(response["debug"]["answer_seconds"], 0)
                self.assertIn("timing", response["debug"]["metrics"])
                debug_output = cwd / "debug"
                run([
                    *cli, "infer", *data, "--url", url, "--answers-dir", str(debug_output / DATASET.name / "answers"),
                    "--params", json.dumps(debug_options), "--limit-questions", "1",
                ], env, cwd)
                debug_answers = debug_output / DATASET.name / "answers"
                self.assertTrue((debug_answers / "0.debug.json").is_file())
                self.assertFalse((debug_answers / "0.context.json").exists())
                before_decision = len(stub.calls)
                output = cwd / "decision"
                run([
                    *cli, "infer", *data, "--url", url, "--answers-dir", str(output / DATASET.name / "answers"),
                    "--params", json.dumps(decision),
                ], env, cwd)
            answers = output / DATASET.name / "answers"
            for i, expected in enumerate(ANSWERS.values()):
                self.assertEqual((answers / f"{i}.txt").read_text().strip(), expected)
                saved = json.loads((answers / f"{i}.context.json").read_text())
                self.assertEqual(saved["search_query"], f"{list(ANSWERS)[i]} (in this guide)")
                self.assertIn(expected, "".join(saved["context"]))
                self.assertGreater(saved["context_tokens"], 0)
                self.assertGreater(saved["answer_seconds"], 0)
                self.assertIn("timing", saved["metrics"])
                self.assertIn("Thought:", saved["raw_answer"])
            decisions = [request for _, request in stub.calls[before_decision:] if request.get("logprobs")]
            self.assertTrue(decisions)
            calib = cwd / "calib.jsonl"
            calib.write_text("".join(json.dumps({
                "messages": request["messages"], "mass_y": math.exp(math.log(0.9)),
                "mass_n": math.exp(math.log(0.1)),
            }) + "\n" for request in decisions))
            verdict = cwd / "replay.json"
            run([
                ENGINE_PYTHON, str(ENGINE / "analysis/replay_decisions.py"),
                *data, "--calib", str(calib), "--reference-dir", str(answers),
                "--index-dir", str(index / "storage"), "--ids", "0-1",
                "--select-hops", "1", "--embed-base-url", endpoint, "--embedding-model-name", "fixed-embedder",
                "--embedding-dim", "3", "--no-pin-seed-hop", "--out", str(verdict),
            ], env, cwd)
            replayed = json.loads(verdict.read_text())
            self.assertEqual(set(replayed), {"0", "1"})
            for result in replayed.values():
                self.assertEqual(result["verdict"], "match")
                self.assertEqual(result["missing_prompts"], 0)
                self.assertTrue(result["seed_entities_equal"])
                self.assertTrue(result["selection_equal"])
            self.assertFalse(stub.errors, stub.errors)
            self.assertFalse(
                [request for _, request in stub.calls[calls_before_restart:]
                 if request.get("response_format", {}).get("json_schema", {}).get("name", "").endswith("ExtractionModel")]
            )

            # Missing upstream files can be treated as empty stores. HTTP catches
            # them at startup using the persisted manifest.
            (index / "storage" / "vdb_chunk.json").unlink()
            command, _ = server_command(index, 0)
            corrupt = subprocess.run(command, env=env, cwd=cwd, text=True, capture_output=True, timeout=60)
            self.assertNotEqual(corrupt.returncode, 0)
            self.assertIn("missing RAGU index files", corrupt.stderr)


if __name__ == "__main__":
    unittest.main()
