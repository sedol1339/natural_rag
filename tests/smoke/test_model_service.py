"""Exercise the actual Bash client and daemon without GPU or paid requests."""

import gzip
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import httpx

from natural_rag.serve_models.client import recording


FAKE = """#!/usr/bin/env python3
from http.server import BaseHTTPRequestHandler, HTTPServer
import json, os, sys, time
from pathlib import Path
args = sys.argv
llama = Path(args[0]).name == 'docker'
if llama and args[1] != 'run':
    sys.exit(0)
if llama:
    assert args[args.index('--model') + 1] == '/models/shared.gguf'
name_arg = '--alias' if llama else '--served-model-name'
name = args[args.index(name_arg) + 1]
if name == 'long-context':
    assert '--enable-per-request-metrics' in args
    assert args[args.index('--middleware') + 1] == 'natural_rag.serve_models.vllm_timing.FirstTokenMiddleware'
    assert os.environ['VLLM_USE_RUST_FRONTEND'] == '0'
    assert os.environ['PYTHONPATH'].split(os.pathsep)[0] == os.environ['QWEN4_VLLM_PACKAGES']
elif not llama:
    assert os.environ['QWEN4_VLLM_PACKAGES'] not in os.environ['PYTHONPATH'].split(os.pathsep)
Path(name).write_text(str(os.getpid()))
if name == 'broken':
    sys.exit(1)
if name == 'slow':
    time.sleep(120)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != '/health':
            key = os.environ['LLAMA_API_KEY' if llama else 'VLLM_API_KEY']
            assert self.headers['Authorization'] == 'Bearer ' + key
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": name}], "gpu": os.environ["CUDA_VISIBLE_DEVICES"]}).encode())

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert request['model'] == name
        if request.get('prompt') == 'retry' and not Path('retried').exists():
            Path('retried').touch()
            self.send_error(429)
            return
        if llama:
            assert request['cache_prompt'] is False
        if self.path == '/v1/chat/completions' and name == 'embedder':
            self.send_error(404)
            return
        if self.path in ('/v1/chat/completions', '/v1/rerank') or 'input' in request:
            with Path(f'{name}.warmup').open('a') as log:
                print(self.path, file=log)
            if name == 'slow-warmup':
                time.sleep(120)
        self.do_GET()

HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Handler).serve_forever()
"""


class ModelServiceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "nightly").mkdir()
        binary = self.root / "vllm"
        binary.write_text(FAKE)
        binary.chmod(0o700)
        (self.root / "docker").symlink_to(binary)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.env = dict(os.environ, XDG_RUNTIME_DIR=tmp.name, LLM_PROXY_PORT=str(port),
                        QWEN4_VLLM_PACKAGES=str(self.root / "nightly"),
                        VLLM_BIN=str(binary), PYTHONPATH=str(Path.cwd()), LLM_MODEL_PATH=tmp.name, EMBEDDING_MODEL_PATH=tmp.name,
                        OUTPUT_DIR=tmp.name, OPENROUTER_KEY="dummy", LLM_PROXY_ROOT="",
                        LLM_PROXY_CACHE_PATH="",
                        PATH=os.pathsep.join((tmp.name, str(Path(sys.executable).parent), os.environ["PATH"])))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.env["LLM_PORT"] = str(sock.getsockname()[1])
        self.client = httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False)
        self.addCleanup(self.client.close)
        self.start_proxy()
        self.addCleanup(self.shutdown)

    def start_proxy(self):
        self.server = subprocess.Popen(
            [sys.executable, "-m", "natural_rag.serve_models"],
            cwd=self.root, env=self.env, stderr=subprocess.DEVNULL,
        )
        self.wait_file(f"natural-rag-models-{self.env['LLM_PROXY_PORT']}.key")

    def wait_file(self, name):
        for _ in range(100):
            if (self.root / name).exists():
                return int((self.root / name).read_text()) if not name.endswith(".key") else None
            time.sleep(.05)
        self.fail(f"Missing {name}")

    def shutdown(self):
        self.server.terminate()
        self.server.wait(timeout=15)

    def shell(self, command, success=True):
        result = subprocess.run(["bash", "-ec", "source runs/common.sh; " + command],
                                env=self.env, capture_output=True, timeout=15)
        self.assertEqual(result.returncode == 0, success, result.stderr)

    def assert_stopped(self, pid):
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_start_without_unit(self):
        self.shutdown()
        self.env["XDG_CONFIG_HOME"] = str(self.root)
        self.env["XDG_CACHE_HOME"] = str(self.root / "cache")
        self.env.pop("LLM_PROXY_CACHE_PATH", None)
        cache_path = self.root / "cache" / "natural-rag" / "model-cache.sqlite3"
        common = Path("runs/common.sh").resolve()
        (self.root / "natural_rag").symlink_to(Path("natural_rag").resolve())

        def start():
            subprocess.run(["bash", "-ec", 'source "$1" && start_llm_proxy', "test", str(common)],
                           cwd=self.root, env=self.env, timeout=25, check=True)
            return self.client.get("/admin/health").json()["pid"]

        pid = start()
        try:
            self.assertTrue(cache_path.is_file())
            self.assertEqual(start(), pid)
        finally:
            os.kill(pid, signal.SIGTERM)
            for _ in range(100):
                if not list(self.root.glob("natural-rag-models-*.key")):
                    break
                time.sleep(.05)
            else:
                self.fail("Daemon did not stop")

    def test_reranker_warmup_and_recording(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.env["RERANKER_PORT"] = str(sock.getsockname()[1])
        self.env["RERANKER_MODEL_PATH"] = str(self.root)
        self.shell("serve_models vllm Qwen3-Reranker-0.6B-BF16 --alias reranker")
        self.assertEqual((self.root / "reranker.warmup").read_text().splitlines(), ["/v1/rerank"])
        request = {"model": "reranker", "query": "question", "documents": ["passage"]}
        with patch.dict(os.environ, LLM_PROXY_URL=str(self.client.base_url).rstrip("/"),
                        LLM_PROXY_ROOT=str(self.root / "requests")):
            with recording("infer", directory="infer/0/raw"):
                self.assertEqual(self.client.post("/v1/rerank", json=request).status_code, 200)
        log, = (self.root / "requests/infer/0/raw").glob("*.json.gz")
        with gzip.open(log, "rt") as file:
            record = json.load(file)
        self.assertEqual(record["endpoint"], "/v1/rerank")
        self.assertEqual(record["request"]["body"], request)
        self.assertEqual(record["response"]["status"], 200)

    def test_qwen4_alias_with_timing(self):
        self.shell("serve_models vllm Qwen4-35B-A3B-FP8 --alias long-context")
        self.wait_file("long-context")

    def test_local_presets(self):
        for name in ("Qwen3.6-35B-A3B", "gte-multilingual-base"):
            (self.root / name).mkdir()
        with socket.socket() as llm, socket.socket() as embed:
            llm.bind(("127.0.0.1", 0))
            embed.bind(("127.0.0.1", 0))
            self.env.update(MODELS_DIR=str(self.root), LLM_PORT=str(llm.getsockname()[1]),
                            EMBEDDING_PORT=str(embed.getsockname()[1]))
        self.shell("unset LLM_MODEL_PATH EMBEDDING_MODEL_PATH; "
                   "serve_models vllm Qwen3.6-35B-A3B-BF16 --alias answer; "
                   "serve_models vllm gte-multilingual-base-FP16 --alias embedder")
        self.wait_file("answer")
        self.wait_file("embedder")

    def test_lifecycle(self):
        self.assertEqual(self.client.post("/admin/models", json={}).status_code, 403)
        serve = "LLM_GPUS=3 serve_models vllm Qwen3.6-35B-A3B-BF16-thinking --alias test"
        self.shell(serve)
        pid = self.wait_file("test")
        self.shell(serve)
        self.assertEqual(pid, self.wait_file("test"))
        self.assertEqual((self.root / "test.warmup").read_text().splitlines(), ["/v1/chat/completions"])
        self.shell("serve_models vllm Qwen3.6-35B-A3B-BF16 --alias test", False)
        self.shell("OUTPUT_DIR=$OUTPUT_DIR/other serve_models vllm Qwen3.6-35B-A3B-BF16 --alias other", False)
        self.assertEqual(self.client.post("/v1/embeddings", json={"model": "test"}).json()["gpu"], "3")
        self.shell('export JUDGE_MODEL_NAME=ignored; source runs/serve_judge.sh; '
                   'test "$JUDGE_MODEL_NAME" = anthropic/claude-haiku-5.5; '
                   'test "${JUDGE_ARGS[*]}" = "--base-url $LLM_PROXY_URL/v1 --judge-model $JUDGE_MODEL_NAME --concurrency 1"')
        models = self.client.get("/v1/models").json()["data"]
        self.assertEqual({item["id"] for item in models}, {"test", "anthropic/claude-haiku-5.5"})
        self.shell("python -m natural_rag.serve_models.control models/release")
        self.shell("OUTPUT_DIR=$OUTPUT_DIR/other; " + serve)
        self.assertEqual(pid, self.wait_file("test"))
        self.shell("stop_models")
        self.assert_stopped(pid)
        self.assertEqual(self.client.get("/v1/models").json()["data"], [])
        self.shell("serve_models vllm Qwen3.6-35B-A3B-BF16 --alias broken", False)
        self.assert_stopped(self.wait_file("broken"))
        self.shell(serve)
        self.shutdown()
        self.assert_stopped(self.wait_file("test"))

    def test_cancel_startup(self):
        with subprocess.Popen(["bash", "-ec", "source runs/common.sh; serve_models vllm Qwen3.6-35B-A3B-BF16 --alias slow"],
                              env=self.env, stderr=subprocess.DEVNULL) as command:
            pid = self.wait_file("slow")
            self.shell("stop_models")
            self.assertNotEqual(command.wait(timeout=5), 0)
            self.assert_stopped(pid)

    def test_warm_up_embedder(self):
        self.shell("serve_models vllm Qwen3.6-35B-A3B-BF16 --alias embedder")
        self.assertEqual((self.root / "embedder.warmup").read_text().splitlines(), ["/v1/embeddings"])

    def test_proxy_cache_replays_across_restarts_and_runs(self):
        self.shutdown()
        self.env["LLM_PROXY_CACHE_PATH"] = str(self.root / "cache" / "shared.sqlite3")
        self.start_proxy()
        serve = "serve_models vllm Qwen3.6-35B-A3B-BF16-thinking --alias test"
        self.shell(serve)
        chat = {"model": "test", "prompt": "retry"}
        embedding = {"model": "test", "input": "text"}

        def post(endpoint, body):
            return self.client.post("/v1/" + endpoint, json=body)

        self.assertEqual(post("chat/completions", chat).status_code, 429)
        response = post("chat/completions", chat)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(post("embeddings", embedding).status_code, 200)
        self.shutdown()
        self.start_proxy()
        self.shell("OUTPUT_DIR=$OUTPUT_DIR/another-run; " + serve)
        root = self.root / "another-run" / "requests"
        calls = self.root / "test.warmup"
        before = calls.read_text()
        with patch.dict(os.environ, {"LLM_PROXY_URL": str(self.client.base_url).rstrip("/"),
                                     "LLM_PROXY_ROOT": str(root)}):
            with recording("index", directory="index/raw"):
                self.assertEqual(post("chat/completions", chat).content, response.content)
                self.assertEqual(post("embeddings", embedding).status_code, 200)
            self.assertEqual(calls.read_text(), before)
            log, = (root / "index" / "raw").glob("*.json.gz")
            with gzip.open(log) as stream:
                record = json.load(stream)
            self.assertTrue(record["cache_hit"])
            self.assertNotIn("upstream_sent", record["timing_ms"])
            self.assertEqual(post("chat/completions", chat).status_code, 200)
            self.assertEqual(calls.read_text(), before)
            self.assertEqual(post("chat/completions", chat | {"temperature": 0}).status_code, 200)
            self.assertEqual(calls.read_text().splitlines()[len(before.splitlines()):],
                             ["/v1/chat/completions"])

    def test_warm_up_llama(self):
        weights = self.root / "shared.gguf"
        weights.touch()
        self.env["LLM_MODEL_PATH"] = str(weights)
        self.shell("serve_models llamacpp Qwen3.6-35B-A3B-Q4_K_M --alias llama-model")
        self.assertEqual((self.root / "llama-model.warmup").read_text().splitlines(), ["/v1/chat/completions"])

    def test_cancel_warm_up(self):
        with subprocess.Popen(["bash", "-ec", "source runs/common.sh; serve_models vllm Qwen3.6-35B-A3B-BF16 --alias slow-warmup"],
                              env=self.env, stderr=subprocess.DEVNULL) as command:
            pid = self.wait_file("slow-warmup")
            warmup = self.root / "slow-warmup.warmup"
            for _ in range(100):
                if warmup.exists():
                    break
                time.sleep(.05)
            self.assertTrue(warmup.exists())
            self.assertEqual(self.client.get("/v1/models").json()["data"], [])
            self.shell("stop_models")
            self.assertNotEqual(command.wait(timeout=5), 0)
            self.assert_stopped(pid)
