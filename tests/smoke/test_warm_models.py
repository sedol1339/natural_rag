import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

from natural_rag.serve_models.__main__ import Proxy
from natural_rag.serve_models.warm import checkout_revision


class WarmModelsTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory)
        self.enterContext(patch.dict("os.environ", LLM_PROXY_PORT="0", LLM_PROXY_ROOT="",
                                     LLM_PROXY_CACHE_PATH=str(self.root / "cache.sqlite3"), OPENROUTER_PROXY=""))
        self.enterContext(patch("natural_rag.serve_models.warm.checkout_revision", return_value="revision"))
        self.enterContext(patch("natural_rag.serve_models.__main__.checkout_revision", return_value="revision"))
        self.fingerprint = self.enterContext(
            patch("natural_rag.serve_models.warm.runtime_fingerprint", return_value="runtime")
        )
        self.proxy = self.enterContext(Proxy())
        self.proxy.clients["local"].close()
        self.requests = []
        self.healthy = True
        self.proxy.clients["local"] = httpx.Client(transport=httpx.MockTransport(self.respond))
        self.addCleanup(self.close_pool)
        self.specs = [
            dict(model="Qwen4-35B-A3B", path=directory, port=8001, gpus="0", backend="local", qwen4=True),
            dict(model="gte-multilingual-base", path=directory, port=8002, gpus="0", backend="local"),
        ]

    def close_pool(self):
        self.proxy.recorder.pool.shutdown()
        for client in self.proxy.clients.values():
            client.close()

    def respond(self, request):
        if request.method == "GET":
            return httpx.Response(200 if self.healthy else 503)
        self.requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})

    def plan(self, job, *, reuse=False):
        return dict(root=str(self.root / job), revision="revision", job=job, models=self.specs, reuse=reuse)

    def start(self):
        self.proxy.warm_start(self.plan("first"))

        def launch(spec, *_):
            return SimpleNamespace(spec=spec, port=spec.port, key="unused", process=Mock(poll=lambda: None),
                                   stop=Mock())

        with patch("natural_rag.serve_models.__main__.LocalModel.launch", side_effect=launch):
            for spec in self.specs:
                self.proxy.register(spec)

    def test_missing_git_disables_warm_admission(self):
        with patch("natural_rag.serve_models.warm.subprocess.run", side_effect=FileNotFoundError):
            self.assertIsNone(checkout_revision())

    def test_requires_released_exact_healthy_unexpired_models(self):
        self.start()
        next_run = self.plan("second", reuse=True)
        with self.assertRaisesRegex(ValueError, "No matching healthy released"):
            self.proxy.warm_start(next_run)
        self.proxy.release(self.plan("first"))
        with self.assertRaisesRegex(ValueError, "exact checkout revision"):
            self.proxy.warm_start({**next_run, "revision": "new-commit"})
        different = [{**self.specs[0], "args": ["--max-model-len", "8192"]}, self.specs[1]]
        with self.assertRaisesRegex(ValueError, "No matching healthy released"):
            self.proxy.warm_start({**next_run, "models": different})
        self.fingerprint.return_value = "new-runtime"
        with self.assertRaisesRegex(ValueError, "No matching healthy released"):
            self.proxy.warm_start(next_run)
        self.fingerprint.return_value = "runtime"
        self.healthy = False
        with self.assertRaisesRegex(ValueError, "No matching healthy released"):
            self.proxy.warm_start(next_run)
        self.healthy = True
        self.proxy.warm_run.expires_at = 0
        with self.assertRaisesRegex(ValueError, "No matching healthy released"):
            self.proxy.warm_start(next_run)
        models = tuple(self.proxy.local_models.values())
        self.proxy.service_actions()
        self.assertFalse(self.proxy.local_models)
        self.assertIsNone(self.proxy.warm_run)
        for instance in models:
            instance.stop.assert_called_once()

    def test_reuse_preserves_response_cache_and_separates_apc_and_archives(self):
        self.start()
        models = self.proxy.local_models.copy()
        self.proxy.recorder.switch("infer/0/raw")
        thread = Thread(target=self.proxy.serve_forever)
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{self.proxy.server_port}", trust_env=False) as client:
                body = {"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": "prompt"}]}

                def chat(payload):
                    client.post("/v1/chat/completions", json=payload).raise_for_status()

                chat(body)
                chat({**body, "max_tokens": 25})
                self.proxy.release(self.plan("first"))
                self.proxy.warm_start(self.plan("second", reuse=True))
                self.assertEqual(self.proxy.local_models, models)
                self.proxy.recorder.switch("infer/0/raw")
                chat(body)
                chat({**body, "max_tokens": 50})
                self.proxy.recorder.switch(None)
        finally:
            self.proxy.shutdown()
            thread.join()
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(self.requests[0]["cache_salt"], self.requests[1]["cache_salt"])
        self.assertNotEqual(self.requests[0]["cache_salt"], self.requests[2]["cache_salt"])

        for job, cached in [("first", False), ("second", True)]:
            records = sorted((self.root / job / "infer/0/raw").glob("*.gz"))
            self.assertEqual(len(records), 2)
            payload = json.loads(gzip.decompress(records[0].read_bytes()))
            self.assertEqual(payload["request"]["body"], body)
            self.assertEqual(payload["cache_hit"], cached)
            self.assertEqual(payload.get("isolated_apc", False), not cached)
