import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from natural_rag.serve_models import vllm_timing
from natural_rag.serve_models.__main__ import Proxy
from natural_rag.serve_models.client import logged_first_token
from natural_rag.serve_models.recorder import write_record


class FirstTokenTest(unittest.TestCase):
    def test_openrouter_metadata_in_completion_and_log(self):
        calls = []

        def respond(request):
            calls.append(request.method)
            self.assertEqual(request.headers["Authorization"], "Bearer upstream")
            if request.method == "POST":
                return httpx.Response(200, json={"id": "gen-test", "choices": [
                    {"message": {"content": "answer"}}]})
            self.assertEqual(request.url.path, "/api/v1/generation")
            self.assertEqual(request.url.params["id"], "gen-test")
            if calls.count("GET") == 1:
                return httpx.Response(404)
            return httpx.Response(200, json={"data": {"latency": 0, "generation_time": 2}})

        with TemporaryDirectory() as root, patch.dict(os.environ, LLM_PROXY_PORT="0", LLM_PROXY_ROOT=root,
                LLM_PROXY_CACHE_PATH="", OPENROUTER_PROXY=""):
            os.environ.pop("LLM_PROXY_OPENROUTER_TTFT", None)
            with Proxy() as proxy:
                self.assertFalse(proxy.openrouter_ttft)
                proxy.openrouter_ttft = True
                proxy.clients["openrouter"].close()
                proxy.clients["openrouter"] = httpx.Client(transport=httpx.MockTransport(respond))
                proxy.register(dict(model="test", backend="openrouter", api_key="upstream"))
                proxy.recorder.switch("infer/0/raw")
                thread = Thread(target=proxy.serve_forever)
                thread.start()
                try:
                    with httpx.Client(base_url=f"http://127.0.0.1:{proxy.server_port}", trust_env=False) as client:
                        with patch("natural_rag.serve_models.__main__.sleep") as retry_wait:
                            response = client.post("/v1/chat/completions", json={"model": "test"})
                            retry_wait.assert_called_once_with(2)
                        response.raise_for_status()
                        metrics = response.json()["metrics"]
                        self.assertEqual(metrics["time_to_first_token_ms"], 0)
                        self.assertEqual(metrics["openrouter_latency_ms"], 0)
                        self.assertEqual(metrics["openrouter_generation_time_ms"], 2)
                        proxy.recorder.switch(None)
                        with patch.dict(os.environ, LLM_PROXY_URL="proxy"), patch(
                                "natural_rag.serve_models.client.set_directory"):
                            self.assertEqual(logged_first_token(0, "answer"), metrics["first_token_at"])
                        proxy.openrouter_ttft = False
                        response = client.post("/v1/chat/completions", json={"model": "test"})
                        self.assertNotIn("metrics", response.json())
                        self.assertEqual(calls, ["POST", "GET", "GET", "POST"])
                finally:
                    proxy.shutdown()
                    thread.join()
                    proxy.recorder.pool.shutdown()
                    for client in proxy.clients.values():
                        client.close()

    def test_first_content_timestamp_is_forwarded(self):
        build = vllm_timing.with_first_token(lambda stats, count, **kw: SimpleNamespace(**kw))
        metrics = build(SimpleNamespace(first_token_ts=1), 2, first_content_token_ts=2)
        self.assertEqual(metrics.first_content_token_ts, 2)
        self.assertTrue(metrics.first_token_at.endswith("+00:00"))

    def test_engine_clock_to_utc(self):
        build = vllm_timing.with_first_token(lambda stats, count: SimpleNamespace())
        with patch.object(vllm_timing, "time", time=lambda: 100, monotonic=lambda: 25):
            metrics = build(SimpleNamespace(first_token_ts=22.5), 10)
            self.assertFalse(hasattr(build(None, 1), "first_token_at"))
            self.assertFalse(hasattr(build(SimpleNamespace(first_token_ts=0), 0), "first_token_at"))
        self.assertEqual(metrics.first_token_at, "1970-01-01T00:01:37.500000+00:00")

    @patch("natural_rag.serve_models.client.set_directory")
    def test_only_unique_final_message(self, drain):
        with TemporaryDirectory() as root, patch.dict(os.environ, LLM_PROXY_URL="proxy", LLM_PROXY_ROOT=root):
            directory = Path(root) / "infer/4/raw"
            for i, text in enumerate(["plan", "answer", "answer"]):
                body = dict(choices=[dict(message=dict(content=text))], metrics=dict(first_token_at=str(i)))
                write_record(directory, dict(sequence=i, request_id="test", backend="local",
                                              response=dict(status=200, body=body)))
                self.assertEqual(logged_first_token(4, "answer"), "1" if i == 1 else None)
            drain.assert_called_with(None)

    @patch("natural_rag.serve_models.client.set_directory")
    def test_replayed_response_has_no_first_token_time(self, _drain):
        with TemporaryDirectory() as root, patch.dict(os.environ, LLM_PROXY_URL="proxy", LLM_PROXY_ROOT=root):
            directory = Path(root) / "infer/4/raw"
            body = dict(choices=[dict(message=dict(content="answer"))], metrics=dict(first_token_at="1"))
            write_record(directory, dict(sequence=1, request_id="test", backend="local", cache_hit=True,
                                         response=dict(status=200, body=body)))
            self.assertIsNone(logged_first_token(4, "answer"))
