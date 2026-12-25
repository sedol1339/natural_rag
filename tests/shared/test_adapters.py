"""Shared adapter contracts without model calls."""

from argparse import Namespace
from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from components import agent, bm25, dense
from components.passages_api import answer_params
from components.retrieval.arguments import QWEN_QUERY_PREFIX
from natural_rag.rest_api_rag.server import APIError, require_question


class AdapterTest(unittest.TestCase):
    def test_index_lock_released_on_shutdown_and_failed_startup(self):
        opts = Namespace(index_dir=Path(self.enterContext(TemporaryDirectory())),
                         host="127.0.0.1", port=0, no_description=False,
                         openai_base_url="http://localhost/v1", openai_api_key="test")
        with bm25.BM25Server(opts):
            with self.assertRaises(BlockingIOError):
                dense.DenseServer((opts.host, 0), opts.index_dir, opts)
        with patch.object(bm25.BM25Server, "server_bind", side_effect=OSError("bind failed")):
            with self.assertRaisesRegex(OSError, "bind failed"):
                bm25.BM25Server(opts)
        with bm25.BM25Server(opts) as server:
            self.assertEqual(server.health()["state"], "empty")

    def test_question_and_passage_params(self):
        manifest = {"index_id": "current"}
        with self.assertRaises(APIError) as error:
            require_question({"index_id": "stale", "question": ""}, manifest)
        self.assertEqual(error.exception.status, 409)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            require_question({"index_id": "current", "question": " "}, manifest)
        self.assertEqual(answer_params({}, 5), (5, False))
        self.assertEqual(answer_params({"top_k": 2, "debug": True}, 5), (2, True))
        for params in (None, {"top_k": True}, {"top_k": 0}, {"debug": 1}, {"unknown": 1}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                answer_params(params, 5)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test"}, clear=True)
    def test_cli_defaults(self):
        for module, name, flags in (
            (bm25, "BM25Server", []),
            (dense, "DenseServer", ["--embed-model", "Qwen/Qwen3-Embedding-0.6B"]),
            (agent, "AgentServer", ["--tools", "bash"]),
        ):
            with self.subTest(name=name), patch.object(module, name) as server:
                with patch.object(module, "run_server", side_effect=lambda create: create()):
                    module.main(["--index-dir", "/index", *flags])
                options = server.call_args.args[-1]
                self.assertEqual((options.chunk_size, options.chunk_overlap), (512, 64))
                if module is agent:
                    self.assertEqual((options.max_steps, options.max_calls, options.min_calls), (16, 24, 0))
                    self.assertEqual(options.tools, ["bash"])
                else:
                    self.assertEqual(options.top_k, 10)
                    self.assertEqual(options.answer_model, "gpt-4o-mini")
                if module is dense:
                    self.assertEqual(options.embed_api_key, "test")
                    self.assertEqual(options.embed_query_prefix, QWEN_QUERY_PREFIX)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test"}, clear=True)
    def test_cli_limits(self):
        for module, flags, message in (
            (bm25, ["--chunk-size", "64"], "chunk overlap"),
            (dense, ["--chunk-size", "64"], "chunk overlap"),
            (agent, ["--tools", "bash", "--min-calls", "25"], "--min-calls"),
            (agent, ["--tools", "bash", "--bm25-search"], "--bm25-dir"),
        ):
            with self.subTest(flags=flags), redirect_stderr(StringIO()) as errors:
                with patch.object(module, "run_server"), self.assertRaises(SystemExit) as error:
                    module.main(["--index-dir", "/index", *flags])
                self.assertEqual(error.exception.code, 2)
                self.assertIn(message, errors.getvalue())
