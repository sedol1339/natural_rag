from contextlib import contextmanager
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from threading import Thread, current_thread
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, patch

from natural_rag_evals.rest_api_rag.client import EngineClient, EngineHTTPError


ENGINE = Path(__file__).resolve().parents[2] / "engines/lightrag"
DOCUMENTS = [
    {"id": "a", "title": None, "text": "first", "metadata": {}},
    {"id": "b", "title": None, "text": "second", "metadata": {}},
]


class LightRAGServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(ENGINE), *sys.path]):
            module = runpy.run_path(str(ENGINE / "serve.py"))
        cls.server_class = module["LightRAGServer"]
        cls.index_files = module["INDEX_FILES"]

    def setUp(self):
        self.events = []
        self.settings = SimpleNamespace(
            llm_model="fixed", embed_model="fixed-embed", embedding_dim=3, query_mode="naive",
            llm_cache=False, structured_extraction=False,
        )

    def pipeline_factory(self, index, settings, *, workspace):
        def record(operation, *args):
            self.events.append((current_thread(), operation, *args))

        record("open", workspace)

        def build(documents):
            record("build", [doc.id for doc in documents])
            for name in self.index_files:
                (index / name).write_text("{}")
            statuses = {doc.id: {"status": "processed"} for doc in documents}
            (index / "kv_store_doc_status.json").write_text(json.dumps(statuses))

        def answer(question, *, query_mode, include_context):
            record("answer", question, query_mode, include_context)
            return question, f"context: {question}" if include_context else None

        return SimpleNamespace(
            build_index=build, generate_answer=answer, close=lambda: record("close")
        )

    @contextmanager
    def serve(self, index_dir, factory=None):
        with self.server_class(
            ("127.0.0.1", 0), index_dir, self.settings, "test",
            pipeline_factory=factory or self.pipeline_factory,
        ) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                yield EngineClient(f"http://127.0.0.1:{server.server_port}")
            finally:
                server.shutdown()
                thread.join()

    def test_build_shutdown_reopen_and_answer_on_one_worker_each_time(self):
        with TemporaryDirectory() as directory:
            index = Path(directory)
            with self.serve(index) as client:
                self.assertEqual(client.health()["state"], "empty")
                with self.assertRaisesRegex(EngineHTTPError, "bogus"):
                    client.build(DOCUMENTS, {"bogus": 1})
                self.assertEqual(self.events, [])
                result = client.build(DOCUMENTS, {})
                self.assertEqual(result["count"], 2)
                ready = client.health()
                self.assertEqual(ready["index_id"], result["index_id"])

            worker, *_ = self.events[0]
            self.assertIsNot(worker, current_thread())
            self.assertEqual(self.events, [
                (worker, "open", ""), (worker, "build", ["a", "b"]), (worker, "close"),
            ])
            self.events.clear()

            with self.serve(index) as client:
                self.assertEqual(client.health(), ready)
                for question in ("first", "second"):
                    self.assertEqual(
                        client.answer(result["index_id"], question, {"query_mode": "hybrid"}),
                        {"answer": question, "answer_ready_at": ANY},
                    )
                response = client.answer(
                    result["index_id"], "third", {"query_mode": "hybrid", "debug": True},
                )
                self.assertEqual(response["answer"], "third")
                self.assertEqual(response["extra"]["fragments"], ["context: third"])
                self.assertGreaterEqual(response["extra"]["answer_seconds"], 0)

            worker, *_ = self.events[0]
            self.assertEqual(self.events, [
                (worker, "open", ""), (worker, "answer", "first", "hybrid", False),
                (worker, "answer", "second", "hybrid", False),
                (worker, "answer", "third", "hybrid", True), (worker, "close"),
            ])

            self.settings.embedding_dim = 9
            with self.assertRaisesRegex(ValueError, "different model or answer settings"):
                with self.serve(index):
                    pass

    def test_failed_build_can_be_replaced_after_restart(self):
        def failed_pipeline(index, settings, *, workspace):
            pipeline = self.pipeline_factory(index, settings, workspace=workspace)
            build = pipeline.build_index

            def incomplete(documents):
                build(documents)
                (index / "kv_store_doc_status.json").write_text('{"a": {"status": "failed"}}')

            pipeline.build_index = incomplete
            return pipeline

        with TemporaryDirectory() as directory:
            index = Path(directory)
            with self.serve(index, failed_pipeline) as client:
                with self.assertLogs(level="ERROR"):
                    with self.assertRaisesRegex(EngineHTTPError, "index build failed"):
                        client.build(DOCUMENTS, {})
                self.assertEqual(client.health()["state"], "empty")
                self.assertFalse((index / ".done").exists())
            self.assertFalse((index / "manifest.json").exists())
            self.assertTrue((index / "manifest.json.tmp").exists())
            with self.serve(index) as client:
                self.assertEqual(client.health()["state"], "empty")
                built = client.build(DOCUMENTS, {})
                self.assertEqual(client.health()["index_id"], built["index_id"])
            self.assertFalse((index / "manifest.json.tmp").exists())
            self.assertTrue((index / ".done").is_file())


if __name__ == "__main__":
    unittest.main()
