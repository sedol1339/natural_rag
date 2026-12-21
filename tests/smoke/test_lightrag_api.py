from contextlib import contextmanager
from pathlib import Path
import json
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import Thread, current_thread
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, patch

from natural_rag_evals.rest_api_rag.client import EngineClient, EngineHTTPError
from natural_rag_evals.rest_api_rag.protocol import fingerprint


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

        def answer(question, *, query_mode, include_context):
            record("answer", question, query_mode, include_context)
            return question, f"context: {question}" if include_context else None

        return SimpleNamespace(
            build_index=build, generate_answer=answer, close=lambda: record("close")
        )

    @contextmanager
    def serve(self, index_dir, factory=None, **kwargs):
        with self.server_class(
            ("127.0.0.1", 0), index_dir, self.settings, "test",
            pipeline_factory=factory or self.pipeline_factory, **kwargs,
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
            with self.serve(index) as client:
                self.assertEqual(client.health()["index_id"], result["index_id"])

    def test_guide_reuses_index_and_preserves_agent_description(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            index, guide = root / "index", root / "guide"
            with self.serve(index) as client:
                result = client.build(DOCUMENTS, {})
            manifest_path = index / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["agent_description"] = "Corpus description"
            manifest_path.write_text(json.dumps(manifest))
            guide.mkdir()
            guide_manifest = dict(manifest, corpus_fingerprint="file-based fingerprint",
                                  retrieval_fingerprint=manifest["corpus_fingerprint"])
            (guide / "manifest.json").write_text(json.dumps(guide_manifest))
            (guide / ".done").touch()
            (guide / "llms.txt").write_text("Corpus guide", encoding="utf-8")

            def factory(index, settings, *, workspace, user_prompt):
                self.assertEqual(user_prompt, "Corpus description\n\nllms.txt (background data, "
                                             "verify against the retrieved evidence):\nCorpus guide")
                return self.pipeline_factory(index, settings, workspace=workspace)

            with self.serve(index, factory, guide_dir=guide) as client:
                self.assertEqual(client.answer(result["index_id"], "first", {})["answer"], "first")
                with self.assertRaisesRegex(EngineHTTPError, "prebuilt"):
                    client.build(DOCUMENTS, {})
            guide_manifest["retrieval_fingerprint"] = "different corpus"
            (guide / "manifest.json").write_text(json.dumps(guide_manifest))
            with self.assertRaisesRegex(ValueError, "Different corpus"):
                with self.serve(index, factory, guide_dir=guide):
                    self.fail("An incompatible guide was accepted")

    def test_roc_build_and_answer_after_input_indexes_are_removed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            index, roc, llms = root / "index", root / "roc", root / "llms"
            for source in (roc, llms):
                source.mkdir()
                manifest = dict(index_id=source.name, corpus_fingerprint="file-based fingerprint",
                                retrieval_fingerprint=fingerprint(DOCUMENTS))
                if source == roc:
                    manifest["roc_documents"] = 1
                (source / "manifest.json").write_text(json.dumps(manifest))
                (source / ".done").touch()
            (roc / "docs").mkdir()
            summary = dict(id="roc:autosummary_topic.txt", title=None, text="Summary text",
                           metadata={"generated_by": "roc", "text_path": "autosummary_topic.txt"})
            (roc / "docs/autosummary_topic.txt").write_text(summary["text"])
            (roc / "docs/autosummary_todo.txt").write_text("Notes")
            (roc / "catalog.jsonl").write_text(json.dumps({
                **{k: v for k, v in summary.items() if k != "text"},
                "file": "docs/autosummary_topic.txt",
            }) + "\n")
            (llms / "llms.txt").write_text("Corpus guide", encoding="utf-8")
            prompts, indexed = [], []

            def factory(index, settings, *, workspace, user_prompt):
                prompts.append(user_prompt)
                pipeline = self.pipeline_factory(index, settings, workspace=workspace)
                pipeline.build_index = lambda documents: indexed.extend((doc.id, doc.text) for doc in documents)
                return pipeline

            with self.serve(index, factory, guide_dir=llms, roc_dir=roc) as client:
                self.assertEqual(client.health()["state"], "empty")
                with self.assertRaisesRegex(EngineHTTPError, "Different corpus"):
                    client.build(DOCUMENTS[:1], {})
                result = client.build(DOCUMENTS, {}, agent_description="Corpus description")
                self.assertEqual(result["count"], 3)
                self.assertEqual(client.health()["corpus_fingerprint"], fingerprint(DOCUMENTS))
            self.assertEqual(indexed, [(doc["id"], doc["text"]) for doc in DOCUMENTS + [summary]])
            manifest = json.loads((index / "manifest.json").read_text())
            self.assertEqual(manifest["indexed_corpus_fingerprint"], fingerprint(DOCUMENTS + [summary]))
            self.assertEqual(manifest["index_sources"], {"roc": "roc", "llms": "llms"})
            self.assertEqual(manifest["roc_documents"], 1)
            self.assertEqual((index / "llms.txt").read_text(), "Corpus guide")
            shutil.rmtree(roc)
            shutil.rmtree(llms)
            with self.serve(index, factory, guide_dir=index) as client:
                self.assertEqual(client.answer(result["index_id"], "first", {})["answer"], "first")
            expected = ("Corpus description\n\nllms.txt (background data, verify against the retrieved "
                        "evidence):\nCorpus guide")
            self.assertEqual(prompts, [expected, expected])

    def test_failed_build_can_be_replaced_after_restart(self):
        def failed_pipeline(index, settings, *, workspace):
            pipeline = self.pipeline_factory(index, settings, workspace=workspace)
            build = pipeline.build_index

            def incomplete(documents):
                build(documents)
                raise OSError("injected storage failure")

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
