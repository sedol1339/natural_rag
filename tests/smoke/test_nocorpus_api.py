import importlib.util
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, patch

from natural_rag.datasets.dataset import RAGDataset
from natural_rag.__main__ import main
from natural_rag.rest_api_rag.client import EngineClient, EngineHTTPError


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("nocorpus_serve", ROOT / "engines/nocorpus/serve.py")
serve = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(serve)


class NoCorpusAPITest(unittest.TestCase):
    def test_cli_build_restart_and_infer_without_documents_or_tools(self):
        dataset = RAGDataset.load_from_dir(ROOT / "datasets/bl_tiny")
        with TemporaryDirectory() as tmp, patch.object(serve, "urlopen") as complete:
            options = SimpleNamespace(
                host="127.0.0.1", port=0, index_dir=Path(tmp) / "index",
                openai_base_url="http://127.0.0.1:8100/v1/",
                llm_model="openai/gpt-6.2-sol", model_timeout=300, max_completion_tokens=None,
            )
            answers = Path(tmp) / "answers"
            with serve.NoCorpusServer(options, "test-key") as server:
                running = self.start_server(server)
                try:
                    self.assertEqual(main(["index", "--dataset", "bl_tiny", "--url", running]), 0)
                finally:
                    server.shutdown()
            complete.assert_not_called()
            self.assertEqual({p.name for p in options.index_dir.iterdir()}, {".done", "manifest.json"})
            manifest = json.loads((options.index_dir / "manifest.json").read_bytes())
            self.assertEqual(
                manifest.keys(),
                {"index_id", "engine_version", "params", "corpus_fingerprint", "agent_description"},
            )

            complete.return_value = BytesIO(b'{"choices":[{"message":{"content":"An answer"}}]}')
            with serve.NoCorpusServer(options, "test-key") as server:
                running = self.start_server(server)
                try:
                    self.assertEqual(main([
                        "infer", "--dataset", "bl_tiny", "--url", running,
                        "--answers", str(answers), "--limit-questions", "1",
                    ]), 0)
                    record = json.loads((answers / "0.json").read_text())
                    self.assertEqual(record["answer"], "An answer")
                    self.assertIsNone(record["extra"])
                    complete.assert_called_once()
                    request = complete.call_args.args[0]
                    self.assertEqual(request.full_url, "http://127.0.0.1:8100/v1/chat/completions")
                    self.assertEqual(json.loads(request.data), {
                        "model": "openai/gpt-6.2-sol",
                        "messages": [
                            {"role": "system", "content": dataset.agent_description},
                            {"role": "user", "content": dataset.questions[0].text},
                        ],
                        "plugins": [{"id": "web", "enabled": False}],
                    })
                    complete.return_value = BytesIO(json.dumps({
                        "choices": [{"message": {
                            "content": "An answer with web citations",
                            "annotations": [{"type": "url_citation"}],
                        }}],
                    }).encode())
                    options.max_completion_tokens = 8192
                    with self.assertRaisesRegex(EngineHTTPError, "unexpected tool calls or annotations"):
                        EngineClient(running).answer(manifest["index_id"], "Search the web", {})
                    limited_payload = json.loads(complete.call_args.args[0].data)
                    self.assertEqual(limited_payload["max_tokens"], 8192)
                    self.assertNotIn("reasoning", limited_payload)
                    complete.return_value = BytesIO(
                        b'{"choices":[{"finish_reason":"length","message":{"content":null}}]}',
                    )
                    self.assertEqual(EngineClient(running).answer(manifest["index_id"], "Question", {}), {
                        "answer": "", "answer_ready_at": ANY, "extra": {"empty_completion": "length"},
                    })
                    complete.return_value = BytesIO(
                        b'{"choices":[{"finish_reason":"error","message":{"content":null}}]}',
                    )
                    with self.assertRaisesRegex(EngineHTTPError, "OpenRouter returned a completion error"):
                        EngineClient(running).answer(manifest["index_id"], "Question", {})
                    options.llm_model = "Qwen4-35B-A3B"
                    complete.return_value = BytesIO(b'{"choices":[{"message":{"content":"Local"}}]}')
                    EngineClient(running).answer(manifest["index_id"], "Question", {})
                    local = json.loads(complete.call_args.args[0].data)
                    self.assertEqual(local["max_tokens"], 8192)
                    self.assertNotIn("plugins", local)
                finally:
                    server.shutdown()

    def start_server(self, server):
        thread = Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        return f"http://127.0.0.1:{server.server_port}"

    def test_dataset_inputs(self):
        from natural_rag.datasets.context import relevant_context

        dataset = RAGDataset.load_from_dir(ROOT / "datasets/bl_tiny")
        q = dataset.questions[0]
        for mode in ("context", "documents", "reference_answer"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp, patch.object(serve, "urlopen") as complete:
                options = SimpleNamespace(
                    host="127.0.0.1", port=0, index_dir=Path(tmp) / "index",
                    answer_input="context" if mode == "documents" else mode,
                    openai_base_url="http://localhost/v1", llm_model="Qwen3.6-35B-A3B",
                    model_timeout=300, max_completion_tokens=8192,
                )
                answers = Path(tmp) / "answers"
                with serve.NoCorpusServer(options, None) as server:
                    url = self.start_server(server)
                    try:
                        args = ["--dataset", "bl_tiny", "--url", url]
                        self.assertEqual(main(["index", *args]), 0)
                        client = EngineClient(url)
                        index_id = client.health()["index_id"]
                        with self.assertRaises(EngineHTTPError):
                            client.answer(index_id, "Q", {})
                        with self.assertRaises(EngineHTTPError):
                            client.answer(index_id, "Q", {}, context=[], reference_answer="secret")
                        complete.return_value = BytesIO(b'{"choices":[{"message":{"content":"generated"}}]}')
                        self.assertEqual(main(["infer", *args, "--answers", str(answers),
                                               "--answer-input", mode, "--limit-questions", "1"]), 0)
                        answer = json.loads((answers / "0.json").read_text())["answer"]
                        if mode == "reference_answer":
                            self.assertEqual(answer, q.reference_answers[0])
                            complete.assert_not_called()
                        else:
                            self.assertEqual(answer, "generated")
                            content = json.loads(complete.call_args.args[0].data)["messages"][-1]["content"]
                            self.assertTrue(content.startswith("Possibly relevant:"))
                            self.assertTrue(content.endswith(q.text))
                            if mode == "documents":
                                ids = dict.fromkeys(source.doc_id for source in q.relevant)
                                expected = "\n\n".join(f"[{k}]\n{dataset.documents[k].text}" for k in ids)
                                self.assertEqual(content, f"Possibly relevant:\n\n{expected}\n\nQuestion: {q.text}")
                            else:
                                for item in relevant_context(q, dataset.documents):
                                    self.assertIn(item["text"], content)
                            self.assertNotIn(q.reference_answers[0], content)
                            with self.assertRaises(EngineHTTPError):
                                client.answer(index_id, "Q", {}, context=[{"text": "bad"}])
                            complete.return_value = BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
                            client.answer(index_id, "Q", {}, context=[])
                            self.assertEqual(json.loads(complete.call_args.args[0].data)["messages"][-1]["content"], "Q")
                    finally:
                        server.shutdown()

    def test_resolve_context(self):
        from natural_rag.datasets.context import relevant_context
        from natural_rag.datasets.data import Document, Question

        docs = {"a": Document(id="a", text="First\nnext end. Last."), "b": Document(id="b", text="Whole.")}
        q = Question(text="Q", relevant=[{"doc_id": "a", "loc": ["First <...> end", (6, 15)]},
                                         {"doc_id": "b", "loc": []}])
        self.assertEqual(relevant_context(q, docs), [
            {"doc_id": "a", "text": "First\nnext end."}, {"doc_id": "b", "text": "Whole."},
        ])
        q.relevant.append(q.relevant[0])
        self.assertEqual(relevant_context(q, docs, full_documents=True), [
            {"doc_id": "a", "text": docs["a"].text}, {"doc_id": "b", "text": "Whole."},
        ])
        self.assertEqual(relevant_context(Question(text="Q"), docs, full_documents=True), [])
        q.relevant[0].loc = ["missing"]
        with self.assertRaisesRegex(ValueError, "Unmatched locator"):
            relevant_context(q, docs)
