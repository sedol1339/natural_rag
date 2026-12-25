from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from components.retrieval.corpus import document_paths, write_documents
from components.dense import DenseServer
from components.indexing.augment import load_roc_corpus
from components.retrieval.sources import retrieval_fingerprint
from natural_rag.rest_api_rag.protocol import fingerprint


class DenseRocTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.plain, self.roc = root / "plain", root / "roc"
        original = dict(id="1", title="Title", text="one\r\ntwo", metadata={"text_path": "sub/file.md"})
        summary = dict(id="roc:autosummary_topic.txt", title=None, text="summary",
                       metadata={"generated_by": "roc", "text_path": "autosummary_topic.txt"})
        self.manifest = {"corpus_fingerprint": fingerprint([dict(original, text="one\ntwo", metadata={})])}
        for directory, doc in ((self.plain, original), (self.roc, summary)):
            directory.mkdir()
            write_documents(directory, [doc], document_paths([doc]), mode="x")
            data = dict(index_id=directory.name + "-id", corpus_fingerprint=fingerprint([original]),
                        retrieval_fingerprint=retrieval_fingerprint([original]))
            if directory == self.roc:
                data["roc_documents"] = 1
            (directory / "manifest.json").write_text(json.dumps(data))
            (directory / ".done").touch()

    def load(self):
        return load_roc_corpus(self.plain, self.roc, self.manifest)

    def test_only_catalogued_documents_and_stable_benchmark_identity(self):
        (self.roc / "llms.txt").write_text("guide")
        (self.roc / "docs/extra.txt").write_text("extra")
        original = self.manifest["corpus_fingerprint"]
        documents = self.load()
        self.assertEqual([doc["text"] for doc in documents], ["one\ntwo", "summary"])
        self.assertEqual(self.manifest["corpus_fingerprint"], original)
        self.assertEqual(self.manifest["indexed_corpus_fingerprint"], fingerprint(documents))
        self.assertEqual(self.manifest["index_sources"], {"plain": "plain-id", "roc": "roc-id"})

    def test_mismatched_corpora_and_modified_original(self):
        with self.assertRaisesRegex(ValueError, "Different corpus"):
            load_roc_corpus(self.plain, self.roc, {"corpus_fingerprint": "other"})
        path = self.roc / "manifest.json"
        saved = path.read_text()
        path.write_text(json.dumps(dict(json.loads(saved), corpus_fingerprint="other")))
        with self.assertRaisesRegex(ValueError, "Different corpus"):
            self.load()
        path.write_text(saved)
        (self.plain / "docs/sub/file.md").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Plain documents"):
            self.load()

    def test_invalid_summary_catalog(self):
        path = self.roc / "catalog.jsonl"
        entry = json.loads(path.read_text())
        for change in ({"file": "docs/../manifest.json"}, {"id": "1"}, {"metadata": {}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                path.write_text(json.dumps(entry | change))
                self.load()
        path.write_text(json.dumps(entry))
        (self.roc / ".done").unlink()
        with self.assertRaisesRegex(ValueError, "Invalid document index"):
            self.load()

    @patch("components.retrieval.models.Models.answer", return_value="answer")
    @patch("components.retrieval.models.Models.rerank", side_effect=lambda q, matches, k: matches[:k])
    @patch("components.retrieval.dense.DenseRetriever.embed")
    def test_hybrid_roc_after_restart(self, embed, rerank, answer):
        embed.side_effect = [np.array([[1., 0.], [0., 1.]]), np.array([[1., 0.]])]
        settings = Namespace(
            plain_dir=self.plain, roc_dir=self.roc, guide_dir=None, bm25_dir=None,
            build_bm25=True, top_k=30, rerank_candidates=100, no_description=False,
            openai_base_url="http://localhost/v1", openai_api_key="test", answer_model="answer",
            rerank_model="rerank", embed_base_url="http://localhost/v1", embed_api_key="test",
            embed_model="embed", embed_query_prefix="", chunk_size=512, chunk_overlap=64,
        )
        root = self.plain.parent / "output"
        original = dict(id="1", title="Title", text="one\ntwo", metadata={})
        with DenseServer(("127.0.0.1", 0), root, settings) as server:
            result = server.build(dict(documents=[original], params={}))
            self.assertEqual(result["count"], 2)
            self.assertTrue((root / ".done").exists())
            chunks = server.index.chunks
            self.assertEqual(server.bm25.execute("SELECT doc_id, title, text FROM passages ORDER BY rowid").fetchall(),
                             [(c["doc_id"], c["title"], c["text"]) for c in chunks])
        settings.plain_dir = settings.roc_dir = None
        with DenseServer(("127.0.0.1", 0), root, settings) as server:
            response = server.answer(dict(index_id=result["index_id"], question="summary", params={}))
            context = response["extra"]["context"]
            self.assertEqual(context[0]["doc_id"], "roc:autosummary_topic.txt")
            self.assertIn("bm25_score", context[0])
            self.assertIn("dense_score", context[0])
            self.assertEqual(rerank.call_args.args[2], 30)
