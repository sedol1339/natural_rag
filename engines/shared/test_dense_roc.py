import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from components.corpus import document_paths, write_documents
from components.dense import load_roc_corpus
from components.sources import retrieval_fingerprint
from natural_rag_evals.rest_api_rag.protocol import fingerprint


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
