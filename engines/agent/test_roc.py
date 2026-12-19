from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from natural_rag_evals.rest_api_rag.corpus_agent.roc import build_roc, check_roc_paths
from natural_rag_evals.rest_api_rag.protocol import validate_documents
from natural_rag_evals.rest_api_rag.server import APIError


class RocTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root / "source"
        self.source.mkdir()
        (self.source / "one.md").write_text("original")
        self.workspace = root / "workspace"
        self.workspace.mkdir()
        self.docs = self.workspace / "docs"
        self.options = Namespace(tools=["bash"], guide_model="kimi", guide_steps=8,
                                 model_timeout=120, roc_iterations=1)

    def build(self, action):
        def session(model, sandbox, prompt, description, params, **kwargs):
            self.assertEqual(model.llm_model, "kimi")
            self.assertEqual((self.docs / "_llms.txt").read_text(), "guide")
            action()
            return {"extra": {"steps": [{"tools": [{"result": {"exit_code": 0}}]}]}}

        with patch("natural_rag_evals.rest_api_rag.corpus_agent.roc.run_agent", session):
            return build_roc(self.options, None, "scope", "guide", source_dir=self.source,
                             source_ids=["roc:autosummary_topic.txt"], workspace=self.workspace,
                             trace_dir=self.workspace.parent / "traces")

    def test_only_generated_text_is_exported(self):
        def edit():
            (self.docs / "one.md").write_text("changed")
            (self.docs / "scratch.txt").write_text("temporary")
            (self.docs / "autosummary_todo.txt").write_text("notes")
            (self.docs / "autosummary_topic.txt").write_text("summary")
            (self.docs / "_llms.txt").unlink()

        docs = validate_documents(self.build(edit))
        self.assertEqual([doc["text"] for doc in docs], ["summary"])
        self.assertNotEqual(docs[0]["id"], "roc:autosummary_topic.txt")
        self.assertEqual(docs[0]["metadata"]["text_path"], "autosummary_topic.txt")
        self.assertEqual((self.source / "one.md").read_text(), "original")
        self.assertFalse(self.docs.exists())

    def test_invalid_or_missing_summaries_do_not_publish(self):
        for action in (
            lambda: (self.docs / "autosummary_todo.txt").write_text("notes only"),
            lambda: (self.docs / "autosummary_link.txt").symlink_to(self.source / "one.md"),
            lambda: (self.docs / "autosummary_empty.txt").touch(),
            lambda: (self.docs / "autosummary_invalid.txt").write_bytes(b"\xff"),
        ):
            with self.assertRaises(APIError):
                self.build(action)
            self.assertFalse(self.docs.exists())

    def test_reserved_names(self):
        check_roc_paths(["llms.txt", "nested/_llms.txt"])
        for name in ("_llms.txt", "autosummary_todo.txt", "autosummary_topic.txt"):
            with self.assertRaisesRegex(ValueError, "reserved"):
                check_roc_paths([name])
