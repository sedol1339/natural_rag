from argparse import Namespace
from email.message import Message
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from natural_rag_evals.rest_api_rag.corpus_agent.agent import complete
from natural_rag_evals.rest_api_rag.corpus_agent.guide import guide_options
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

    @patch("natural_rag_evals.rest_api_rag.corpus_agent.agent.sleep")
    @patch("natural_rag_evals.rest_api_rag.corpus_agent.agent.urlopen")
    def test_retry_only_in_flight_budget_error(self, urlopen, sleep):
        self.options.openai_base_url = "http://localhost/v1"
        model = guide_options(self.options)

        def error(reason):
            headers = Message()
            headers["Retry-After"] = "120"
            body = json.dumps({"error": {"metadata": {"reason": reason}}}).encode()
            return HTTPError(model.openai_base_url, 402, "Payment Required", headers, BytesIO(body))

        urlopen.side_effect = [error("in_flight_budget_exhausted"), BytesIO(b'{"choices": []}')]
        self.assertEqual(complete(model, [], []), {"choices": []})
        sleep.assert_called_once_with(120)
        self.assertEqual(urlopen.call_count, 2)
        self.assertIs(urlopen.call_args_list[0].args[0], urlopen.call_args_list[1].args[0])

        urlopen.reset_mock()
        sleep.reset_mock()
        urlopen.side_effect = [error("in_flight_budget_exhausted"), error("in_flight_budget_exhausted")]
        with self.assertRaisesRegex(APIError, "HTTP 402"):
            complete(model, [], [])
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(120)

        urlopen.reset_mock()
        sleep.reset_mock()
        urlopen.side_effect = error("insufficient_credits")
        with self.assertRaisesRegex(APIError, "HTTP 402"):
            complete(model, [], [])
        urlopen.assert_called_once()
        sleep.assert_not_called()
