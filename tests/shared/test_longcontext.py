"""LongContext consumes existing plain and guide indexes."""

from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from components.longcontext import LongContextServer
from components.retrieval.bm25 import save_passages
from components.retrieval.corpus import document_paths, write_documents
from components.retrieval.prefix import corpus_text, prose
from natural_rag.rest_api_rag.index_manifest import create_manifest
from natural_rag.rest_api_rag.server import APIError


class LongContextTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.options = Namespace(host="127.0.0.1", port=0, llm_model="test",
                                 index_dir=root / "plain", guide_dir=root / "llms",
                                 question_position="post", document_view="full", document_tokens=None,
                                 bm25_dir=None, bm25_top_k=5)
        docs = [
            dict(id="z", title=None, text="last", metadata={}),
            dict(id="a", title="Alpha", text="first", metadata={}),
        ]
        for path in (self.options.index_dir, self.options.guide_dir):
            path.mkdir()
            manifest = create_manifest("2", {}, docs, agent_description="scope")
            (path / "manifest.json").write_text(json.dumps(manifest))
            (path / ".done").touch()
        write_documents(self.options.index_dir, docs, document_paths(docs), mode="x")
        (self.options.guide_dir / "llms.txt").write_text("guide")
        self.client = Mock()
        self.client.chat.completions.create.return_value.choices = [Namespace(message=Namespace(content="ok"))]

    def test_question_position_and_document_order(self):
        question = "Question:\nwhere?"
        for position in ("pre", "post"):
            self.options.question_position = position
            with self.subTest(position=position), LongContextServer(self.options, self.client) as server:
                request = dict(index_id=server.health()["index_id"], question="where?", params={})
                self.assertEqual(server.answer(request), {"answer": "ok"})
                blocks = ["llms.txt:\nguide"]
                if position == "pre":
                    blocks.append(question)
                blocks.extend(["Corpus:\nDocument: Alpha\nfirst", "Document: z\nlast",
                               "Agent description:\nscope", question])
                messages = self.client.chat.completions.create.call_args.kwargs["messages"]
                self.assertEqual(messages, [{"role": "user", "content": "\n\n".join(blocks)}])

    def test_rejects_rebuild_stale_index_and_unknown_params(self):
        with LongContextServer(self.options, self.client) as server:
            with self.assertRaises(APIError) as error:
                server.build({})
            self.assertEqual(error.exception.status, 409)
            with self.assertRaises(APIError) as error:
                server.answer(dict(index_id="stale", question="where?", params={}))
            self.assertEqual(error.exception.status, 409)
            with self.assertRaisesRegex(ValueError, "params must be empty"):
                server.answer(dict(index_id=server.health()["index_id"], question="where?", params={"top_k": 1}))
        self.client.chat.completions.create.assert_not_called()

    def test_extract_markdown_prose(self):
        body = ("# Title\r\n\r\nHeading\n-------\n\nA paragraph\ncontinued.\n\n"
                "* item\n  continuation\n\n| key | value |\n| --- | --- |\n\n"
                "```python\n\nprint(0)\n\n```\n\n**Bold** text.\n")
        self.assertEqual(prose(body), "A paragraph continued.\n\n**Bold** text.")
        self.assertEqual(prose("1. item\n\n    code\n\n> quote"), "")
        self.assertEqual(prose("Plain text without Markdown."), "Plain text without Markdown.")

    def test_limit_is_applied_per_document(self):
        docs = [dict(id="z", title=None, text="first second third"),
                dict(id="a", title="A", text="# Heading\n\none two")]
        self.assertEqual(corpus_text(docs, "prose", 2), "Document: A\none two\n\nDocument: z\nfirst second…")

    def test_local_prefix_with_bm25_reuses_only_original_indexes(self):
        root = self.options.guide_dir
        self.options.guide_dir = None
        self.options.bm25_dir = root
        save_passages(root / "passages.sqlite3", [dict(doc_id="a", title="Alpha", text="extra evidence")])
        with LongContextServer(self.options, self.client) as server:
            request = dict(index_id=server.health()["index_id"], question="evidence?", params={})
            result = server.answer(request)
            self.assertEqual(result["extra"]["context"][0]["doc_id"], "a")
            text = self.client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
            self.assertTrue(text.startswith("Corpus:\nDocument: Alpha\nfirst"))
            self.assertTrue(text.endswith("Document: Alpha\nextra evidence\n\nQuestion:\nevidence?"))
            self.assertNotIn("llms.txt", text)
            self.assertEqual(server.answer(dict(request, question="---"))["extra"]["context"], [])

    def test_rejects_unrelated_bm25_corpus(self):
        self.options.bm25_dir = self.options.guide_dir
        self.options.guide_dir = None
        path = self.options.bm25_dir / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["corpus_fingerprint"] = "different"
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Different corpus"):
            LongContextServer(self.options, self.client)
