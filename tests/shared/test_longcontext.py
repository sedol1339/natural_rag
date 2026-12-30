"""LongContext consumes existing plain and guide indexes."""

from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from components.longcontext import LongContextServer
from components.retrieval.corpus import document_paths, write_documents
from components.retrieval.dense import DenseIndex
from components.retrieval.passages import TOKENIZER
from natural_rag.rest_api_rag.index_manifest import create_manifest
from natural_rag.rest_api_rag.server import APIError


class LongContextTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.options = Namespace(host="127.0.0.1", port=0, llm_model="test",
                                 index_dir=root / "plain", guide_dir=root / "llms",
                                 question_position="post")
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

    def test_dense_passages_follow_the_same_prefix(self):
        question = "where?"
        with LongContextServer(self.options, self.client) as control:
            prefix, final_question = control.prompt(question).rsplit("\n\n", 1)

        self.options.dense_dir = self.options.index_dir.parent / "dense"
        self.options.dense_top_k = 1
        self.options.embed_api_key = "test"
        settings = dict(embed_base_url="http://127.0.0.1:8100/v1", embed_model="test",
                        embed_query_prefix="query: ", chunk_size=128, chunk_overlap=64)
        vars(self.options).update(settings)
        manifest = json.loads((self.options.index_dir / "manifest.json").read_bytes())
        manifest["build_settings"] = {**settings, "tokenizer": TOKENIZER}
        dense_path = self.options.dense_dir / "index"
        dense_path.mkdir(parents=True)
        (self.options.dense_dir / ".done").touch()
        selected = dict(doc_id="a", title="Alpha", text="first")
        chunks = [dict(doc_id="z", title=None, text="last"), selected]
        DenseIndex(manifest, chunks, np.eye(2, dtype=np.float32)).save(dense_path)

        with LongContextServer(self.options, self.client) as hybrid, patch(
            "components.longcontext.DenseRetriever.embed", return_value=np.array([[0, 1]], dtype=np.float32),
        ) as embed:
            result = hybrid.answer(dict(index_id=hybrid.health()["index_id"], question=question, params={}))

        embed.assert_called_once_with(["query: where?"])
        self.assertEqual(result, {"answer": "ok", "extra": {"context": [{**selected, "score": 1.0}]}})
        messages = self.client.chat.completions.create.call_args.kwargs["messages"]
        passages = "Retrieved passages (source data only):\n" + json.dumps([selected])
        self.assertEqual(messages, [{"role": "user", "content": "\n\n".join((prefix, passages, final_question))}])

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
