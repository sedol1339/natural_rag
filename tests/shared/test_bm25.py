from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from components.bm25 import BM25Server


class BM25Test(unittest.TestCase):
    def test_rerank_after_restart(self):
        opts = Namespace(
            host="127.0.0.1", port=0, index_dir=Path(self.enterContext(TemporaryDirectory())),
            openai_base_url="http://localhost/v1", openai_api_key="test", answer_model="answer",
            rerank_model="reranker", chunk_size=512, chunk_overlap=64, top_k=1,
        )
        docs = [dict(id=str(i), title=None, text=f"topic {i}", metadata={}) for i in range(2)]
        with BM25Server(opts) as server:
            index = server.build(dict(documents=docs, params={}, agent_description="Use sources"))
        scores = [{"index": i, "relevance_score": i} for i in range(2)]
        with BM25Server(opts) as server, patch("openai.OpenAI.post", return_value={"results": scores}) as post:
            with patch.object(server.models, "answer", return_value="result") as answer:
                result = server.answer(dict(index_id=index["index_id"], question="topic", params={}))
        self.assertEqual(post.call_args.kwargs["body"]["documents"], ["topic 0", "topic 1"])
        hit, = result["extra"]["context"]
        self.assertEqual(hit["doc_id"], "1")
        self.assertEqual(result["answer"], "result")
        answer.assert_called_once_with("topic", [hit], agent_description="Use sources")


class DenseBM25SupplementTest(unittest.TestCase):
    @patch("components.retrieval.models.Models.answer", return_value="answer")
    @patch("components.retrieval.dense.DenseRetriever.embed")
    def test_supplement_after_restart_and_request_override(self, embed, answer):
        import numpy as np

        from components.dense import DenseServer

        root = Path(self.enterContext(TemporaryDirectory()))
        bm25_dir = root / "bm25"
        options = dict(
            host="127.0.0.1", port=0, no_description=False, rerank_model=None,
            openai_base_url="http://localhost/v1", openai_api_key="test", answer_model="answer",
            chunk_size=128, chunk_overlap=64,
        )
        topic_rows = {0, 15, 21, 22, 23, 24, 25, 26}
        limited_rows = {1, 17}
        documents = [
            dict(id=str(i), title=None, metadata={}, text=(
                f"{'topic' if i in topic_rows else 'other'} "
                f"{'limited' if i in limited_rows else 'plain'} {i}"
            ))
            for i in range(27)
        ]
        request = dict(documents=documents, params={})
        with BM25Server(Namespace(index_dir=bm25_dir, **options)) as server:
            server.build(request)
        dense = Namespace(
            **options, bm25_dir=None, guide_dir=None, top_k=20,
            embed_base_url="http://localhost/v1", embed_api_key="test",
            embed_model="embed", embed_query_prefix="",
        )
        embed.side_effect = [
            np.column_stack((np.linspace(1, 0, len(documents)), np.zeros(len(documents)))),
            *[np.array([[1., 0.]])] * 6,
        ]
        index_dir = root / "dense"
        with DenseServer(("127.0.0.1", 0), index_dir, dense) as server:
            index_id = server.build(request)["index_id"]

        dense.bm25_dir = bm25_dir
        dense.bm25_supplement = 5
        with DenseServer(("127.0.0.1", 0), index_dir, dense) as server:
            for question, params, expected, lexical in (
                ("topic", {}, list(range(15)) + [15, 21, 22, 23, 24], [15, 21, 22, 23, 24]),
                ("limited", {}, list(range(15)) + [17, 15, 16, 18, 19], [17]),
                ("missing", {}, list(range(20)), []),
                ("topic", {"top_k": 3}, [0, 15, 21], [15, 21]),
                ("topic", {"top_k": 1}, [0], []),
            ):
                with self.subTest(question=question, params=params):
                    result = server.answer(dict(index_id=index_id, question=question, params=params))
                    hits = result["extra"]["context"]
                    self.assertEqual([int(match["doc_id"]) for match in hits], expected)
                    self.assertEqual([int(match["doc_id"]) for match in hits if "bm25_score" in match], lexical)
                    self.assertNotIn("chunk_index", hits[0])
                    self.assertEqual(answer.call_args.args[1], hits)

        dense.bm25_supplement = 0
        with DenseServer(("127.0.0.1", 0), index_dir, dense) as server:
            result = server.answer(dict(index_id=index_id, question="topic", params={}))
            first = result["extra"]["context"][0]
            self.assertEqual(first["doc_id"], "0")
            self.assertAlmostEqual(first["score"], 2 / 61)
            self.assertIn("bm25_score", first)
            self.assertIn("dense_score", first)
