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
