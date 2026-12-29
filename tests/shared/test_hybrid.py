"""Check hybrid retrieval depth independently of the prompt passage count."""

from contextlib import closing, redirect_stderr
from io import StringIO
import os
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from components import dense
from components.retrieval.bm25 import index_passages
from components.retrieval.hybrid import retrieve


class HybridTest(unittest.TestCase):
    def setUp(self):
        chunks = [
            {"doc_id": "dense", "title": "Terrain", "text": "mountains"},
            {"doc_id": "both", "title": "Guide", "text": "keyword map"},
            {"doc_id": "lexical", "title": "Keyword", "text": "keyword keyword keyword"},
        ]
        self.index = SimpleNamespace(chunks=chunks)
        self.db = self.enterContext(closing(sqlite3.connect(":memory:")))
        index_passages(self.db, chunks)
        self.retriever = Mock()
        self.retriever.search.side_effect = lambda index, question, top_k, **kwargs: [
            dict(chunk_index=i, score=1 / (i + 1)) for i in range(len(index.chunks[:top_k]))
        ]

    def test_candidate_depth_can_change_a_single_result(self):
        baseline, = retrieve(self.retriever, self.index, "keyword", 1, bm25=self.db)
        wider, = retrieve(self.retriever, self.index, "keyword", 1, bm25=self.db, rrf_candidates=2)
        self.assertEqual(baseline["doc_id"], "dense")
        self.assertEqual(wider["doc_id"], "both")
        self.assertIn("dense_score", wider)
        self.assertIn("bm25_score", wider)

    def test_candidate_depth_grows_for_requested_result_count(self):
        matches = retrieve(self.retriever, self.index, "keyword", 3, bm25=self.db, rrf_candidates=1)
        self.assertEqual(len(matches), 3)
        self.retriever.search.assert_called_once_with(self.index, "keyword", 3, include_chunk_index=True)

    def test_rerank_receives_only_its_requested_candidates(self):
        rerank = Mock(side_effect=lambda question, matches, top_k: matches[:top_k])
        matches = retrieve(
            self.retriever, self.index, "keyword", 1, bm25=self.db, rerank=rerank,
            rerank_candidates=2, rrf_candidates=3,
        )
        self.assertEqual(len(rerank.call_args.args[1]), 2)
        self.assertEqual(len(matches), 1)
        self.retriever.search.assert_called_once_with(self.index, "keyword", 3, include_chunk_index=True)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test"}, clear=True)
    def test_dense_cli_candidate_depth(self):
        common = ["--index-dir", "/index", "--rrf-candidates", "100"]
        with patch.object(dense, "DenseServer") as server:
            with patch.object(dense, "run_server", side_effect=lambda create: create()):
                dense.main([*common, "--bm25-dir", "/bm25", "--top-k", "20"])
            settings = server.call_args.args[-1]
            self.assertEqual((settings.rrf_candidates, settings.top_k), (100, 20))
        with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as failure:
            dense.main(common)
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("--rrf-candidates requires --bm25-dir or --build-bm25", errors.getvalue())
