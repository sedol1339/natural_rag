"""Verify lossless source ranges for optionally merged retrieval prompts."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from components.bm25 import BM25Server
from components.dense import DenseServer
from components.retrieval.bm25 import build_index, open_bm25_database, search
from components.retrieval.corpus import document_paths, write_documents
from components.retrieval.models import Models, passage_prompt_token_count, render_passage_prompt
from components.retrieval.overlap import PassageMerger
from components.retrieval.passages import iter_document_passages
from natural_rag.rest_api_rag.index_manifest import INDEX_DONE, create_manifest
from natural_rag.rest_api_rag.server import APIError


class PassageMergerTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.docs = [
            {"id": "repeat", "title": "Repeated", "text": " \u2003" + "🙂abc" * 6 + " \n ", "metadata": {}},
            {"id": "other", "title": None, "text": "title", "metadata": {}},
        ]
        self.manifest = create_manifest("test", {}, self.docs)
        (self.root / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        self.paths = document_paths(self.docs)
        write_documents(self.root, self.docs, self.paths, mode="x")
        (self.root / INDEX_DONE).touch()

    def index(self, overlap):
        passages = list(iter_document_passages(self.docs, 4, overlap))
        manifest = dict(self.manifest, build_settings={"chunk_size": 4, "chunk_overlap": overlap})
        return SimpleNamespace(manifest=manifest, chunks=[chunk for chunk, _, _ in passages])

    def test_equal_adjacent_chunks_are_distinguished_from_equal_chunks_across_a_gap(self):
        index = self.index(overlap=1)
        self.assertEqual(index.chunks[:-1], [dict(doc_id="repeat", title="Repeated", text="🙂abc")] * 6)
        merger = PassageMerger(self.root, index)
        self.assertEqual(merger.ranges[:6], [("repeat", start, start + 4) for start in range(2, 26, 4)])
        self.assertEqual(merger.merge([2, 6, 5, 0, 1, 0]), [
            {"doc_id": "repeat", "title": "Repeated", "text": "🙂abc" * 3},
            {"doc_id": "other", "title": None, "text": "title"},
            {"doc_id": "repeat", "title": "Repeated", "text": "🙂abc"},
        ])

    def test_overlapping_windows_keep_source_text_in_document_order(self):
        index = self.index(overlap=2)
        merger = PassageMerger(self.root, index)
        self.assertEqual(merger.merge([1, 0, 2]), [
            {"doc_id": "repeat", "title": "Repeated", "text": "🙂abc🙂abc🙂"},
        ])

    def test_bm25_merges_model_prompt_and_preserves_scored_hits(self):
        bm25 = self.root / "bm25"
        bm25.mkdir()
        database = bm25 / "passages.sqlite3"
        settings = build_index(database, self.docs, chunk_size=4, chunk_overlap=2)
        manifest = dict(self.manifest, build_settings=settings)
        (bm25 / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (bm25 / INDEX_DONE).touch()
        options = SimpleNamespace(
            host="127.0.0.1", port=0, index_dir=bm25, merge_overlap_from=self.root,
            rerank_model=None, chunk_size=4, chunk_overlap=2, top_k=2,
        )
        with (patch("components.bm25.Models") as models,
              patch("socketserver.socket.socket"), patch.object(BM25Server, "server_bind")):
            server = BM25Server(options)
            self.addCleanup(server.server_close)
            models.return_value.answer.return_value = "mock answer"
        question = "Repeated"
        result = server.answer({"question": question, "index_id": manifest["index_id"], "params": {}})
        original = search(database, question, 2)
        self.assertEqual(len(original), 2)
        self.assertEqual(result["extra"]["context"], original)
        models.return_value.answer.assert_called_once_with(
            question, [{"doc_id": "repeat", "title": "Repeated", "text": "🙂abc🙂abc"}],
            agent_description=manifest.get("agent_description"),
        )
        with self.assertRaisesRegex(APIError, "requires a saved BM25 index"):
            server.build({})

    def test_rejects_mismatched_rows_or_source(self):
        index = self.index(overlap=2)
        index.chunks[1]["title"] = "Wrong title"
        with self.assertRaisesRegex(ValueError, "at row 1"):
            PassageMerger(self.root, index)
        index = self.index(overlap=2)
        index.chunks.pop()
        with self.assertRaisesRegex(ValueError, "chunk count differs"):
            PassageMerger(self.root, index)
        index = self.index(overlap=2)
        # Changing only trimmed whitespace still alters the source fingerprint.
        (self.root / self.paths[0]).write_text(self.docs[0]["text"] + " ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Different source corpus"):
            PassageMerger(self.root, index)


    def test_fill_skips_covered_and_over_budget_hits_then_accepts_later_hit(self):
        index = self.index(overlap=2)
        merger = PassageMerger(self.root, index)
        oversized = " extra" * 150
        merger.documents["oversized"] = {"title": None, "text": oversized}
        merger.ranges.extend([("repeat", 3, 5), ("oversized", 0, len(oversized))])
        rows = [0, 1, 9, 10, 8]
        hits = [dict(merger.passage((*merger.ranges[row], rank)), score=1 / (rank + 1))
                for rank, row in enumerate(rows)]
        question, guide = "What does this say?", 'Quoted "guide" 🙂'
        passages, selected = merger.fill(question, rows, hits, 2, guide)
        self.assertEqual(selected, [hits[0], hits[1], hits[4]])
        self.assertEqual(passages, merger.merge([0, 1, 8]))
        self.assertLessEqual(passage_prompt_token_count(question, passages, guide),
                             passage_prompt_token_count(question, hits[:2], guide))

    def test_document_completion_keeps_best_rank_and_respects_exact_prompt_budget(self):
        merger = PassageMerger(self.root, self.index(overlap=1))
        rows = [3, 6, 0]
        question, guide = 'Literal "question"?', 'Guide 🦉'
        expected = [
            {"doc_id": "repeat", "title": "Repeated", "text": self.docs[0]["text"]},
            {"doc_id": "other", "title": None, "text": self.docs[1]["text"]},
        ]
        budget = passage_prompt_token_count(question, expected, guide)
        self.assertEqual(merger.expand_documents(question, rows, budget, guide), expected)

        baseline = merger.merge(rows)
        baseline_cost = passage_prompt_token_count(question, baseline, guide)
        with self.assertLogs("components.retrieval.overlap", level="WARNING") as event:
            self.assertEqual(merger.expand_documents(question, rows, baseline_cost - 1, guide), baseline)
        self.assertIn(f"exceeds the {baseline_cost - 1}-token cap", event.output[0])

    def test_evidence_router_sends_the_exact_whole_document_prompt(self):
        index = self.index(overlap=1)
        rows = [3, 6, 0]
        server = DenseServer.__new__(DenseServer)
        server.index = index
        server.default_top_k = 20
        server.route_evidence = True
        server.bm25 = None
        server.merge_fill_candidates = 0
        server.merge_doc_max_tokens = 6500
        server.guide = None
        server.passage_merger = PassageMerger(self.root, index)
        server.retriever = Mock()
        server.retriever.search.return_value = [dict(index.chunks[row], chunk_index=row) for row in rows]
        server.models = Models.__new__(Models)
        server.models.settings = SimpleNamespace(answer_model="Qwen3.5-4B")
        server.models.generator = Mock()
        complete = server.models.generator.with_options.return_value.chat.completions.create
        complete.return_value = SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(
                content="AGENT_G", tool_calls=None, function_call=None, annotations=None,
            ),
        )])
        question = 'What does "🙂" refer to?'
        result = server.answer({"question": question, "index_id": index.manifest["index_id"], "params": {}})
        server.retriever.search.assert_called_once_with(index, question, 20, include_chunk_index=True)
        expected = render_passage_prompt(question, [
            {"doc_id": doc["id"], "title": doc["title"], "text": doc["text"]} for doc in self.docs
        ])
        server.models.generator.with_options.assert_called_once_with(max_retries=0, timeout=60)
        complete.assert_called_once()
        request = complete.call_args.kwargs
        self.assertEqual(request["messages"][-1], {"role": "user", "content": expected})
        self.assertEqual((request["model"], request["temperature"], request["seed"], request["max_tokens"]),
                         ("Qwen3.5-4B", 0, 0, 12))
        self.assertEqual(result["answer"], "")
        extra = result["extra"]
        self.assertEqual((extra["route"], extra["route_fallback"]), ("AGENT_G", None))
        self.assertEqual(extra["dense_prompt_sha256"], sha256(expected.encode("utf-8")).hexdigest())
        self.assertGreaterEqual(extra["route_seconds"], 0)
        self.assertGreaterEqual(extra["dense_prepare_seconds"], 0)

    def test_rrf_retains_lexical_only_row_for_document_completion(self):
        index = self.index(overlap=1)
        database = self.root / "passages.sqlite3"
        build_index(database, self.docs, chunk_size=4, chunk_overlap=1)
        server = DenseServer.__new__(DenseServer)
        server.index = index
        server.default_top_k = 2
        server.route_evidence = False
        server.merge_fill_candidates = 0
        server.merge_doc_max_tokens = 6500
        server.no_description = False
        server.guide = None
        server.passage_merger = PassageMerger(self.root, index)
        server.bm25 = open_bm25_database(database)
        self.addCleanup(server.close_bm25)
        server.retriever = Mock()
        server.retriever.search.return_value = [dict(index.chunks[row], chunk_index=row, score=1.0)
                                                 for row in (0, 1)]
        server.models = Mock()
        server.models.answer.return_value = "answer"
        question = "title"
        result = server.answer({"question": question, "index_id": index.manifest["index_id"], "params": {"debug": True}})
        server.retriever.search.assert_called_once_with(index, question, 2, include_chunk_index=True)
        server.models.answer.assert_called_once_with(question, [
            {"doc_id": doc["id"], "title": doc["title"], "text": doc["text"]} for doc in self.docs
        ], agent_description=None, guide=None)
        matches = result["extra"]["context"]
        self.assertEqual([match["doc_id"] for match in matches], ["repeat", "other"])
        self.assertIn("bm25_score", matches[1])
        self.assertTrue(all("chunk_index" not in match for match in matches))

    def test_document_completion_can_skip_off_budget_document_and_complete_later_document(self):
        merger = PassageMerger(self.root, self.index(overlap=1))
        merger.ranges[6] = ("other", 0, 3)
        merger.documents["repeat"] = dict(merger.documents["repeat"],
                                          text=self.docs[0]["text"] + " extra" * 300)
        rows = [0, 6]
        baseline = merger.merge(rows)
        expected = [baseline[0], {"doc_id": "other", "title": None, "text": "title"}]
        budget = max(passage_prompt_token_count("q", baseline), passage_prompt_token_count("q", expected))
        self.assertEqual(merger.expand_documents("q", rows, budget), expected)

    def test_fixed_fill_accepts_an_exact_fit_and_keeps_mandatory_evidence_on_overflow(self):
        merger = PassageMerger(self.root, self.index(overlap=1))
        rows = [0, 1, 2, 6]
        hits = [dict(merger.passage((*merger.ranges[row], rank)), score=rank)
                for rank, row in enumerate(rows)]
        expected = merger.merge(rows[:3])
        guide = "Guide 🙂"
        base_question = "Question"
        pad = 6500 - passage_prompt_token_count(base_question, expected, guide)
        question = base_question + " a" * pad
        self.assertEqual(passage_prompt_token_count(question, expected, guide), 6500)
        passages, selected = merger.fill(question, rows, hits, 2, guide, max_tokens=6500)
        self.assertEqual(passages, expected)
        self.assertEqual(selected, hits[:3])

        baseline = merger.merge(rows[:2])
        long_question = question + " a" * 10
        with self.assertLogs("components.retrieval.overlap", level="WARNING") as event:
            self.assertEqual(merger.fill(long_question, rows, hits, 2, guide, max_tokens=6500),
                             (baseline, hits[:2]))
        self.assertIn("exceeds the 6500-token cap", event.output[0])
