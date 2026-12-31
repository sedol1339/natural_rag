"""Verify lossless source ranges for optionally merged Dense prompts."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from components.retrieval.corpus import document_paths, write_documents
from components.retrieval.models import passage_prompt_token_count
from components.retrieval.overlap import PassageMerger
from components.retrieval.passages import iter_document_passages
from natural_rag.rest_api_rag.index_manifest import INDEX_DONE, create_manifest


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
