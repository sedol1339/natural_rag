"""Check Markdown completion and its serialized prompt budget."""

import json
from types import SimpleNamespace
import unittest

from markdown_it import MarkdownIt

from components.retrieval.markdown_blocks import MarkdownBlockExpander, block_ranges
from components.retrieval.models import render_passage_prompt
from components.retrieval.overlap import PassageMerger


class MarkdownBlocksTest(unittest.TestCase):
    def test_outer_block_ranges_include_setext_and_nested_list(self):
        text = " Café 🙂\r\n=======\r\n\r\n- first\r\n  - nested\r\n\r\nLast."
        _, ranges = block_ranges(MarkdownIt("commonmark"), text)
        self.assertEqual([text[start:end] for start, end in ranges], [
            " Café 🙂\r\n=======", "- first\r\n  - nested", "Last.",
        ])

    def test_completes_intersected_block_and_retains_all_evidence_within_raw_budget(self):
        text = (
            "Unretrieved block.\n\n"
            "Setext heading\n--------------\n\n"
            "Lead 🙂 " + "repeated evidence " * 22 + "conclusion.\n\n"
            "Following block."
        )
        start = text.index("repeated")
        end = text.index("conclusion")
        documents = {"doc": {"title": "Original title", "text": text}}
        merger = SimpleNamespace(
            documents=documents, ranges=[("doc", start, end), ("doc", start + 9, end)],
        )
        merger.passage = lambda span: PassageMerger.passage(merger, span)
        hits = [dict(merger.passage((*span, rank)), score=rank) for rank, span in enumerate(merger.ranges)]
        expander = MarkdownBlockExpander(merger)
        question, guide = 'Literal "question" ?', 'Guide \n with Unicode 🦉'
        expanded = expander.expand(question, [0, 1], hits, guide)
        self.assertEqual(expanded, [{
            "doc_id": "doc", "title": "Original title", "text": text[text.index("Lead"):text.index("\n\nFollowing")],
        }])
        tight = expander.expand(question, [0], hits[:1], guide)
        self.assertEqual(tight, [merger.passage((*merger.ranges[0], 0))])
        raw_json = render_passage_prompt(question, hits, guide)
        expanded_json = render_passage_prompt(question, expanded, guide)
        self.assertEqual(raw_json, json.dumps({
            "question": question, "llms.txt": guide,
            "passages": [{k: v for k, v in hit.items() if k != "score"} for hit in hits],
        }, ensure_ascii=False))
        self.assertLessEqual(len(expander.tokenizer.encode_ordinary(expanded_json)),
                             len(expander.tokenizer.encode_ordinary(raw_json)))
        self.assertTrue(all(hit["text"] in expanded[0]["text"] for hit in hits))
