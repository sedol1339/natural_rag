"""Check heading ranges and budgeted passage completion."""

from types import SimpleNamespace
import unittest

from markdown_it import MarkdownIt

from components.retrieval.markdown_sections import ranked_sections, section_ranges
from components.retrieval.models import passage_prompt_token_count
from components.retrieval.overlap import PassageMerger


class MarkdownSectionsTest(unittest.TestCase):
    def test_sections_follow_heading_levels_and_ignore_headings_in_code(self):
        text = "Preamble\r\n\r\nTitle 🙂\r\n=======\r\n\r\n## Child\r\n\r\n```\r\n# Ignored\r\n```\r\n\r\n## Sibling\r\n\r\n# Next"
        sections = section_ranges(MarkdownIt("commonmark"), text)
        title, child, sibling, following = [text.index(t) for t in ("Title", "## Child", "## Sibling", "# Next")]
        self.assertEqual(sections, ([title, child, sibling, following], [following, sibling, following, len(text)]))
        ranked = [("doc", child + 3, sibling + 2, 0), ("doc", title, title + 2, 1)]
        self.assertEqual(ranked_sections({"doc": sections}, ranked), [
            ("doc", child, sibling, 0), ("doc", sibling, following, 0), ("doc", title, following, 1),
        ])

    def test_section_is_completed_before_whole_document_and_preserves_base(self):
        expander = PassageMerger.__new__(PassageMerger)
        text = "# Large section\n\n" + "long context " * 120 + "\n\n# Smaller section\n\nRelevant facts. More evidence."
        small = text.index("# Smaller")
        hit = text.index("Relevant")
        expander.documents = {"doc": {"title": "Title", "text": text}}
        expander.ranges = [("doc", hit, hit + len("Relevant facts."))]
        expander.sections = {"doc": section_ranges(MarkdownIt("commonmark"), text)}
        rows = [0]
        question, guide = "What happened?", "Use the sources."
        wanted = [expander.passage(("doc", small, len(text), 0))]
        budget = passage_prompt_token_count(question, wanted, guide)
        self.assertEqual(expander.expand_documents(question, rows, budget, guide), wanted)
        with self.assertLogs("components.retrieval.overlap", level="WARNING"):
            self.assertEqual(expander.expand_documents(question, rows, 1, guide), expander.merge(rows))

        expander.sections = None
        self.assertEqual(expander.expand_documents(question, rows, budget, guide), expander.merge(rows))
        full = [expander.passage(("doc", 0, len(text), 0))]
        self.assertEqual(expander.expand_documents(question, rows, passage_prompt_token_count(question, full, guide),
                                                  guide), full)
