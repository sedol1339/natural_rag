from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch


ENGINE = Path(__file__).resolve().parents[2] / "engines/hierarchical"


class RetrievalTest(unittest.TestCase):
    def select(self, parents, top_k=None):
        with patch.object(sys, "path", [str(ENGINE), *sys.path]):
            from components.answer import DEFAULT_TOP_K, select_matches
            from components.entry_models import Entry
            from components.tree import TreeKnowledgeBase

        if top_k is None:
            top_k = DEFAULT_TOP_K
        # Insertion order represents decreasing similarity.
        index = Mock()
        index.search.return_value = [(1 - i / 100, name) for i, name in enumerate(parents)]
        base = TreeKnowledgeBase.from_entries(
            [Entry(name=name, summary=name, text=name, keywords=[], parent=parent)
             for name, parent in parents.items()], index,
        )
        matches = select_matches(base, "question", top_k)
        index.search.assert_called_once_with("question", len(parents))
        names = [name for _, name in matches]
        excerpt = base.get_excerpt(names)
        return names, [entry.name for entry in excerpt.iter_entries()]

    def test_expands_once_from_matches_ancestors_and_virtual_root(self):
        seeds = {f"seed{i}": "parent" for i in range(15)}
        children = {f"child{i}": "seed0" for i in range(15)}
        matches, context = self.select({
            **seeds, "parent": None, "sibling": "parent", "top": None,
            "grandchild": "sibling", **children,
        })
        self.assertEqual(matches, [*seeds, "sibling", "top", *list(children)[:12]])
        self.assertCountEqual(context, [*matches, "parent"])
        self.assertEqual(len(context), 30)

    def test_over_budget_preserves_paths_without_expansion(self):
        matches, context = self.select({"leaf": "middle", "middle": "category",
                                        "category": None, "other": None}, top_k=1)
        self.assertEqual(matches, ["leaf"])
        self.assertEqual(context, ["category", "middle", "leaf"])
