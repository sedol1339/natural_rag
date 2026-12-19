from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Literal

from components.vector_index import VectorIndex
from components.entry_models import Entry


class TreeKnowledgeBase:
    """Keeps a list of entries and a vector search engine.

    When a new entry is added, all its fields are added to the
    vector search engine as keys (typically embedded into vectors),
    and the entry name is added as a value for all these keys.

    Thus, you can find an entry either via its keywords, or
    its name, summary, or full text.
    """

    def __init__(self, vector_index: VectorIndex) -> None:
        self._entries: dict[str, Entry] = {}
        self._vector_index = vector_index

    @classmethod
    def from_entries(cls, entries: Iterable[Entry], vector_index: VectorIndex) -> TreeKnowledgeBase:
        base = cls(vector_index)
        for entry in entries:
            base.add_or_replace_entry(entry)
        base.check_if_entry_tree_valid()
        return base

    def entries(self) -> dict[str, Entry]:
        return self._entries.copy()
    
    def get_entry(self, name: str) -> Entry:
        return self._entries[name]
    
    def __contains__(self, item: str):
        return item in self._entries

    def search_entries(self, query: str, n: int | None = 50) -> list[tuple[float, str]]:
        """Runs a vector search engine.
        
        Returns names of the top N records similar to query,
        and their similarity scores. Use None for the full ranking.
        """
        return self._vector_index.search(query, len(self._entries) if n is None else n)
    
    def add_or_replace_entry(self, entry: Entry):
        """Adds a new entry or replaces an existing entry.
        
        Updates the vector index accordingly.
        """
        if entry.name in self._entries:
            self.remove_entry(entry.name)
        self._entries[entry.name] = entry
        
        self._vector_index.add(entry.name, entry.get_all_fields())

    def remove_entry(self, name: str):
        """Removes the entry by name.
        
        Updates the vector index accordingly.
        """
        del self._entries[name]
        self._vector_index.remove(name)
    
    def check_if_entry_tree_valid(self):
        # self.as_tree()
        for entry in self._entries.values():
            chain = [entry.name]
            while entry.parent:
                parent = self._entries.get(entry.parent, None)
                if parent is None:
                    raise ValueError(f'Parent {entry.parent!r} of {entry.name!r} is missing')
                if parent.name in chain:
                    raise ValueError(f'Cycle in entry tree: {chain + [parent.name]}')
                chain.append(parent.name)
                entry = parent

    def get_full_path(self, name: str) -> Iterable[Entry]:
        entry = self._entries[name]
        yield entry
        while entry.parent:
            entry = self._entries[entry.parent]
            yield entry
    
    def get_siblings(self, name: str) -> Iterable[str]:
        parent = self._entries[name].parent
        for name, entry in self._entries.items():
            if entry.parent == parent:
                yield name

    def get_excerpt(self, names: list[str] | None = None) -> Excerpt:
        excerpt = Excerpt('root', {})
        
        def add_chain_inplace(chain: list[Entry], excerpt: Excerpt):
            while chain:
                entry = chain.pop(0)
                if entry.name not in excerpt.children:
                    excerpt.children[entry.name] = Excerpt(entry, {})
                excerpt = excerpt.children[entry.name]
        
        for name in (names if names is not None else list(self._entries)):
            chain = list(self.get_full_path(name))[::-1]
            add_chain_inplace(chain, excerpt)
        
        def count_omitted_inplace(excerpt: Excerpt):
            current_name = excerpt.value.name if excerpt.value != 'root' else None
            excerpt.n_omitted = len([
                entry for entry in self._entries.values()
                if entry.parent == current_name
                and entry.name not in excerpt.children
            ]) if excerpt.children else 0
            for child in excerpt.children.values():
                count_omitted_inplace(child)
            
        count_omitted_inplace(excerpt)

        return excerpt

@dataclass
class Excerpt:
    value: Entry | Literal['root']
    children: dict[str, Excerpt]
    n_omitted: int = -1

    def iter_entries(self) -> Iterable[Entry]:
        if self.value != 'root':
            yield self.value
        for child in self.children.values():
            yield from child.iter_entries()

    def to_lines(self, *, include_text: bool = False) -> list[str]:
        result: list[str] = []
        if self.value != 'root':
            result.append(f'{self.value.name}: {self.value.summary}')
            if include_text:
                result.extend(self.value.text.split('\n'))
        else:
            result.append('<root>')
        if self.n_omitted > 0:
            tab = '├── ' if self.children else '└── '
            result.append(f'{tab}({self.n_omitted} more child entries not shown)')
        for child_idx, child in enumerate(self.children.values()):
            for child_line_idx, line in enumerate(child.to_lines(include_text=include_text)):
                if child_idx == len(self.children) - 1:
                    if child_line_idx == 0:
                        tab = '└── '
                    else:
                        tab = '    '
                else:
                    if child_line_idx == 0:
                        tab = '├── '
                    else:
                        tab = '│   '
                result.append(tab + line)
        return result
    


# from collections.abc import Iterable
# from itertools import chain
# import random
# from bigtree.node.node import Node
# from bigtree.tree.export import print_tree

# def get_excerpt(
#     root: Node,
#     select: Iterable[Node] | int,
#     expand_siblings: bool = False,
#     n_omitted_siblings: bool = True,
#     n_omitted_children: bool = True,
# ) -> Node:
#     if isinstance(select, int):
#         all_descendants = list(root.descendants)
#         select = random.sample(all_descendants, min(select, len(all_descendants)))
#     select = set(select)
#     if expand_siblings:
#         select |= set(chain(*[node.siblings for node in select]))
#     subtree = set(chain(*[node.node_path for node in select]))
            
#     def build_pruned_tree(orig_node: Node) -> Node:
#         new_node = Node(orig_node.name)
#         for child in orig_node.children:
#             if child in subtree:
#                 build_pruned_tree(child).parent = new_node
#         if len(new_node.children) == 0:
#             if n_omitted_children:
#                 n_children = len(list(orig_node.descendants))
#                 if n_children:
#                     new_node.name += f' ({n_children} children omitted)'
#         elif n_omitted_siblings:
#                 n_omitted = len(orig_node.children) - len(new_node.children)
#                 if n_omitted:
#                     Node(f"({n_omitted} more nodes omitted)", parent=new_node)
#         return new_node

#     return build_pruned_tree(root)

# root = Node("Root")
# for i in list("ABCDEFGHIJ"):
#     child = Node(f"Node_{i}", parent=root)
#     for j in range(1, 7):
#         Node(f"Node_{i}{j}", parent=child)

# print_tree(get_excerpt(root, select=3, expand_siblings=True))



