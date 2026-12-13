import pickle
from pathlib import Path

from entry_models import Entry
from tree import TreeKnowledgeBase


class _BaselineUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if name == "Entry" and module in {"struct", "natural_rag.baseline.struct"}:
            return Entry
        return super().find_class(module, name)


def load_trusted_index(path: Path) -> TreeKnowledgeBase:
    """Rebuild the search index from a pickle supplied by a trusted operator.

    Unpickling can execute code. The class remapping only handles old names.
    """
    with path.open("rb") as file:
        entries = _BaselineUnpickler(file).load()
    if not isinstance(entries, dict) or any(
        not isinstance(entry, Entry) or key != entry.name for key, entry in entries.items()
    ):
        raise ValueError(f"Expected a Baseline entry dictionary in {path}")
    return TreeKnowledgeBase.from_entries(entries.values())
