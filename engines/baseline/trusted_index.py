import pickle
from pathlib import Path

from entry_models import Entry
from tree import TreeKnowledgeBase


def load_trusted_index(path: Path) -> TreeKnowledgeBase:
    """Rebuild the search index from a pickle supplied by a trusted operator.

    Unpickling can execute code.
    """
    with path.open("rb") as file:
        entries = pickle.load(file)
    if not isinstance(entries, dict) or any(
        not isinstance(entry, Entry) or key != entry.name for key, entry in entries.items()
    ):
        raise ValueError(f"Expected a Baseline entry dictionary in {path}")
    return TreeKnowledgeBase.from_entries(entries.values())
