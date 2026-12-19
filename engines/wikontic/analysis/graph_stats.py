"""Count Wikontic triplets on a temporary copy of the saved collection."""

from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from render_graph import SEPARATOR, graph_data, open_qdrant, sanitize_prefix, scroll_payloads


def graph_stats(index: Path) -> dict[str, int]:
    manifest = json.loads((index / "manifest.json").read_bytes())
    collection = sanitize_prefix(manifest["collection_prefix"]) + SEPARATOR + "triplets"
    source = index / "qdrant_storage/collections" / collection
    if source.resolve() != source or any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError("Unexpected symlink in Qdrant collection")
    with TemporaryDirectory() as temp:
        storage = Path(temp)
        shutil.copytree(source, storage / "collections" / collection)
        with open_qdrant(storage, None, os.getenv("QDRANT_BIN", "qdrant")) as (url, key):
            rows = scroll_payloads(url, collection, api_key=key,
                                   payload_fields=["subject", "relation", "object"])
    if rows is None:
        raise ValueError("Missing triplets collection")
    names, edges = graph_data(rows)
    return {"nodes": len(names), "edges": len(edges)}


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        stats = graph_stats(Path(sys.argv[1]).resolve())
    print(json.dumps(stats))
