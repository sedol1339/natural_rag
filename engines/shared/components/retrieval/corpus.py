"""Read documents from a catalogued corpus index."""

import json

from natural_rag_evals.rest_api_rag.index_manifest import INDEX_DONE
from natural_rag_evals.rest_api_rag.protocol import validate_documents


def read_documents(root):
    """Read only catalogued files, with the same newline handling as the CLI."""
    root = root.resolve()
    catalog = root / "catalog.jsonl"
    if not (root / INDEX_DONE).is_file() or catalog.is_symlink():
        raise ValueError(f"Invalid document index at {root}")
    documents = []
    with catalog.open(encoding="utf-8") as entries:
        for line in entries:
            doc = json.loads(line)
            path = doc.pop("file", None) if isinstance(doc, dict) else None
            if (not isinstance(path, str) or not path.startswith("docs/")
                    or any(c in path for c in "\x00\r\n")
                    or any(part in ("", ".", "..") for part in path.split("/"))):
                raise ValueError(f"Invalid catalog path at {root}")
            file = root / path
            if file.resolve() != file or not file.is_file():
                raise ValueError(f"Invalid document file: {file}")
            doc["text"] = file.read_text(encoding="utf-8")
            documents.append(doc)
    return validate_documents(documents)
