"""Read and write documents and their catalog."""

import json

from natural_rag.rest_api_rag.index_manifest import INDEX_DONE
from natural_rag.rest_api_rag.protocol import validate_documents


def valid_path(path):
    return (isinstance(path, str) and not any(c in path for c in "\x00\r\n")
            and all(part not in ("", ".", "..") for part in path.split("/")))


def filename(i, doc):
    if "text_path" in doc["metadata"]:
        path = doc["metadata"]["text_path"]
        if not valid_path(path):
            raise ValueError("invalid metadata.text_path")
        return f"docs/{path}"
    # Older API clients may supply arbitrary IDs with no source filename.
    return f"docs/{i:06d}.txt"


def document_paths(documents):
    paths = [filename(i, doc) for i, doc in enumerate(documents, 1)]
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate document path")
    return paths


def write_documents(root, documents, paths, *, mode):
    with (root / "catalog.jsonl").open(mode, encoding="utf-8") as catalog:
        for path, doc in zip(paths, documents, strict=True):
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as file:
                file.write(doc["text"].encode())
            entry = {k: v for k, v in doc.items() if k != "text"}
            print(json.dumps(dict(entry, file=path), ensure_ascii=False), file=catalog)


def catalog_entries(root):
    with (root / "catalog.jsonl").open(encoding="utf-8") as entries:
        for line in entries:
            yield json.loads(line)


def read_documents(root):
    """Read only catalogued files, with the same newline handling as the CLI."""
    root = root.resolve()
    catalog = root / "catalog.jsonl"
    if not (root / INDEX_DONE).is_file() or catalog.is_symlink():
        raise ValueError(f"Invalid document index at {root}")
    documents = []
    for doc in catalog_entries(root):
        path = doc.pop("file", None) if isinstance(doc, dict) else None
        if not valid_path(path) or not path.startswith("docs/"):
            raise ValueError(f"Invalid catalog path at {root}")
        file = root / path
        if file.resolve() != file or not file.is_file():
            raise ValueError(f"Invalid document file: {file}")
        doc["text"] = file.read_text(encoding="utf-8")
        documents.append(doc)
    return validate_documents(documents)
