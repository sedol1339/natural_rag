"""Materialize source documents and their catalog."""

import json

from natural_rag_evals.agent_sandbox.tools import valid_path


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
