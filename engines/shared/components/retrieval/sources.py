"""Validate separately mounted indexes before accepting questions."""
import json

from natural_rag.rest_api_rag.index_manifest import index_health
from natural_rag.rest_api_rag.protocol import fingerprint


def retrieval_health(engine, manifest):
    health = index_health(engine, manifest)
    # Agent-built indexes fingerprint original newlines and document paths.
    if manifest and "retrieval_fingerprint" in manifest:
        health["accepts_text_path"] = True
    return health


def retrieval_fingerprint(documents):
    """Match the CLI's default universal newlines and omit injected file paths."""
    return fingerprint([
        dict(doc, text=doc["text"].replace("\r\n", "\n").replace("\r", "\n"),
             metadata={k: v for k, v in doc["metadata"].items() if k != "text_path"})
        for doc in documents
    ])


def compatible_manifest(root, primary):
    manifest = json.loads((root / "manifest.json").read_bytes())
    key = "corpus_fingerprint"
    if "retrieval_fingerprint" in manifest and "retrieval_fingerprint" in primary:
        # File-based indexes must also agree on paths and original newlines.
        matches = manifest[key] == primary[key]
    else:
        matches = manifest.get("retrieval_fingerprint", manifest[key]) == primary.get(
            "retrieval_fingerprint", primary[key])
    if not matches:
        raise ValueError(f"Different corpus at {root}")
    return manifest


def load_guide(root, primary):
    compatible_manifest(root, primary)
    return (root / "llms.txt").read_text(encoding="utf-8")
