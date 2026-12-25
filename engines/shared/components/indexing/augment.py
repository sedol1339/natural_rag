"""Combine benchmark documents with previously generated ROC or ROCsub summaries."""

from pathlib import Path

from components.retrieval.corpus import read_documents, valid_path
from components.retrieval.sources import compatible_manifest, retrieval_fingerprint
from natural_rag.rest_api_rag.protocol import fingerprint, validate_documents


def _combine(originals, summaries, manifest, **sources):
    documents = validate_documents(originals + summaries)
    # Keep corpus_fingerprint tied to the benchmark for health checks and index reuse.
    manifest.update(index_sources=sources, roc_documents=len(summaries),
                    indexed_corpus_fingerprint=fingerprint(documents))
    return documents


def load_roc_corpus(plain_dir, roc_dir, manifest):
    plain = compatible_manifest(plain_dir, manifest)
    roc = compatible_manifest(roc_dir, plain)
    originals = read_documents(plain_dir)
    if retrieval_fingerprint(originals) != manifest["corpus_fingerprint"]:
        raise ValueError("Plain documents do not match the dataset")
    summaries = read_documents(roc_dir)
    if (roc.get("roc_documents") != len(summaries)
            or any(doc["metadata"].get("generated_by") != "roc" for doc in summaries)):
        raise ValueError("Invalid ROC summaries")
    return _combine(originals, summaries, manifest, plain=plain["index_id"], roc=roc["index_id"])


def merge_rocsub(source, originals, paths, manifest):
    """Import only catalogued final files, keeping benchmark identity and source paths."""
    from components.indexing.rocsub import read_text

    source_manifest = compatible_manifest(source, manifest)
    summaries = read_documents(source)
    if not summaries or source_manifest.get("roc_documents") != len(summaries):
        raise ValueError("Invalid ROCsub document count")
    guide = read_text(source / "llms.txt", allow_empty=True)
    used = {Path(path).parts[1] for path in paths}
    for doc in summaries:
        metadata = doc["metadata"]
        original = metadata.get("text_path")
        if metadata.get("generated_by") != "rocsub" or not valid_path(original):
            raise ValueError("Invalid ROCsub document")
        base = Path(original).name.removeprefix("autosummary_")
        name = "autosummary_" + base
        number = 1
        while name in used:
            number += 1
            name = f"autosummary_{number}_{base}"
        used.add(name)
        metadata.update(rocsub_path=original, text_path=name)
    return _combine(originals, summaries, manifest, **{"roc+": source_manifest["index_id"]}), guide
