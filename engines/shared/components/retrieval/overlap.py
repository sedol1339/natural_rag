"""Reassemble intersecting retrieved passages using verified source offsets."""

from collections import defaultdict
from itertools import zip_longest

from components.retrieval.corpus import read_documents
from components.retrieval.passages import iter_document_passages
from components.retrieval.sources import compatible_manifest, retrieval_fingerprint


class PassageMerger:
    def __init__(self, root, index):
        compatible_manifest(root, index.manifest)
        documents = read_documents(root)
        corpus_hash = index.manifest.get("retrieval_fingerprint", index.manifest["corpus_fingerprint"])
        if retrieval_fingerprint(documents) != corpus_hash:
            raise ValueError(f"Different source corpus at {root}")
        self.documents = {doc["id"]: doc for doc in documents}
        self.ranges = []
        settings = index.manifest["build_settings"]
        reconstructed = iter_document_passages(documents, settings["chunk_size"], settings["chunk_overlap"])
        for row, (saved, passage) in enumerate(zip_longest(index.chunks, reconstructed)):
            if saved is None or passage is None:
                raise ValueError(f"Dense chunk count differs from source reconstruction at row {row}")
            chunk, start, end = passage
            if any(saved.get(key) != value for key, value in chunk.items()):
                raise ValueError(f"Dense chunk at row {row} differs from source reconstruction")
            self.ranges.append((chunk["doc_id"], start, end))

    def merge(self, rows):
        by_document = defaultdict(list)
        for rank, row in enumerate(rows):
            doc_id, start, end = self.ranges[row]
            by_document[doc_id].append((start, end, rank))
        passages = []
        for doc_id, spans in by_document.items():
            doc = self.documents[doc_id]
            groups = []
            for start, end, rank in sorted(spans):
                if groups and start <= groups[-1][1]:
                    prev_start, prev_end, prev_rank = groups.pop()
                    groups.append((prev_start, max(end, prev_end), min(rank, prev_rank)))
                else:
                    groups.append((start, end, rank))
            for start, end, rank in groups:
                passages.append((rank, {"doc_id": doc_id, "title": doc["title"], "text": doc["text"][start:end]}))
        return [passage for _, passage in sorted(passages, key=lambda item: item[0])]
