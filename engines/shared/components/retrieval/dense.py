"""Token windows, exact cosine search and on-disk storage."""

from contextlib import ExitStack
import os
from dataclasses import dataclass

import numpy as np
from openai import OpenAI

from natural_rag.rest_api_rag.index_manifest import write_staging_json
from components.retrieval.bm25 import save_passages
from components.retrieval.passages import TOKENIZER, split_documents
from components.retrieval.passages import passage_text as embedding_text
from natural_rag.rest_api_rag.server import parse_json


BATCH_SIZE = 32


def normalize(vectors, count):
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != count or matrix.shape[1] == 0:
        raise ValueError("embedding response has an unexpected shape")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("embeddings must be finite and have nonzero norm")
    return matrix / norms


@dataclass(frozen=True)
class DenseIndex:
    manifest: dict
    chunks: list[dict]
    vectors: np.ndarray

    def search(self, query_vector, top_k, *, include_chunk_index=False, expand_neighbors=False):
        if query_vector.shape != self.vectors.shape[1:]:
            raise ValueError("query embedding dimension does not match the index")
        scores = self.vectors @ query_vector
        ranked = np.argsort(-scores, kind="stable")[:top_k]
        indices = self.with_neighbors(ranked) if expand_neighbors else ranked
        matches = [{**self.chunks[row], "score": float(scores[row])} for row in indices]
        if include_chunk_index:
            for row, match in zip(indices, matches):
                match["chunk_index"] = int(row)
        return matches

    def with_neighbors(self, ranked):
        # Chunk rows follow corpus order and each document's window order.
        selected = dict.fromkeys(ranked[:10])
        for row in ranked[:5]:
            doc_id = self.chunks[row]["doc_id"]
            for neighbor in (row - 1, row + 1):
                if 0 <= neighbor < len(self.chunks) and self.chunks[neighbor]["doc_id"] == doc_id:
                    selected.setdefault(neighbor)
        # Dict insertion order keeps ranked hits first and deduplicates by row.
        selected.update(dict.fromkeys(ranked))
        return list(selected)[:len(ranked)]

    def save(self, path, *, build_bm25=False):
        write_staging_json(path / "chunks.json", self.chunks, mode="xb")
        with (path / "vectors.npy").open("xb") as file:
            np.save(file, self.vectors, allow_pickle=False)
            file.flush()
            os.fsync(file.fileno())
        if build_bm25:
            # FTS row IDs must follow the vector index's chunk order.
            save_passages(path / "passages.sqlite3", self.chunks)
        write_staging_json(path / "manifest.json", self.manifest, mode="xb")

    @classmethod
    def load(cls, path, manifest):
        chunks = parse_json((path / "chunks.json").read_bytes())
        vectors = np.load(path / "vectors.npy", allow_pickle=False)
        return cls(manifest, chunks, vectors)


class DenseRetriever:
    def __init__(self, resources: ExitStack, settings):
        self.expand_neighbors = getattr(settings, "expand_neighbors", False)
        self.build_settings = {
            "embed_base_url": settings.embed_base_url,
            "embed_model": settings.embed_model,
            "embed_query_prefix": settings.embed_query_prefix,
            "embed_document_prefix": getattr(settings, "embed_document_prefix", ""),
            "tokenizer": TOKENIZER,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        }
        self.embedder = resources.enter_context(
            OpenAI(base_url=settings.embed_base_url, api_key=settings.embed_api_key)
        )

    def load(self, path, manifest):
        # The same embedding model can be served at a different endpoint.
        stored_settings = {"embed_document_prefix": "", **manifest["build_settings"]}
        if any(stored_settings[key] != value
               for key, value in self.build_settings.items() if key != "embed_base_url"):
            raise ValueError("Incompatible dense settings")
        return DenseIndex.load(path, manifest)

    def embed(self, texts):
        response = self.embedder.embeddings.create(
            model=self.build_settings["embed_model"], input=texts, encoding_format="float",
        )
        rows = sorted(response.data, key=lambda row: row.index)
        if [row.index for row in rows] != list(range(len(texts))):
            raise ValueError("embedding response indices do not match the request")
        return normalize([row.embedding for row in rows], len(texts))

    def embed_chunks(self, chunks):
        prefix = self.build_settings["embed_document_prefix"]
        return np.concatenate([
            self.embed([prefix + embedding_text(chunk) for chunk in chunks[start:start + BATCH_SIZE]])
            for start in range(0, len(chunks), BATCH_SIZE)
        ])

    def build(self, documents, manifest, *, files=None):
        manifest["build_settings"] = self.build_settings
        chunks = split_documents(
            documents, self.build_settings["chunk_size"], self.build_settings["chunk_overlap"],
        )
        if files is not None:
            for chunk in chunks:
                chunk["file"] = files[chunk["doc_id"]]
        return DenseIndex(manifest, chunks, self.embed_chunks(chunks))

    def search(self, index, question, top_k, *, include_chunk_index=False):
        vector = self.embed([self.build_settings["embed_query_prefix"] + question])[0]
        return index.search(vector, top_k, include_chunk_index=include_chunk_index,
                            expand_neighbors=self.expand_neighbors)
