"""Token windows, exact cosine search and on-disk storage."""

import os
from dataclasses import dataclass

import numpy as np
import tiktoken

from natural_rag_evals.rest_api_rag.index_manifest import (
    index_file_checksums,
    validate_manifest_identifiers,
    write_staging_json,
)
from natural_rag_evals.rest_api_rag.protocol import validate_agent_description
from natural_rag_evals.rest_api_rag.server import parse_json


TOKENIZER = "cl100k_base"
INDEX_FILES = ("chunks.json", "vectors.npy")
ENGINE_VERSION = "0.1.0"


def split_documents(documents, chunk_size, chunk_overlap):
    tokenizer = tiktoken.get_encoding(TOKENIZER)
    chunks = []
    for doc in documents:
        text = doc["text"].strip()
        tokens = tokenizer.encode_ordinary(text)
        _, offsets = tokenizer.decode_with_offsets(tokens)
        offsets.append(len(text))
        for start in range(0, len(tokens), chunk_size - chunk_overlap):
            end = min(start + chunk_size, len(tokens))
            fragment = text[offsets[start]:offsets[end]].strip()
            if fragment:
                chunks.append({"doc_id": doc["id"], "title": doc["title"], "text": fragment})
            if end == len(tokens):
                break
    return chunks


def embedding_text(chunk):
    title = chunk["title"]
    return f"{title}\n\n{chunk['text']}" if title else chunk["text"]


def normalize(vectors, count):
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != count or matrix.shape[1] == 0:
        raise ValueError("embedding response has an unexpected shape")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("embeddings must be finite and have nonzero norm")
    return matrix / norms


def checksums(path):
    return index_file_checksums(path, INDEX_FILES, invalid_file="missing Dense index file")


@dataclass(frozen=True)
class DenseIndex:
    manifest: dict
    chunks: list[dict]
    vectors: np.ndarray

    def search(self, query_vector, top_k):
        if query_vector.shape != self.vectors.shape[1:]:
            raise ValueError("query embedding dimension does not match the index")
        scores = self.vectors @ query_vector
        indices = np.argsort(-scores, kind="stable")[:top_k]
        return [{**self.chunks[row], "score": float(scores[row])} for row in indices]

    def save(self, path):
        write_staging_json(path / "chunks.json", self.chunks, mode="xb")
        with (path / "vectors.npy").open("xb") as file:
            np.save(file, self.vectors, allow_pickle=False)
            file.flush()
            os.fsync(file.fileno())
        write_staging_json(
            path / "manifest.json", {**self.manifest, "checksums": checksums(path)}, mode="xb",
        )

    @classmethod
    def load(cls, path, build_settings):
        manifest = parse_json((path / "manifest.json").read_bytes())
        if not isinstance(manifest, dict) or manifest.get("engine_version") != ENGINE_VERSION:
            raise ValueError("incompatible Dense index version")
        if manifest.get("build_settings") != build_settings:
            raise ValueError("Dense index was created with different build settings")
        validate_manifest_identifiers(manifest)
        validate_agent_description(manifest.get("agent_description"))
        if manifest.get("params") != {} or manifest.get("checksums") != checksums(path):
            raise ValueError("Dense index files do not match the manifest")
        chunks = parse_json((path / "chunks.json").read_bytes())
        vectors = np.load(path / "vectors.npy", allow_pickle=False)
        if (
            not isinstance(chunks, list) or not chunks
            or vectors.dtype != np.float32 or vectors.ndim != 2
            or vectors.shape[0] != len(chunks) or vectors.shape[1] == 0
        ):
            raise ValueError("invalid Dense index contents")
        return cls(manifest, chunks, vectors)
