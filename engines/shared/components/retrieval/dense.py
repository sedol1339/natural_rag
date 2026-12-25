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


OPENAI_URL = "https://api.openai.com/v1"
QWEN_QUERY_PREFIX = (
    "Instruct: Given a question, retrieve relevant passages that answer the question\nQuery: "
)
BATCH_SIZE = 32


def add_dense_arguments(parser):
    parser.add_argument("--embed-base-url", default=os.environ.get("EMBED_BASE_URL", OPENAI_URL))
    parser.add_argument("--embed-api-key", default=os.environ.get("EMBED_API_KEY"))
    parser.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "text-embedding-3-small"))
    parser.add_argument("--embed-query-prefix", default=os.environ.get("EMBED_QUERY_PREFIX"))
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)


def validate_dense_arguments(parser, args):
    args.embed_base_url = args.embed_base_url.rstrip("/")
    if not args.embed_api_key and args.embed_base_url == args.openai_base_url.rstrip("/"):
        args.embed_api_key = args.openai_api_key
    if not args.embed_api_key:
        parser.error("set EMBED_API_KEY or use the generation endpoint with OPENAI_API_KEY")
    if args.embed_query_prefix is None:
        model = args.embed_model.rsplit("/", 1)[-1].lower().split(":", 1)[0]
        args.embed_query_prefix = QWEN_QUERY_PREFIX if model.startswith("qwen3-embedding") else ""
    if not 0 <= args.chunk_overlap < args.chunk_size or args.chunk_size < 8:
        parser.error("require chunk size >= 8 and 0 <= chunk overlap < chunk size")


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

    def search(self, query_vector, top_k, *, include_chunk_index=False):
        if query_vector.shape != self.vectors.shape[1:]:
            raise ValueError("query embedding dimension does not match the index")
        scores = self.vectors @ query_vector
        indices = np.argsort(-scores, kind="stable")[:top_k]
        matches = [{**self.chunks[row], "score": float(scores[row])} for row in indices]
        if include_chunk_index:
            for row, match in zip(indices, matches):
                match["chunk_index"] = int(row)
        return matches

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
        self.build_settings = {
            "embed_base_url": settings.embed_base_url,
            "embed_model": settings.embed_model,
            "embed_query_prefix": settings.embed_query_prefix,
            "tokenizer": TOKENIZER,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        }
        self.embedder = resources.enter_context(
            OpenAI(base_url=settings.embed_base_url, api_key=settings.embed_api_key)
        )

    def load(self, path, manifest):
        # The same embedding model can be served at a different endpoint.
        if any(manifest["build_settings"][key] != value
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
        return np.concatenate([
            self.embed([embedding_text(chunk) for chunk in chunks[start:start + BATCH_SIZE]])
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
        return index.search(vector, top_k, include_chunk_index=include_chunk_index)
