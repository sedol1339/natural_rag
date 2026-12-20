"""Read-only LightRAG retrieval and OpenAI-compatible tool definitions."""

import json
from pathlib import Path

import networkx as nx
import numpy as np
from nano_vectordb import NanoVectorDB
from openai import OpenAI


# Match the LightRAG 1.5.7 retrieval defaults.
DEFAULT_TOP_N = 40
COSINE_THRESHOLD = 0.2

TOOL_DESCRIPTIONS = {
    "lightrag_local": "Search LightRAG for entities matching specific terms. "
    "Return entity descriptions and the names of their immediate neighbors.",
    "lightrag_global": "Search LightRAG for relationships matching topics or concepts. "
    "Return each relationship description and the names and descriptions of both endpoints.",
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "terms": {
                        "type": "array", "items": {"type": "string"}, "minItems": 1,
                        "description": "Terms to combine into one vector search query.",
                    },
                    "top_n": {"type": "integer", "minimum": 1, "default": DEFAULT_TOP_N},
                },
                "required": ["terms"],
                "additionalProperties": False,
            },
        },
    }
    for name, description in TOOL_DESCRIPTIONS.items()
]


class LightRAGSearch:
    """Load a completed index once and use call_tool to dispatch agent requests."""

    def __init__(
        self, index_dir: Path, embedder: OpenAI, *,
        embed_model: str | None = None, embedding_dim: int | None = None,
    ):
        index_dir = Path(index_dir)
        manifest_path = index_dir / "manifest.json"
        settings = {}
        if manifest_path.is_file():
            settings = json.loads(manifest_path.read_text(encoding="utf-8")).get("build_settings", {})
        self.embed_model = embed_model or settings.get("embed_model")
        dimension = embedding_dim if embedding_dim is not None else settings.get("embedding_dim")
        if not self.embed_model:
            raise ValueError("specify an embedding model when the index manifest has none")
        if type(dimension) is not int or dimension <= 0:
            raise ValueError("specify a positive embedding dimension when the index manifest has none")
        self.embedder = embedder
        self.graph = nx.read_graphml(index_dir / "graph_chunk_entity_relation.graphml")
        if self.graph.is_directed() or self.graph.is_multigraph():
            raise ValueError("expected an undirected LightRAG graph with one edge per pair")

        self.indices = {}
        for name, namespace in (("lightrag_local", "entities"), ("lightrag_global", "relationships")):
            path = index_dir / f"vdb_{namespace}.json"
            if not path.is_file():
                raise FileNotFoundError(f"missing LightRAG vector index: {path}")
            self.indices[name] = NanoVectorDB(dimension, storage_file=str(path))

    def call_tool(
        self, name: str, *, terms: list[str], top_n: int = DEFAULT_TOP_N,
    ) -> list[dict]:
        if name not in self.indices:
            raise ValueError(f"unknown LightRAG tool: {name}")
        if not isinstance(terms, list) or not terms or not all(
            isinstance(term, str) and term.strip() for term in terms
        ):
            raise ValueError("terms must be a nonempty list of nonblank strings")
        if type(top_n) is not int or top_n <= 0:
            raise ValueError("top_n must be a positive integer")

        index = self.indices[name]
        response = self.embedder.embeddings.create(
            model=self.embed_model, input=[", ".join(term.strip() for term in terms)],
        )
        if len(response.data) != 1 or response.data[0].index != 0:
            raise ValueError("expected one embedding for the combined terms")
        vector = np.asarray(response.data[0].embedding, dtype=float)
        if vector.shape != (index.embedding_dim,):
            raise ValueError("query embedding dimension does not match the LightRAG index")
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("query embedding must be finite and have nonzero norm")
        matches = index.query(vector, top_k=top_n, better_than_threshold=COSINE_THRESHOLD)
        if name == "lightrag_local":
            return [
                {
                    **self._entity(match["entity_name"]),
                    "neighbors": sorted(self.graph.neighbors(match["entity_name"])),
                    "score": float(match["__metrics__"]),
                }
                for match in matches
            ]
        return [
            {
                "source": self._entity(match["src_id"]),
                "target": self._entity(match["tgt_id"]),
                "description": self.graph.edges[match["src_id"], match["tgt_id"]].get(
                    "description", "UNKNOWN",
                ),
                "score": float(match["__metrics__"]),
            }
            for match in matches
        ]

    def _entity(self, name: str) -> dict[str, str]:
        return {"name": name, "description": self.graph.nodes[name].get("description", "UNKNOWN")}
