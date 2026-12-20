"""Read-only LightRAG retrieval and OpenAI-compatible tool definitions."""

import json
import re
from pathlib import Path

import networkx as nx
import numpy as np
from nano_vectordb import NanoVectorDB
from openai import OpenAI


# Match the LightRAG 1.5.7 retrieval defaults.
DEFAULT_TOP_N = 40
COSINE_THRESHOLD = 0.2
MAX_NEIGHBORS = 100
READ_NODE_TOOL = "lightrag_read_node"
_SEARCH_NAMESPACES = {"lightrag_local": "entities", "lightrag_global": "relationships"}
_SEARCH_PREVIEW = "Each description contains its first sentence, followed by ` ...` if more sentences follow."
_NEIGHBOR_LIMIT = f"Return up to {MAX_NEIGHBORS} immediate neighbors per entity, highest graph degree first."

_SENTENCE_END = re.compile(r"""(?:[.!?…]+["'”’»)\]]*(?=\s|$)|[。！？]+["'”’»)\]]*)""")
_ABBREVIATION_END = re.compile(r"\b(?:e\.g|i\.e|vs|mr|mrs|ms|dr|prof)\.$", re.IGNORECASE)


def _first_sentence(description: str, *, ellipsis: bool = False) -> str:
    # LightRAG joins descriptions from different sources with <SEP>.
    sections = [text.strip() for text in description.split("<SEP>") if text.strip()]
    if not sections:
        return ""
    first = sections[0]
    end = len(first)
    for boundary in _SENTENCE_END.finditer(first):
        if not _ABBREVIATION_END.search(first, 0, boundary.end()):
            end = boundary.end()
            break
    suffix = " ..." if ellipsis and (end < len(first) or len(sections) > 1) else ""
    return first[:end] + suffix


TOOL_DESCRIPTIONS = {
    "lightrag_local": "Vector search for entities such as named items, places, characters, or concepts. "
    f"Return each entity's name, description, and neighbor names. {_SEARCH_PREVIEW} {_NEIGHBOR_LIMIT}",
    "lightrag_global": "Vector search for actions, interactions, and relationships between entities. "
    f"Return each relationship's description and both endpoints' names and descriptions. {_SEARCH_PREVIEW}",
    READ_NODE_TOOL: "Read one or more vertices by exact entity name. Return a list in the requested order. "
    "For each vertex, return its name, full description, "
    "and triples containing the neighbor name, the first sentence of the neighbor's description, "
    f"and the full relationship description. {_NEIGHBOR_LIMIT} Follow neighbor names to traverse the graph. "
    "A missing vertex has its name and an error.",
}

_SEARCH_PARAMETERS = {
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
}
_READ_NODE_PARAMETERS = {
    "type": "object",
    "properties": {
        "entity_names": {
            "type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1,
            "description": "Exact names of entities in the graph, as returned by the tools.",
        },
    },
    "required": ["entity_names"],
    "additionalProperties": False,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": _READ_NODE_PARAMETERS if name == READ_NODE_TOOL else _SEARCH_PARAMETERS,
        },
    }
    for name, description in TOOL_DESCRIPTIONS.items()
]


class LightRAGSearch:
    """Load a completed index once and use call_tool to dispatch agent requests."""

    def __init__(
        self, index_dir: Path, embedder: OpenAI | None = None, *,
        embed_model: str | None = None, embedding_dim: int | None = None,
    ):
        index_dir = Path(index_dir)
        self.graph = nx.read_graphml(index_dir / "graph_chunk_entity_relation.graphml")
        if self.graph.is_directed() or self.graph.is_multigraph():
            raise ValueError("expected an undirected LightRAG graph with one edge per pair")

        self.embedder = embedder
        self.embed_model = embed_model
        self.indices = {}
        if embedder is None:
            return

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
        for name, namespace in _SEARCH_NAMESPACES.items():
            path = index_dir / f"vdb_{namespace}.json"
            if not path.is_file():
                raise FileNotFoundError(f"missing LightRAG vector index: {path}")
            self.indices[name] = NanoVectorDB(dimension, storage_file=str(path))

    def call_tool(self, name: str, **arguments) -> list[dict] | dict:
        if name == READ_NODE_TOOL:
            if "entity_names" in arguments:
                return self.read_nodes(**arguments)
            return self.read_node(**arguments)
        if name not in _SEARCH_NAMESPACES:
            raise ValueError(f"unknown LightRAG tool: {name}")
        return self._search(name, **arguments)

    def read_nodes(self, *, entity_names: list[str]) -> list[dict]:
        if not isinstance(entity_names, list) or not entity_names or not all(
            isinstance(name, str) and name.strip() for name in entity_names
        ):
            raise ValueError("entity_names must be a nonempty list of nonblank strings")
        return [
            self.read_node(entity_name=name)
            if name in self.graph else {"name": name, "error": f"unknown LightRAG entity: {name!r}"}
            for name in entity_names
        ]

    def read_node(self, *, entity_name: str) -> dict:
        if not isinstance(entity_name, str) or not entity_name.strip():
            raise ValueError("entity_name must be a nonblank string")
        if entity_name not in self.graph:
            raise ValueError(f"unknown LightRAG entity: {entity_name!r}")
        return {
            "name": entity_name,
            "description": self._node_description(entity_name),
            "neighbors": [
                (
                    neighbor,
                    _first_sentence(self._node_description(neighbor)),
                    self._edge_description(entity_name, neighbor),
                )
                for neighbor in self._top_neighbors(entity_name)
            ],
        }

    def _search(
        self, name: str, *, terms: list[str], top_n: int = DEFAULT_TOP_N,
    ) -> list[dict]:
        if self.embedder is None:
            raise ValueError("an embedding client is required for vector search")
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
                    **self._entity_preview(match["entity_name"]),
                    "neighbors": self._top_neighbors(match["entity_name"]),
                }
                for match in matches
            ]
        return [
            {
                "source": self._entity_preview(match["src_id"]),
                "target": self._entity_preview(match["tgt_id"]),
                "description": _first_sentence(
                    self._edge_description(match["src_id"], match["tgt_id"]), ellipsis=True,
                ),
            }
            for match in matches
        ]

    def _entity_preview(self, name: str) -> dict[str, str]:
        return {"name": name, "description": _first_sentence(self._node_description(name), ellipsis=True)}

    def _node_description(self, name: str) -> str:
        return self.graph.nodes[name].get("description", "UNKNOWN")

    def _top_neighbors(self, name: str) -> list[str]:
        degree = self.graph.degree
        return sorted(self.graph.neighbors(name), key=lambda neighbor: (-degree[neighbor], neighbor))[:MAX_NEIGHBORS]

    def _edge_description(self, source: str, target: str) -> str:
        return self.graph.edges[source, target].get("description", "UNKNOWN")
