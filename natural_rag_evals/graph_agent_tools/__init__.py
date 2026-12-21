"""Read-only LightRAG retrieval and OpenAI-compatible tool definitions."""

import json
import re
from collections.abc import Iterator
from functools import cached_property
from itertools import islice
from pathlib import Path

import networkx as nx
import numpy as np
from nano_vectordb import NanoVectorDB
from openai import OpenAI


# Match the LightRAG 1.5.7 retrieval defaults.
DEFAULT_TOP_N = 40
COSINE_THRESHOLD = 0.2
MAX_NEIGHBORS = 100
MAX_CHUNK_CHARS = 5000
DEFAULT_TEXT_TOP_N = 20
_SNIPPET_CONTEXT = 100
READ_NODE_TOOL = "graph_read_node"
READ_EDGE_TOOL = "graph_read_edge"
READ_CHUNKS_TOOL = "graph_read_node_chunks"
TEXT_SEARCH_TOOL = "graph_text_search"
_SEARCH_NAMESPACES = {"graph_local": "entities", "graph_global": "relationships"}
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


def _snippet(text: str, match: re.Match[str]) -> str:
    start = max(0, match.start() - _SNIPPET_CONTEXT)
    end = min(len(text), match.end() + _SNIPPET_CONTEXT)
    return ("… " if start else "") + text[start:end] + (" …" if end < len(text) else "")


TOOL_DESCRIPTIONS = {
    "graph_local": "Vector search for entities such as named items, places, characters, or concepts. "
    f"Return each entity's name, description, and neighbor names. {_SEARCH_PREVIEW} {_NEIGHBOR_LIMIT}",
    "graph_global": "Vector search for actions, interactions, and relationships between entities. "
    f"Return each relationship's description and both endpoints' names and descriptions. {_SEARCH_PREVIEW}",
    READ_NODE_TOOL: "Read one or more vertices by exact entity name. Return a list in the requested order. "
    "For each vertex, return its name, full description, "
    "and pairs containing the neighbor name and the first sentence of the relationship description, "
    "followed by ` ...` if more sentences follow. "
    f"{_NEIGHBOR_LIMIT} Follow neighbor names to traverse the graph. "
    "Use graph_read_edge to read a complete relationship description. "
    "A missing vertex has its name and an error.",
    READ_EDGE_TOOL: "Read the full description of an edge between two exact entity names. "
    "Return the source and target names and the full relationship description. Either endpoint order is valid.",
    READ_CHUNKS_TOOL: "Read the source text chunks for one vertex by exact entity name. "
    f"Return an array of chunk texts in index order with at most {MAX_CHUNK_CHARS} characters total. "
    "The final returned chunk may be cut short.",
    TEXT_SEARCH_TOOL: "Find a literal word or phrase without regard to case. "
    "Search entity names first, then entity descriptions, edge descriptions, and original source chunks. "
    "Each hit has type and text. A name hit contains the entity name. A description hit includes node "
    "and a matching excerpt. An edge hit includes source and target and the full description. "
    "A source hit includes name and a matching excerpt. Return up to top_n hits in total "
    f"(default {DEFAULT_TEXT_TOP_N}).",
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
_READ_EDGE_PARAMETERS = {
    "type": "object",
    "properties": {
        "source": {"type": "string", "minLength": 1, "description": "Exact name of one endpoint."},
        "target": {"type": "string", "minLength": 1, "description": "Exact name of the other endpoint."},
    },
    "required": ["source", "target"],
    "additionalProperties": False,
}
_READ_CHUNKS_PARAMETERS = {
    "type": "object",
    "properties": {
        "entity_name": {
            "type": "string", "minLength": 1,
            "description": "Exact name of an entity in the graph, as returned by the tools.",
        },
    },
    "required": ["entity_name"],
    "additionalProperties": False,
}
_TEXT_SEARCH_PARAMETERS = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1, "description": "Literal text to find."},
        "top_n": {"type": "integer", "minimum": 1, "default": DEFAULT_TEXT_TOP_N},
    },
    "required": ["query"],
    "additionalProperties": False,
}
_TOOL_PARAMETERS = {
    **dict.fromkeys(_SEARCH_NAMESPACES, _SEARCH_PARAMETERS),
    READ_NODE_TOOL: _READ_NODE_PARAMETERS,
    READ_EDGE_TOOL: _READ_EDGE_PARAMETERS,
    READ_CHUNKS_TOOL: _READ_CHUNKS_PARAMETERS,
    TEXT_SEARCH_TOOL: _TEXT_SEARCH_PARAMETERS,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": _TOOL_PARAMETERS[name],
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
        index_dir = self.index_dir = Path(index_dir)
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

    def call_tool(self, name: str, **arguments) -> list[dict] | list[str] | dict:
        if name == READ_NODE_TOOL:
            if "entity_names" in arguments:
                return self.read_nodes(**arguments)
            return self.read_node(**arguments)
        if name == READ_EDGE_TOOL:
            return self.read_edge(**arguments)
        if name == READ_CHUNKS_TOOL:
            return self.read_node_chunks(**arguments)
        if name == TEXT_SEARCH_TOOL:
            return self.text_search(**arguments)
        if name not in _SEARCH_NAMESPACES:
            raise ValueError(f"unknown LightRAG tool: {name}")
        return self._search(name, **arguments)

    def read_nodes(self, *, entity_names: list[str] | str) -> list[dict]:
        if isinstance(entity_names, str):
            entity_names = [entity_names]
        if not isinstance(entity_names, list) or not entity_names or not all(
            isinstance(name, str) and name.strip() for name in entity_names
        ):
            raise ValueError("entity_names must be a nonempty list of nonblank strings")
        return [
            self.read_node(entity_name=resolved)
            if (resolved := self._find_entity(name)) is not None
            else {"name": name, "error": f"unknown LightRAG entity: {name!r}"}
            for name in entity_names
        ]

    def read_node(self, *, entity_name: str) -> dict:
        entity_name = self._require_entity(entity_name)
        return {
            "name": entity_name,
            "description": self._node_description(entity_name),
            "neighbors": [
                (
                    neighbor,
                    _first_sentence(self._edge_description(entity_name, neighbor), ellipsis=True),
                )
                for neighbor in self._top_neighbors(entity_name)
            ],
        }

    def read_edge(self, *, source: str, target: str) -> dict[str, str]:
        source = self._require_entity(source)
        target = self._require_entity(target)
        if not self.graph.has_edge(source, target):
            raise ValueError(f"no LightRAG edge between {source!r} and {target!r}")
        return {"source": source, "target": target, "description": self._edge_description(source, target)}

    def read_node_chunks(self, *, entity_name: str) -> list[str]:
        entity_name = self._require_entity(entity_name)
        remaining = MAX_CHUNK_CHARS
        texts = []
        for chunk_id in self._node_chunk_ids(entity_name):
            text = self._chunk_text(chunk_id)[:remaining]
            texts.append(text)
            remaining -= len(text)
            if remaining == 0:
                break
        return texts

    def text_search(self, *, query: str, top_n: int = DEFAULT_TEXT_TOP_N) -> list[dict[str, str]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonblank string")
        if type(top_n) is not int or top_n <= 0:
            raise ValueError("top_n must be a positive integer")
        pattern = re.compile(r"\s+".join(re.escape(word) for word in query.split()), re.IGNORECASE)
        return list(islice(self._text_matches(pattern), top_n))

    def _text_matches(self, pattern: re.Pattern[str]) -> Iterator[dict[str, str]]:
        names = sorted(self.graph)
        for name in names:
            if pattern.search(name):
                yield {"type": "name", "text": name}

        for name in names:
            description = self.graph.nodes[name].get("description", "")
            if match := pattern.search(description):
                yield {"type": "description", "node": name, "text": _snippet(description, match)}

        for source, target in sorted(tuple(sorted(edge)) for edge in self.graph.edges):
            description = self.graph.edges[source, target].get("description", "")
            if pattern.search(description):
                yield {"type": "edge", "source": source, "target": target, "text": description}

        # A source chunk can be linked to many vertices. Search its text once per query.
        excerpts: dict[str, str | None] = {}
        for name in names:
            for chunk_id in self._node_chunk_ids(name):
                if chunk_id not in excerpts:
                    text = self._chunk_text(chunk_id)
                    match = pattern.search(text)
                    excerpts[chunk_id] = _snippet(text, match) if match else None
                if (excerpt := excerpts[chunk_id]) is not None:
                    yield {"type": "source", "name": name, "text": excerpt}

    def _node_chunk_ids(self, name: str) -> list[str]:
        entry = self._entity_chunks.get(name)
        if entry is not None:
            return entry["chunk_ids"]
        source_ids = self.graph.nodes[name].get("source_id", "")
        return source_ids.split("<SEP>") if source_ids else []

    def _chunk_text(self, chunk_id: str) -> str:
        if chunk_id not in self._text_chunks:
            raise ValueError(f"missing LightRAG text chunk: {chunk_id!r}")
        return self._text_chunks[chunk_id]["content"]

    @cached_property
    def _entity_chunks(self) -> dict:
        path = self.index_dir / "kv_store_entity_chunks.json"
        return json.loads(path.read_bytes()) if path.is_file() else {}

    @cached_property
    def _text_chunks(self) -> dict:
        path = self.index_dir / "kv_store_text_chunks.json"
        if not path.is_file():
            raise ValueError(f"missing LightRAG text chunk store: {path}")
        return json.loads(path.read_bytes())

    def _find_entity(self, name: str) -> str | None:
        if name in self.graph:
            return name
        if len(name) >= 2 and (name[0], name[-1]) in (
            ('"', '"'), ("'", "'"), ("«", "»"), ("“", "”"), ("‘", "’"),
        ):
            unquoted = name[1:-1]
            if unquoted in self.graph:
                return unquoted
        return None

    def _require_entity(self, name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("entity_name must be a nonblank string")
        resolved = self._find_entity(name)
        if resolved is None:
            raise ValueError(f"unknown LightRAG entity: {name!r}")
        return resolved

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
        if name == "graph_local":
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
