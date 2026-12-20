"""Count stored graph edges, including parallel edges, once per index revision."""

import gzip
import json
import logging
import os
import pickletools
import shutil
import subprocess
import sys
import zlib
from pathlib import Path
from xml.etree import ElementTree

from natural_rag_evals.dashboard.discovery import PROJECT_ROOT, Run, index_artifacts, local_file
from natural_rag_evals.utils import atomic_write


def _source(index: Path) -> Path | None:
    storage = index / "storage"
    for path in (
        index / "graph_chunk_entity_relation.graphml",
        storage / "graph_chunk_entity_relation.graphml",
        storage / "knowledge_graph.gml",
        storage / "graph_igraph_data.pklz",
    ):
        if local_file(path):
            return path
    if storage.is_dir() and not storage.is_symlink():
        graphs = list(storage.rglob("graph.pickle"))
        if len(graphs) == 1 and local_file(graphs[0]):
            return graphs[0]
    if (index / "qdrant_storage").is_dir() and local_file(index / "manifest.json"):
        return index / "manifest.json"
    return None


def _igraph(path: Path) -> tuple[int, int]:
    # igraph.Graph(n, [(u, v), ...], directed, ...). Inspect opcodes only:
    # never execute pickle constructors or load engine-specific attributes.
    opener = gzip.open if path.suffix == ".pklz" else open
    with opener(path, "rb") as stream:
        ops = ((op.name, arg) for op, arg, _ in pickletools.genops(stream)
               if op.name not in {"PROTO", "FRAME", "MEMOIZE", "BINPUT", "LONG_BINPUT"})
        header = [next(ops, None) for _ in range(6)]
        if (None in header or header[0][1] != "igraph" or header[1][1] != "Graph"
                or [item[0] for item in header[2:4]] != ["STACK_GLOBAL", "MARK"]
                or type(header[4][1]) is not int or header[4][1] < 0 or header[5][0] != "EMPTY_LIST"):
            raise ValueError("Unsupported igraph pickle header")
        edges = 0
        for op, _ in ops:
            if op in {"NEWTRUE", "NEWFALSE"}:
                return header[4][1], edges
            if op == "TUPLE2":
                edges += 1
            elif op not in {"MARK", "APPEND", "APPENDS", "BININT", "BININT1", "BININT2", "LONG1"}:
                raise ValueError(f"Unexpected igraph edge opcode {op}")
    raise ValueError("Missing igraph edge list")


def _count(path: Path) -> tuple[int, int] | None:
    nodes = edges = 0
    if path.suffix == ".graphml":
        for _, element in ElementTree.iterparse(path):
            tag = element.tag.rsplit("}", 1)[-1]
            nodes += tag == "node"
            edges += tag == "edge"
            element.clear()
    elif path.suffix == ".gml":
        # NetworkX writes each GML block on its own line, with escaped strings.
        with path.open() as stream:
            depth = 1
            if stream.readline().strip() != "graph [":
                raise ValueError("Expected NetworkX GML")
            for line in stream:
                block = line.strip()
                if depth == 1:
                    nodes += block == "node ["
                    edges += block == "edge ["
                depth += block.endswith("[")
                depth -= block == "]"
            if depth != 0:
                raise ValueError("Incomplete GML")
    elif path.name == "manifest.json":
        script = PROJECT_ROOT / "engines/wikontic/analysis/graph_stats.py"
        if not script.is_file() or not shutil.which(os.getenv("QDRANT_BIN", "qdrant")):
            return None
        result = subprocess.run([sys.executable, script, path.parent], stdout=subprocess.PIPE, check=True)
        stats = json.loads(result.stdout)
        return stats["nodes"], stats["edges"]
    else:
        return _igraph(path)
    return nodes, edges


def graph_stats(run: Run) -> dict[str, int] | None:
    if not run.index_done:
        return None
    cache = run.directory / "graph_stats.json"
    try:
        for index in index_artifacts(run.directory, "index"):
            path = _source(index)
            if path is not None:
                break
        else:
            return None
        stat = path.stat()
        source = [str(path.relative_to(run.directory.parent)), stat.st_size, stat.st_mtime_ns,
                  (index / ".done").stat().st_mtime_ns]
        if local_file(cache):
            try:
                entry = json.loads(cache.read_bytes())
            except (OSError, ValueError):
                entry = None
            if isinstance(entry, dict) and entry.get("source") == source:
                if all(type(entry.get(k)) is int and entry[k] >= 0 for k in ("nodes", "edges")):
                    return {"nodes": entry["nodes"], "edges": entry["edges"]}
        counts = _count(path)
        if counts is None:
            return None
        stats = {"nodes": counts[0], "edges": counts[1]}
    except (OSError, ValueError, EOFError, zlib.error, ElementTree.ParseError, subprocess.SubprocessError) as exc:
        logging.warning("Cannot count graph in %s: %s", run.directory, exc)
        return None
    try:
        atomic_write(cache, json.dumps({"source": source, **stats}, indent=2) + "\n")
    except OSError as exc:
        logging.warning("Cannot write %s: %s", cache, exc)
    return stats
