"""Render the triplets of a Wikontic index as an SVG using Graphviz sfdp."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.bundle import free_port, start_qdrant  # noqa: E402
from components.graph_health import scroll_payloads  # noqa: E402
from components.wikontic_prefix import SEPARATOR, sanitize_prefix  # noqa: E402


@contextmanager
def open_qdrant(storage: Path, url: str | None, binary: str):
    if url:
        yield url.rstrip("/"), os.environ.get("WIKONTIC_QDRANT_API_KEY")
        return

    executable = shutil.which(binary)
    if executable is None:
        raise ValueError(f"Qdrant executable not found: {binary}. Set --qdrant-bin or --qdrant-url.")
    with TemporaryDirectory(prefix="wikontic-render-") as temp_dir:
        cwd = Path(temp_dir)
        log_path = cwd / "qdrant.log"
        try:
            process, url = start_qdrant(str(Path(executable).resolve()), storage, free_port(),
                                        log_path, cwd=cwd)
        except SystemExit as exc:
            if log_path.is_file() and log_path.stat().st_size:
                with log_path.open("rb") as log:
                    log.seek(max(0, log_path.stat().st_size - 4000))
                    print(log.read().decode(errors="replace"), file=sys.stderr)
            raise ValueError(str(exc)) from exc
        try:
            yield url, None
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def graph_description(rows: list[dict], label_count: int) -> tuple[str, int, int]:
    relations = defaultdict(Counter)
    for row in rows:
        subject, relation, obj = (row.get(field) for field in ("subject", "relation", "object"))
        if all(isinstance(value, str) and value.strip() for value in (subject, relation, obj)):
            relations[subject, obj][relation] += 1
    if not relations:
        raise ValueError("The triplet collection has no valid subject–relation–object rows.")

    neighbors = defaultdict(set)
    for subject, obj in relations:
        neighbors[subject].add(obj)
        neighbors[obj].add(subject)
    entities = sorted(neighbors, key=lambda name: (-len(neighbors[name]), name))
    node_ids = {name: index for index, name in enumerate(entities)}

    def quote(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    lines = [
        "digraph wikontic {",
        'graph [start=42, overlap=prism, outputorder=edgesfirst, splines=line, bgcolor="#ffffff"];',
        'node [shape=circle, fixedsize=true, style=filled, color="#ffffff", fillcolor="#286b85",'
        ' fontname="sans-serif", fontsize=9, fontcolor="#172e42"];',
        'edge [color="#63859760", arrowsize=0.36, penwidth=0.65];',
    ]
    for name in entities:
        index = node_ids[name]
        degree = len(neighbors[name])
        size = min(0.55, 0.075 + 0.035 * math.sqrt(degree))
        label = f", xlabel={quote(name)}" if index < label_count else ""
        lines.append(f'{index} [label="", width={size:.3f}, tooltip={quote(name)}{label}];')
    for (subject, obj), labels in sorted(relations.items()):
        predicates = ", ".join(
            f"{label} (×{count})" if count > 1 else label for label, count in sorted(labels.items())
        )
        tooltip = quote(f"{subject} → {obj}: {predicates}")
        lines.append(f"{node_ids[subject]} -> {node_ids[obj]} [tooltip={tooltip}];")
    lines.append("}")
    return "\n".join(lines), len(entities), len(relations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True, help="Directory with manifest.json")
    parser.add_argument("--output", type=Path, help="SVG path (default: graph.svg next to index/)")
    parser.add_argument("--qdrant-url", default=os.environ.get("WIKONTIC_QDRANT_URL"),
                        help="Running Qdrant. Otherwise open index/qdrant_storage with a local binary.")
    parser.add_argument("--qdrant-bin", default=os.environ.get("QDRANT_BIN", "qdrant"))
    parser.add_argument("--labels", type=int, default=30, help="Number of high-degree nodes to label")
    args = parser.parse_args()
    if args.labels < 0:
        parser.error("--labels must be nonnegative")

    index_dir = args.index_dir.expanduser().resolve()
    output = args.output or index_dir.parent / "graph.svg"
    try:
        manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
        collection = sanitize_prefix(manifest["collection_prefix"]) + SEPARATOR + "triplets"
        storage = index_dir / "qdrant_storage"
        if not args.qdrant_url and not storage.is_dir():
            raise ValueError(f"No Qdrant storage at {storage}. Use --qdrant-url for an external index.")
        if shutil.which("sfdp") is None:
            raise ValueError("Graphviz sfdp is required to render the graph.")
        with open_qdrant(storage, args.qdrant_url, args.qdrant_bin) as (url, api_key):
            rows = scroll_payloads(url, collection, api_key=api_key,
                                   payload_fields=["subject", "relation", "object"])
        if rows is None:
            raise ValueError(f"Qdrant collection {collection!r} is missing.")
        dot, nodes, edges = graph_description(rows, args.labels)
        svg = subprocess.run(["sfdp", "-Tsvg"], input=dot.encode(), stdout=subprocess.PIPE,
                             check=True).stdout
        output.write_bytes(svg)
    except (OSError, ValueError, KeyError, httpx.HTTPError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{output}: {nodes:,} entities, {edges:,} directed pairs, {len(rows):,} triplets")


if __name__ == "__main__":
    main()
