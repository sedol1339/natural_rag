"""Render the triplets of a Wikontic index as an SVG using Graphviz sfdp."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from analysis.bundle import free_port, start_qdrant  # noqa: E402
from components.graph_health import scroll_payloads  # noqa: E402
from components.wikontic_prefix import SEPARATOR, sanitize_prefix  # noqa: E402
from natural_rag_evals.graph_rag_utils.render_graph import (
    graph_description as describe_graph,
    parse_render_args,
    render_argument_parser,
    render_svg,
)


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


def graph_data(rows: list[dict]) -> tuple[dict[str, str], list[tuple[str, str, str]]]:
    names = {}
    edges = []
    for row in rows:
        subject, relation, obj = (row.get(field) for field in ("subject", "relation", "object"))
        if all(isinstance(value, str) and value.strip() for value in (subject, relation, obj)):
            names[subject] = subject
            names[obj] = obj
            edges.append((subject, obj, relation))
    return names, edges


def graph_description(rows: list[dict], label_count: int) -> tuple[str, int, int]:
    names, edges = graph_data(rows)
    if not edges:
        raise ValueError("The triplet collection has no valid subject–relation–object rows.")
    return describe_graph(names, edges, label_count, directed=True, graph_name="wikontic")


def main() -> None:
    parser = render_argument_parser(__doc__)
    parser.add_argument("--qdrant-url", default=os.environ.get("WIKONTIC_QDRANT_URL"),
                        help="Running Qdrant. Otherwise open index/qdrant_storage with a local binary.")
    parser.add_argument("--qdrant-bin", default=os.environ.get("QDRANT_BIN", "qdrant"))
    args = parse_render_args(parser)
    index_dir = args.index_dir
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
        render_svg(dot, args.output)
    except (OSError, ValueError, KeyError, httpx.HTTPError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{args.output}: {nodes:,} entities, {edges:,} directed pairs, {len(rows):,} triplets")


if __name__ == "__main__":
    main()
