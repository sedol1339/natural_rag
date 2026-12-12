"""Verify that a downloaded RAGU index works without re-indexing.

The offline check confirms the expected index files exist under
``<output-dir>/<dataset_name>/index`` and reports the graph size and vector
dimension. The optional online ``--probe`` loads the pipeline with indexing
disabled and answers the first question using the live embedder and LLM.

Examples
--------
    python engines/ragu/check_index_ready.py \
        --dataset-path datasets/bioasq --output-dir generated/ragu_bioasq

    python engines/ragu/check_index_ready.py \
        --dataset-path datasets/2wikimultihopqa/2wikimultihopqa.json \
        --output-dir generated/ragu_2wikimultihopqa \
        --probe --short-answers
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from natural_rag.dataset import RAGDataset
from natural_rag_evals.run_layout import resolve_run_dirs

RAGU_REQUIRED = [
    "knowledge_graph.gml",
    "vdb_entity.json",
    "vdb_relation.json",
    "vdb_chunk.json",
    "kv_chunks.json",
]
RAGU_OPTIONAL = ["kv_community.json", "kv_community_summary.json"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", default="ragu", choices=["ragu"], help=argparse.SUPPRESS)
    p.add_argument("--dataset-path", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--index-model", default=os.environ.get("INDEX_MODEL"),
                   help="Builder-model label subdirectory (e.g. gpt-oss-20b), if used when answering.")
    p.add_argument("--make-dirs", action=argparse.BooleanOptionalAction, default=False,
                   help="Create the index/answers dirs (so you can drop index files in), then check.")
    p.add_argument("--probe", action=argparse.BooleanOptionalAction, default=False,
                   help="Generate an answer for question 0 (needs live embedder + LLM).")
    p.add_argument("--short-answers", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--openai-base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.vsellm.ru/v1"))
    p.add_argument("--openai-api-key", default=os.environ.get("OPENAI_API_KEY"))
    p.add_argument("--embed-base-url", default=os.environ.get("EMBED_BASE_URL", "http://127.0.0.1:8080/v1"))
    p.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "openai/gpt-4o-mini"))
    p.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "/data"))
    p.add_argument("--embedding-dim", type=int, default=int(os.environ.get("EMBEDDING_DIM", "768")))
    p.add_argument("--query-mode", default=os.environ.get("QUERY_MODE", "local"), help=argparse.SUPPRESS)
    p.add_argument("--query-engine", default=os.environ.get("QUERY_ENGINE", "local"))
    return p.parse_args()


def _vdb_dim(vdb_json: Path) -> int | None:
    """RAGU nano-vdb files store 'embedding_dim' and a flat 'matrix'."""
    try:
        data = json.loads(vdb_json.read_text())
    except Exception:
        return None
    for key in ("embedding_dim", "dim"):
        if isinstance(data.get(key), int):
            return data[key]
    return None


def check_files(index_dir: Path) -> bool:
    print(f"Index dir: {index_dir}")
    if not index_dir.is_dir():
        print("  MISSING: index directory does not exist.")
        return False

    present = {p.name for p in index_dir.iterdir() if p.is_file()}
    ok = True
    for name in RAGU_REQUIRED:
        mark = "OK  " if name in present else "MISS"
        if name not in present:
            ok = False
        print(f"  [{mark}] {name}")
    for name in RAGU_OPTIONAL:
        if name in present:
            print(f"  [OK  ] {name} (optional)")
    gml = index_dir / "knowledge_graph.gml"
    if gml.exists():
        try:
            import networkx as nx
            g = nx.read_gml(gml)
            print(f"  graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")
        except Exception as e:
            print(f"  graph: could not read ({e})")
    dim = _vdb_dim(index_dir / "vdb_entity.json")
    if dim is not None:
        print(f"  vdb_entity embedding_dim = {dim}  "
              f"(answer embedder MUST match this dim; expected 768 for gte-multilingual-base)")
    return ok


def probe(args: argparse.Namespace, index_dir: Path) -> bool:
    print("\nProbe: loading pipeline with indexing DISABLED and answering Q0 ...")
    dataset = RAGDataset.load_from_dir(args.dataset_path)
    if not dataset.questions:
        print("  no questions in dataset.")
        return False
    question = dataset.questions[0]

    if not args.openai_api_key:
        print("  ERROR: OPENAI_API_KEY required for probe.")
        return False

    from ragu.models.llm import CachedAsyncOpenAI, LLMOpenAI
    from ragu.models.embedder import EmbedderOpenAI
    from ragu_pipelines import RAGUPipeline

    llm_client = CachedAsyncOpenAI(base_url=args.openai_base_url, api_key=args.openai_api_key)
    embed_client = CachedAsyncOpenAI(base_url=args.embed_base_url, api_key=args.openai_api_key)
    pipeline = RAGUPipeline(
        language="english",
        index_dir=index_dir,
        builder_llm=LLMOpenAI(llm_client, args.llm_model),
        assistant_llm=LLMOpenAI(llm_client, args.llm_model),
        embedder=EmbedderOpenAI(embed_client, args.embed_model, dim=args.embedding_dim, batch_size=32),
        query_engine=args.query_engine,
        short_answers=args.short_answers,
    )
    answer, _ = pipeline.generate_answer(question.text)

    print(f"  Q: {question.text}")
    print(f"  gold: {question.reference_answers[:1]}")
    print(f"  answer: {answer!r}")
    ok = bool(answer and answer.strip())
    print("  PROBE OK" if ok else "  PROBE FAILED (empty answer)")
    return ok


def main() -> int:
    args = parse_args()
    index_dir, answers_dir, _ = resolve_run_dirs(args.output_dir, args.dataset_path, args.index_model)
    if args.make_dirs:
        index_dir.mkdir(parents=True, exist_ok=True)
        answers_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created:\n  {index_dir}\n  {answers_dir}\n")
    files_ok = check_files(index_dir)
    if not files_ok:
        print("\nStructure check FAILED — place the index files as listed above.")
        if not args.probe:
            return 1
    if args.probe:
        return 0 if probe(args, index_dir) else 2
    print("\nStructure check OK. Re-run with --probe (and live services) for a full answer test.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
