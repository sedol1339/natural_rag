"""Serve exact dense retrieval through the Natural RAG engine API."""

import logging
from pathlib import Path
import shutil
from time import perf_counter

from components.indexing.augment import load_roc_corpus
from components.passages_api import answer_params, index_inputs, passage_question, passage_response
from components.retrieval.arguments import (
    add_answer_arguments, add_dense_arguments, add_rerank_candidates, validate_dense_arguments,
)
from components.retrieval.bm25 import open_bm25, open_bm25_database
from components.retrieval.dense import DenseRetriever
from components.retrieval.hybrid import RERANK_CANDIDATES, hybrid_search, retrieve
from components.retrieval.markdown_blocks import MarkdownBlockExpander
from components.retrieval.models import Models
from components.retrieval.overlap import PassageMerger
from components.retrieval.sources import load_guide, retrieval_health
from natural_rag.rest_api_rag.arguments import server_parser
from natural_rag.rest_api_rag.index_manifest import (
    INDEX_DONE, can_open_index, create_manifest, lock_index_dir, reset_index_dir,
)
from natural_rag.rest_api_rag.server import APIError, EngineServer, parse_json, run_server


ENGINE_VERSION = "0.1.0"
LOG = logging.getLogger(__name__)


class DenseServer(EngineServer):
    def __init__(self, address, index_dir, settings):
        if getattr(settings, "expand_neighbors", False) and (
            settings.bm25_dir or getattr(settings, "build_bm25", False) or settings.rerank_model
        ):
            raise ValueError("Neighbor expansion requires dense retrieval without BM25 or reranking")
        self.bm25_dir = getattr(settings, "bm25_dir", None)
        self.build_bm25 = getattr(settings, "build_bm25", False)
        self.bm25_supplement = getattr(settings, "bm25_supplement", 0)
        if self.bm25_supplement and (
            self.bm25_supplement < 0 or not (self.bm25_dir or self.build_bm25) or settings.rerank_model
        ):
            raise ValueError("BM25 supplement requires a positive limit and BM25 retrieval without reranking")
        merge_source = getattr(settings, "merge_overlap_from", None)
        if merge_source is not None and (
            self.build_bm25 or self.bm25_supplement or settings.rerank_model or getattr(settings, "roc_dir", None)
        ):
            raise ValueError("Passage merging requires retrieval over the original corpus without BM25 supplement or reranking")
        merge_blocks = getattr(settings, "merge_markdown_blocks", False)
        if merge_blocks and merge_source is None:
            raise ValueError("Markdown block completion requires --merge-overlap-from")
        self.merge_fill_candidates = getattr(settings, "merge_fill_candidates", 0)
        if self.merge_fill_candidates < 0:
            raise ValueError("--merge-fill-candidates must be nonnegative")
        if self.merge_fill_candidates and (
            merge_source is None or merge_blocks or self.bm25_dir or getattr(settings, "expand_neighbors", False)
        ):
            raise ValueError("--merge-fill-candidates requires --merge-overlap-from and cannot combine with "
                             "BM25, Markdown block completion or neighbor expansion")
        self.merge_fill_max_tokens = getattr(settings, "merge_fill_max_tokens", None)
        if self.merge_fill_max_tokens is not None and (
            self.merge_fill_max_tokens < 1 or not self.merge_fill_candidates
        ):
            raise ValueError("--merge-fill-max-tokens requires a positive budget and --merge-fill-candidates")
        self.merge_doc_max_tokens = getattr(settings, "merge_doc_max_tokens", None)
        if self.merge_doc_max_tokens is not None and (
            self.merge_doc_max_tokens < 1 or merge_source is None or merge_blocks or self.merge_fill_candidates
        ):
            raise ValueError("--merge-doc-max-tokens requires a positive budget and --merge-overlap-from, "
                             "without Markdown block completion or passage fill")
        complete_sections = getattr(settings, "merge_doc_sections_first", False)
        if complete_sections and self.merge_doc_max_tokens is None:
            raise ValueError("--merge-doc-sections-first requires --merge-doc-max-tokens")
        self.block_expander = None
        self.passage_merger = None
        self.index_dir = index_dir
        self.index_path = index_dir / "index"
        self.staging_path = index_dir / "index.tmp"
        self.index = None
        self.default_top_k = getattr(settings, "top_k", 10)
        self.route_evidence = getattr(settings, "route_evidence", False)
        self.rerank_candidates = getattr(settings, "rerank_candidates", RERANK_CANDIDATES)
        self.bm25 = None
        self.no_description = settings.no_description
        self.guide = None
        self.plain_dir = getattr(settings, "plain_dir", None)
        self.roc_dir = getattr(settings, "roc_dir", None)
        super().__init__(address, bind_and_activate=False)
        with self.startup() as resources:
            resources.enter_context(lock_index_dir(index_dir))
            resources.callback(self.close_bm25)
            self.retriever = DenseRetriever(resources, settings)
            if can_open_index(self.index_path, self.staging_path):
                manifest = parse_json((self.index_path / "manifest.json").read_bytes())
                self.index = self.retriever.load(self.index_path, manifest)
                if merge_source is not None:
                    self.passage_merger = PassageMerger(merge_source, self.index, complete_sections=complete_sections)
                    if merge_blocks:
                        self.block_expander = MarkdownBlockExpander(self.passage_merger)
                if settings.guide_dir:
                    self.guide = load_guide(settings.guide_dir, manifest)
                if self.bm25_dir:
                    self.bm25 = open_bm25(self.bm25_dir, manifest)
                elif self.build_bm25:
                    self.bm25 = open_bm25_database(self.index_path / "passages.sqlite3")
            elif merge_source is not None:
                raise ValueError("Passage merging requires an existing Dense index")
            self.models = Models(resources, settings)

    def close_bm25(self):
        if self.bm25 is not None:
            self.bm25.close()
            self.bm25 = None

    def health(self):
        manifest = self.index.manifest if self.index is not None else None
        return retrieval_health("dense", manifest)

    def build(self, request):
        if self.passage_merger is not None:
            raise APIError(409, "Build the Dense index separately before enabling passage merging")
        if self.bm25_supplement and self.bm25_dir:
            raise APIError(409, "Build the dense index separately before using a mounted BM25 supplement")
        documents, agent_description = index_inputs(request)
        started = perf_counter()
        manifest = create_manifest(ENGINE_VERSION, {}, documents)
        if self.roc_dir:
            try:
                documents = load_roc_corpus(self.plain_dir, self.roc_dir, manifest)
            except (OSError, KeyError) as exc:
                raise ValueError(f"Cannot read Dense build inputs: {exc}") from exc
        try:
            self.index = None
            self.guide = None
            self.close_bm25()
            reset_index_dir(self.index_dir)
            if agent_description is not None:
                manifest["agent_description"] = agent_description
            index = self.retriever.build(documents, manifest)
            self.staging_path.mkdir()
            try:
                index.save(self.staging_path, build_bm25=self.build_bm25)
                self.staging_path.rename(self.index_path)
            except Exception:
                shutil.rmtree(self.staging_path)
                raise
            if self.build_bm25:
                self.bm25 = open_bm25_database(self.index_path / "passages.sqlite3")
            (self.index_dir / INDEX_DONE).touch(exist_ok=False)
        except Exception as exc:
            self.close_bm25()
            LOG.exception("Dense index build failed")
            raise APIError(500, "Dense index build failed; see server logs") from exc
        self.index = index
        return {
            "index_id": manifest["index_id"], "count": len(documents),
            "index_seconds": perf_counter() - started,
        }

    def answer(self, request):
        top_k, debug = answer_params(request.get("params"), self.default_top_k)
        if self.index is None:
            raise APIError(409, "no ready Dense index")
        question = passage_question(request, self.index.manifest, "index_id does not match the open index")
        started = perf_counter()
        try:
            if self.passage_merger is None:
                matches = retrieve(
                    self.retriever, self.index, question, top_k, bm25=self.bm25,
                    rerank=self.models.rerank if self.models.settings.rerank_model else None,
                    rerank_candidates=self.rerank_candidates, bm25_supplement=self.bm25_supplement,
                )
                passages = matches
            else:
                if self.bm25 is None:
                    matches = self.retriever.search(
                        self.index, question, top_k + self.merge_fill_candidates, include_chunk_index=True,
                    )
                else:
                    matches = hybrid_search(self.bm25, self.retriever, self.index, question, top_k,
                                            include_chunk_index=True)
                rows = [match.pop("chunk_index") for match in matches]
                if self.merge_fill_candidates:
                    passages, matches = self.passage_merger.fill(
                        question, rows, matches, top_k, self.guide, max_tokens=self.merge_fill_max_tokens,
                    )
                elif self.merge_doc_max_tokens is not None:
                    passages = self.passage_merger.expand_documents(
                        question, rows, self.merge_doc_max_tokens, self.guide,
                    )
                elif self.block_expander is None:
                    passages = self.passage_merger.merge(rows)
                else:
                    passages = self.block_expander.expand(question, rows, matches, self.guide)
            if self.route_evidence:
                return self.models.route(question, passages, started)
            answer = self.models.answer(
                question, passages, agent_description=None if self.no_description else self.index.manifest.get("agent_description"),
                guide=self.guide,
            )
        except Exception as exc:
            LOG.exception("Dense answer failed")
            raise APIError(500, "Dense answer failed; see server logs") from exc
        return passage_response(answer, matches, debug, started)


def main(argv):
    parser = server_parser(__doc__)
    parser.add_argument("--port-file", type=Path, help="Write the bound port once the server is ready")
    add_dense_arguments(parser)
    add_answer_arguments(parser)
    parser.add_argument("--route-evidence", action="store_true", help="Collect an evidence-based routing decision")
    add_rerank_candidates(parser)
    parser.add_argument("--expand-neighbors", action="store_true",
                        help="Keep the first ten hits and fill from adjacent chunks of the first five hits")
    bm25 = parser.add_mutually_exclusive_group()
    bm25.add_argument("--bm25-dir", type=Path)
    bm25.add_argument("--build-bm25", action="store_true", help="Build BM25 over the dense chunks in the same index")
    parser.add_argument("--bm25-supplement", type=int, default=0, metavar="N",
                        help="Reserve up to N answer passages for unique BM25 hits after the dense prefix")
    parser.add_argument("--guide-dir", type=Path)
    parser.add_argument("--merge-overlap-from", type=Path, metavar="PLAIN_DIR",
                        help="Merge retrieved passages that overlap or touch using the original plain index")
    parser.add_argument("--merge-markdown-blocks", action="store_true",
                        help="Complete intersecting Markdown blocks within the original dense prompt budget")
    parser.add_argument("--merge-fill-candidates", type=int, default=0, metavar="N",
                        help="Try up to N extra dense hits within the original dense prompt budget")
    parser.add_argument("--merge-fill-max-tokens", type=int, metavar="N",
                        help="Set a fixed cl100k_base prompt budget for ranked passage fill")
    parser.add_argument("--merge-doc-max-tokens", type=int, metavar="N",
                        help="Use complete retrieved documents within a serialized cl100k_base prompt budget")
    parser.add_argument("--merge-doc-sections-first", action="store_true",
                        help="Try completing retrieved CommonMark sections before full documents")
    parser.add_argument("--plain-dir", type=Path, help="Original documents for a Dense build with ROC")
    parser.add_argument("--roc-dir", type=Path, help="Generated summaries for a Dense build with ROC")
    parser.add_argument("--no-description", action="store_true")
    args = parser.parse_args(argv)
    args.openai_base_url = args.openai_base_url.rstrip("/")
    if not args.openai_api_key:
        parser.error("set OPENAI_API_KEY")
    validate_dense_arguments(parser, args)
    if args.route_evidence and (args.answer_model != "Qwen3.5-4B" or args.guide_dir is not None):
        parser.error("--route-evidence requires Qwen3.5-4B with no guide")
    if bool(args.plain_dir) != bool(args.roc_dir):
        parser.error("--plain-dir and --roc-dir must be used together")
    inputs = [path for path in (args.plain_dir, args.roc_dir, args.merge_overlap_from) if path is not None]
    if inputs:
        output = args.index_dir.resolve()
        for path in inputs:
            root = path.resolve()
            if output.is_relative_to(root) or root.is_relative_to(output):
                parser.error("--index-dir must be separate from the input directories")
    if args.top_k < 1 or args.rerank_candidates < 1:
        parser.error("--top-k and --rerank-candidates must be positive")

    def create_server():
        server = DenseServer((args.host, args.port), args.index_dir, args)
        if args.port_file is not None:
            try:
                with args.port_file.open("x", encoding="utf-8") as file:
                    file.write(f"{server.server_port}\n")
            except BaseException:
                server.server_close()
                raise
        return server

    try:
        run_server(create_server)
    except Exception as exc:
        parser.exit(1, f"Cannot serve Dense index: {exc}\n")
