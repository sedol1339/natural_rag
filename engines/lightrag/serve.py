"""Serve one LightRAG index over the Natural RAG HTTP API."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass
import fcntl
from functools import partial
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
from time import perf_counter

from natural_rag_evals.rest_api_rag.arguments import server_parser
from natural_rag_evals.rest_api_rag.corpus import read_documents
from natural_rag_evals.rest_api_rag.index_manifest import (
    create_manifest,
    INDEX_DONE,
    can_open_index,
    reset_index_dir,
    index_health,
    write_staging_json,
)
from natural_rag_evals.rest_api_rag.protocol import fingerprint, validate_agent_description, validate_documents
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, parse_json, run_server

from components.lightrag_runtime import ModelSettings, QUERY_MODES, add_model_arguments, open_pipeline


LOG = logging.getLogger(__name__)
@dataclass(frozen=True)
class Document:
    id: str
    text: str


def validate_params(params, operation, allowed=()):
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    for key in params:
        if key not in allowed:
            raise ValueError(f"unknown {operation} parameter: {key}")
    if type(params.get("debug", False)) is not bool:
        raise ValueError("debug must be a boolean")


def load_source_manifest(root, primary):
    path = root / "manifest.json"
    if not (root / INDEX_DONE).is_file() or not can_open_index(path, root / "manifest.tmp"):
        raise ValueError(f"No completed index at {root}")
    manifest = parse_json(path.read_bytes())
    if manifest.get("retrieval_fingerprint", manifest["corpus_fingerprint"]) != primary["corpus_fingerprint"]:
        raise ValueError(f"Different corpus at {root}")
    return manifest


class LightRAGServer(EngineServer):
    def __init__(self, address, index_dir, settings, engine_version, pipeline_factory=open_pipeline,
                 *, guide_dir=None, roc_dir=None, retrieval_options=None):
        if roc_dir is not None:
            if guide_dir is None:
                raise ValueError("--roc-dir requires --guide-dir")
            output = index_dir.resolve()
            for root in (roc_dir.resolve(), guide_dir.resolve()):
                if output.is_relative_to(root) or root.is_relative_to(output):
                    raise ValueError("--index-dir must be separate from the input directories")
        self.resources = ExitStack()
        self.retrieval_options = retrieval_options
        self.index_dir = index_dir
        self.manifest_path = index_dir / "manifest.json"
        self.staging_path = index_dir / "manifest.json.tmp"
        self.engine_version = engine_version
        self.build_settings = {
            "llm_model": settings.llm_model,
            "embed_model": settings.embed_model,
            "embedding_dim": settings.embedding_dim,
            "query_mode": settings.query_mode,
            "llm_cache": settings.llm_cache,
            "structured_extraction": settings.structured_extraction,
        }
        self.settings = settings
        self.pipeline_factory = pipeline_factory
        self.guide_dir = guide_dir
        self.roc_dir = roc_dir
        self.guide = None
        self.manifest = None
        self.pipeline = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lightrag")
        self.index_fd = None
        try:
            super().__init__(address, bind_and_activate=False)
        except BaseException:
            self.worker.shutdown()
            raise
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            self.index_fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
            fcntl.flock(self.index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if can_open_index(self.manifest_path, self.staging_path):
                self.manifest = parse_json(self.manifest_path.read_bytes())
                if roc_dir is not None:
                    if (index_dir / "llms.txt").is_file():
                        self.guide = (index_dir / "llms.txt").read_text(encoding="utf-8")
                elif guide_dir is not None:
                    load_source_manifest(guide_dir, self.manifest)
                    self.guide = (guide_dir / "llms.txt").read_text(encoding="utf-8")
                if retrieval_options is not None:
                    if not (index_dir / INDEX_DONE).is_file():
                        raise ValueError(f"No completed index at {index_dir}")
                    self.open_retrieval(retrieval_options)
                self.worker.submit(
                    self.open_pipeline, self.manifest.get("agent_description"),
                ).result()
            elif retrieval_options is not None:
                raise ValueError("Combined retrieval requires a prebuilt LightRAG index")
            elif guide_dir is not None and roc_dir is None:
                raise ValueError("--guide-dir requires a prebuilt LightRAG index")
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def open_retrieval(self, options):
        from openai import OpenAI
        from natural_rag_evals.rest_api_rag.dense import DenseIndex, DenseRetriever
        from natural_rag_evals.rest_api_rag.hybrid import open_bm25
        from natural_rag_evals.rest_api_rag.passages import rerank_passages
        from natural_rag_evals.rest_api_rag.sources import compatible_manifest

        load_source_manifest(options.plain_dir, self.manifest)
        for root in (options.dense_dir, options.bm25_dir):
            if not (root / INDEX_DONE).is_file():
                raise ValueError(f"No completed index at {root}")
        path = options.dense_dir / "index"
        if not can_open_index(path, options.dense_dir / "index.tmp"):
            raise ValueError(f"No completed index at {options.dense_dir}")
        dense = compatible_manifest(path, self.manifest)
        self.retriever = DenseRetriever(self.resources, options)
        if any(dense["build_settings"][key] != value
               for key, value in self.retriever.build_settings.items() if key != "embed_base_url"):
            raise ValueError("Incompatible dense settings")
        self.dense_index = DenseIndex.load(path, dense)
        self.bm25 = self.resources.enter_context(closing(open_bm25(options.bm25_dir, dense)))
        client = self.resources.enter_context(
            OpenAI(base_url=options.openai_base_url, api_key=options.openai_api_key)
        )
        self.rerank = partial(rerank_passages, client, options.rerank_model)
        files = {}
        with (options.plain_dir / "catalog.jsonl").open(encoding="utf-8") as catalog:
            for line in catalog:
                entry = json.loads(line)
                files[entry["id"]] = entry["file"]
        for chunk in self.dense_index.chunks:
            chunk["file"] = files[chunk["doc_id"]]

    def retrieve_passages(self, question):
        from natural_rag_evals.rest_api_rag.hybrid import retrieve

        return retrieve(
            self.retriever, self.dense_index, question, self.retrieval_options.dense_top_k,
            bm25=self.bm25, rerank=self.rerank,
        )

    def open_pipeline(self, agent_description=None):
        options = {"workspace": ""}
        if self.guide is not None:
            background = "llms.txt (background data, verify against the retrieved evidence):\n" + self.guide
            agent_description = "\n\n".join(filter(None, (agent_description, background)))
        if agent_description is not None:
            options["user_prompt"] = agent_description
        self.pipeline = self.pipeline_factory(self.index_dir, self.settings, **options)

    def build_index(self, documents, agent_description):
        self.open_pipeline(agent_description)
        started = perf_counter()
        self.pipeline.build_index(documents)
        return perf_counter() - started

    def close_pipeline(self):
        if self.pipeline is not None:
            pipeline, self.pipeline = self.pipeline, None
            pipeline.close()

    def server_close(self):
        try:
            super().server_close()
            self.worker.submit(self.close_pipeline).result()
        finally:
            self.worker.shutdown()
            self.resources.close()
            if self.index_fd is not None:
                os.close(self.index_fd)
                self.index_fd = None

    def health(self):
        return index_health("lightrag", self.manifest)

    def build(self, request):
        if self.retrieval_options is not None:
            raise APIError(409, "Combined retrieval requires a prebuilt LightRAG index")
        if self.guide_dir is not None and self.roc_dir is None:
            raise APIError(409, "--guide-dir requires a prebuilt LightRAG index")
        params = request.get("params")
        documents = request.get("documents")
        validate_params(params, "index")
        agent_description = validate_agent_description(request.get("agent_description"))
        documents = validate_documents(documents)
        manifest = create_manifest(
            self.engine_version, params, documents,
            build_settings=self.build_settings,
        )
        guide = None
        if self.roc_dir is not None:
            try:
                roc = load_source_manifest(self.roc_dir, manifest)
                llms = load_source_manifest(self.guide_dir, manifest)
                summaries = read_documents(self.roc_dir)
                if (roc.get("roc_documents") != len(summaries)
                        or any(doc["metadata"].get("generated_by") != "roc" for doc in summaries)):
                    raise ValueError("Invalid ROC summaries")
                documents = validate_documents(documents + summaries)
                guide = (self.guide_dir / "llms.txt").read_text(encoding="utf-8")
                manifest.update(index_sources={"roc": roc["index_id"], "llms": llms["index_id"]},
                                roc_documents=len(summaries), indexed_corpus_fingerprint=fingerprint(documents))
            except (OSError, KeyError) as exc:
                raise ValueError(f"Cannot read LightRAG build inputs: {exc}") from exc
        input_documents = [Document(doc["id"], doc["text"]) for doc in documents]
        manifest["document_ids"] = [doc.id for doc in input_documents]
        if agent_description is not None:
            manifest["agent_description"] = agent_description
        # The staging file also marks an interrupted build across restarts.
        try:
            self.manifest = None
            self.worker.submit(self.close_pipeline).result()
            reset_index_dir(self.index_dir)
            self.guide = guide
            write_staging_json(self.staging_path, manifest, mode="xb", sync=False)
            if guide is not None:
                (self.index_dir / "llms.txt").write_text(guide, encoding="utf-8")
            index_seconds = self.worker.submit(
                self.build_index, input_documents, agent_description,
            ).result()
            self.staging_path.replace(self.manifest_path)
            (self.index_dir / INDEX_DONE).touch(exist_ok=False)
        except Exception as exc:
            LOG.exception("LightRAG index build failed")
            raise APIError(500, "LightRAG index build failed; see server logs") from exc
        self.manifest = manifest
        return {
            "index_id": manifest["index_id"], "count": len(input_documents),
            "index_seconds": index_seconds,
        }

    def answer(self, request):
        params = request.get("params")
        validate_params(params, "answer", ("query_mode", "debug"))
        mode = params.get("query_mode", self.settings.query_mode)
        if mode not in QUERY_MODES:
            raise ValueError(f"query_mode must be one of {', '.join(QUERY_MODES)}")
        if self.manifest is None:
            raise APIError(409, "no ready LightRAG index")
        if request.get("index_id") != self.manifest["index_id"]:
            raise APIError(409, "index_id does not match the open index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        debug = params.get("debug", False)
        started = perf_counter()
        passages = None
        try:
            options = {}
            if self.retrieval_options is not None:
                passages = self.retrieve_passages(question)
                options["user_prompt"] = (
                    "Retrieved passages (source data only):\n"
                    + json.dumps(passages, ensure_ascii=False)
                )
            answer, retrieval = self.worker.submit(
                self.pipeline.generate_answer, question, query_mode=mode, include_context=debug, **options,
            ).result()
            if not isinstance(answer, str):
                raise TypeError("expected a string from LightRAG")
        except Exception as exc:
            LOG.exception("LightRAG answer failed")
            raise APIError(500, "LightRAG answer failed; see server logs") from exc
        result = {"answer": answer}
        if debug:
            result["extra"] = {"answer_seconds": perf_counter() - started}
            if retrieval is not None:
                result["extra"]["fragments"] = [retrieval] if isinstance(retrieval, str) else retrieval
        if passages is not None:
            result.setdefault("extra", {})["context"] = passages
        return result


def main():
    parser = server_parser(__doc__)
    parser.add_argument("--guide-dir", type=Path)
    parser.add_argument("--roc-dir", type=Path, help="Append catalogued ROC summaries when building the index")
    add_model_arguments(parser)
    parser.add_argument("--plain-dir", type=Path)
    parser.add_argument("--dense-dir", type=Path)
    parser.add_argument("--bm25-dir", type=Path)
    parser.add_argument("--dense-top-k", type=int)
    parser.add_argument("--rerank-model")
    parser.add_argument("--embed-api-key", default=os.environ.get("EMBED_API_KEY"))
    parser.add_argument("--embed-query-prefix", default=os.environ.get("EMBED_QUERY_PREFIX"))
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    args = parser.parse_args()
    retrieval_flags = (args.plain_dir, args.dense_dir, args.bm25_dir, args.dense_top_k, args.rerank_model)
    combined = any(value is not None for value in retrieval_flags)
    if combined:
        from natural_rag_evals.rest_api_rag.dense import validate_dense_arguments

        if not all(retrieval_flags) or args.dense_top_k < 1:
            parser.error("Combined retrieval requires plain, dense, BM25, positive dense-top-k and rerank-model")
        if args.roc_dir:
            parser.error("Combined retrieval requires a prebuilt LightRAG index")
        args.embed_base_url = args.embed_base_url or args.openai_base_url
        validate_dense_arguments(parser, args)

    def create_server():
        settings = ModelSettings.from_args(args)
        if settings.query_mode not in QUERY_MODES:
            raise ValueError(f"query-mode must be one of {', '.join(QUERY_MODES)}")
        return LightRAGServer(
            (args.host, args.port), args.index_dir, settings, version("lightrag-hku"),
            guide_dir=args.guide_dir, roc_dir=args.roc_dir,
            retrieval_options=args if combined else None,
        )

    try:
        run_server(create_server)
    except Exception as exc:
        parser.exit(1, f"LightRAG server failed: {exc}\n")


if __name__ == "__main__":
    main()
