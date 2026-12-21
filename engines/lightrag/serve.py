"""Serve one LightRAG index over the Natural RAG HTTP API."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
from importlib.metadata import version
import logging
import os
from pathlib import Path
from time import perf_counter

from natural_rag_evals.rest_api_rag.arguments import server_parser
from components.retrieval.corpus import read_documents
from components.retrieval.combined import (
    CombinedRetrieval, add_combined_arguments, combined_options, passages_prompt,
)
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
                    self.retrieval = CombinedRetrieval(self.resources, retrieval_options, self.manifest)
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
                passages = self.retrieval.search(question)
                options["user_prompt"] = passages_prompt(passages)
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
    add_combined_arguments(parser)
    args = parser.parse_args()
    retrieval_options = combined_options(parser, args)
    if retrieval_options is not None and args.roc_dir:
        parser.error("Combined retrieval requires a prebuilt LightRAG index")

    def create_server():
        settings = ModelSettings.from_args(args)
        if settings.query_mode not in QUERY_MODES:
            raise ValueError(f"query-mode must be one of {', '.join(QUERY_MODES)}")
        return LightRAGServer(
            (args.host, args.port), args.index_dir, settings, version("lightrag-hku"),
            guide_dir=args.guide_dir, roc_dir=args.roc_dir,
            retrieval_options=retrieval_options,
        )

    try:
        run_server(create_server)
    except Exception as exc:
        parser.exit(1, f"LightRAG server failed: {exc}\n")


if __name__ == "__main__":
    main()
