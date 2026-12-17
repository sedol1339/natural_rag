"""Serve one Wikontic index through the Natural RAG engine API."""

from contextlib import closing
from dataclasses import dataclass
import fcntl
from hashlib import file_digest
import logging
import os
from pathlib import Path
from time import perf_counter

import httpx

from natural_rag_evals.rest_api_rag.arguments import server_parser
from natural_rag_evals.rest_api_rag.index_manifest import (
    create_manifest,
    INDEX_DONE,
    can_open_index,
    reset_index_dir,
    index_health,
    validate_manifest_document_ids,
    validate_manifest_identifiers,
    write_staging_json,
)
from natural_rag_evals.rest_api_rag.protocol import (
    fingerprint, validate_agent_description, validate_documents,
)
from natural_rag_evals.rest_api_rag.server import APIError, EngineServer, parse_json, run_server

from components.engine_timing import DocumentTimings
from components.graph_health import assert_http_url, collect
from components.wikontic_prefix import (
    CONTRIEVER_DIM, ONTOLOGY_VECTOR_COLLECTIONS, SEPARATOR, index_vector_collections,
)


LOG = logging.getLogger(__name__)
ENGINE_VERSION = "0.1.0"
BUILD_DEFAULTS = {"mode": "dynamic", "language": "en", "normalize_llm_replies": True}
ANSWER_DEFAULTS = {
    "hop_depth": 1,
    "use_qualifiers": True,
    "use_filtered_triplets": False,
    "qa_collapsing": False,
    "debug": False,
}
ONTOLOGY_COLLECTIONS = ("entity_types", "entity_type_aliases", "properties", "property_aliases")
REDIRECT_ONLY_TEXT = "This page has no content since it contains redirects only."


@dataclass(frozen=True)
class Document:
    id: str
    text: str


def validate_params(params, defaults):
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    unknown = params.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"unknown parameter: {min(unknown)}")
    for key, value in params.items():
        if type(value) is not type(defaults[key]):
            raise ValueError(f"invalid type for {key}")
    result = defaults | params
    if "mode" in result and result["mode"] not in {"dynamic", "structured"}:
        raise ValueError("mode must be dynamic or structured")
    if "language" in result and result["language"] not in {"en", "ru"}:
        raise ValueError("language must be en or ru")
    if "hop_depth" in result and result["hop_depth"] < 1:
        raise ValueError("hop_depth must be positive")
    return result


def build_params(params):
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    if params.get("scope", "corpus") != "corpus":
        raise ValueError("scope must be corpus")
    defaults = BUILD_DEFAULTS | ({"scope": "corpus"} if "scope" in params else {})
    return validate_params(params, defaults)


def model_fingerprint(path):
    """Record the local Contriever weights, tokenizer and config across restarts."""
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError("HF_MODEL_PATH must point to a local Contriever model directory")
    files = sorted(
        item for item in path.iterdir()
        if item.is_file() and item.suffix in {".bin", ".safetensors", ".txt", ".json", ".model"}
    )
    if not any(item.suffix in {".bin", ".safetensors"} for item in files):
        raise ValueError("HF_MODEL_PATH has no Contriever weights")
    digests = {}
    for item in files:
        with item.open("rb") as file:
            digests[item.name] = file_digest(file, "sha256").hexdigest()
    return fingerprint(digests)


def open_pipeline(settings, manifest, *, building):
    from components.wikontic_pipeline import WikonticPipeline

    return WikonticPipeline(
        **{key: manifest["params"][key] for key in BUILD_DEFAULTS},
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        model=settings.llm_model if building else settings.answer_model,
        qdrant_url=settings.qdrant_url,
        qdrant_api_key=settings.qdrant_api_key,
        qdrant_timeout=settings.qdrant_timeout,
        collection_prefix=manifest["collection_prefix"],
        hf_model_path=str(settings.hf_model_path),
        initialize_collections=building,
        agent_description=None if building else manifest.get("agent_description"),
    )


class WikonticServer(EngineServer):
    request_timeout = None

    def __init__(self, address, index_dir, settings, *, pipeline_factory=open_pipeline):
        self.index_dir = index_dir
        self.manifest_path = index_dir / "manifest.json"
        self.staging_path = index_dir / "manifest.json.tmp"
        self.settings = settings
        self.pipeline_factory = pipeline_factory
        self.build_settings = {
            "llm_model": settings.llm_model,
            "contriever_sha256": model_fingerprint(settings.hf_model_path),
        }
        self.manifest = None
        self.pipeline = None
        self.index_fd = None
        super().__init__(address, bind_and_activate=False)
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            self.index_fd = os.open(index_dir, os.O_RDONLY | os.O_DIRECTORY)
            fcntl.flock(self.index_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if can_open_index(self.manifest_path, self.staging_path):
                manifest = self.read_manifest()
                self.preflight(manifest)
                # Prepare retrieval before reporting ready. Cold CPU imports and
                # model loading can outlast the common client's answer timeout.
                self.pipeline = self.pipeline_factory(self.settings, manifest, building=False)
                self.manifest = manifest
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        try:
            if self.pipeline is not None:
                self.pipeline.close()
                self.pipeline = None
        finally:
            try:
                super().server_close()
            finally:
                if self.index_fd is not None:
                    os.close(self.index_fd)
                    self.index_fd = None

    def read_manifest(self, path=None):
        manifest = parse_json((path or self.manifest_path).read_bytes())
        if not isinstance(manifest, dict) or manifest.get("engine_version") != ENGINE_VERSION:
            raise ValueError("incompatible Wikontic index manifest")
        if manifest.get("build_settings") != self.build_settings:
            raise ValueError("Wikontic index was created with different build settings")
        params = manifest.get("params")
        validate_manifest_identifiers(manifest)
        if manifest.get("collection_prefix") != f"wikontic_{manifest['index_id']}":
            raise ValueError("collection prefix does not match the Wikontic index ID")
        validate_manifest_document_ids(
            manifest.get("document_ids"), error="invalid document IDs in the Wikontic index manifest",
        )
        validate_agent_description(manifest.get("agent_description"))
        redirects = manifest.get("redirect_only_document_ids", [])
        if not isinstance(redirects, list) or any(doc_id not in manifest["document_ids"] for doc_id in redirects):
            raise ValueError("invalid redirect-only document IDs")
        if build_params(params) != params or manifest.get("scope") != "corpus":
            raise ValueError("incomplete Wikontic build parameters")
        return manifest

    def qdrant_client(self):
        headers = {"api-key": self.settings.qdrant_api_key} if self.settings.qdrant_api_key else None
        return httpx.Client(
            base_url=self.settings.qdrant_url, headers=headers, timeout=self.settings.qdrant_timeout,
        )

    def check_collection(self, client, name, *, vector_name=None):
        response = client.get(f"collections/{name}")
        if response.status_code == 404:
            raise ValueError(f"Qdrant collection {name} is missing")
        response.raise_for_status()
        collection = response.json()["result"]
        if not collection["points_count"]:
            raise ValueError(f"Qdrant collection {name} is empty")
        if vector_name:
            vectors = collection["config"]["params"]["vectors"]
            if not isinstance(vectors, dict) or vectors.get(vector_name, {}).get("size") != CONTRIEVER_DIM:
                raise ValueError(f"Qdrant collection {name} lacks the {vector_name} Contriever vector")

    def check_ontology(self, client):
        for name in ONTOLOGY_COLLECTIONS:
            self.check_collection(client, name, vector_name=name if name in ONTOLOGY_VECTOR_COLLECTIONS else None)

    def preflight(self, manifest):
        mode = manifest["params"]["mode"]
        with self.qdrant_client() as client:
            if mode == "structured":
                self.check_ontology(client)
            for name in index_vector_collections(mode):
                collection = f"{manifest['collection_prefix']}{SEPARATOR}{name}"
                self.check_collection(client, collection, vector_name=name)
        redirects = set(manifest.get("redirect_only_document_ids", []))
        health = collect(
            self.settings.qdrant_url, manifest["collection_prefix"], mode=mode,
            api_key=self.settings.qdrant_api_key,
            expected_document_ids=[doc_id for doc_id in manifest["document_ids"] if doc_id not in redirects],
        )
        for warning in health.warnings():
            LOG.warning("%s", warning)
        if problems := health.problems():
            raise ValueError("Wikontic graph preflight failed: " + "; ".join(problems))

    def health(self):
        return index_health("wikontic", self.manifest)

    def build(self, request):
        if request.keys() - {"agent_description"} != {"documents", "params"}:
            raise ValueError("index request requires documents and params")
        agent_description = validate_agent_description(request.get("agent_description"))
        raw_documents = validate_documents(request["documents"])
        documents = [Document(doc["id"], doc["text"]) for doc in raw_documents]
        document_ids = [doc.id for doc in documents]
        if not isinstance(request["params"], dict):
            raise ValueError("params must be an object")
        requested_params = request["params"].copy()
        include_timings = requested_params.pop("document_timings", False)
        resume = requested_params.pop("resume", False)
        for key, value in (("document_timings", include_timings), ("resume", resume)):
            if type(value) is not bool:
                raise ValueError(f"invalid type for {key}")
        params = build_params(requested_params)
        timings = DocumentTimings() if include_timings else None
        manifest = create_manifest(
            ENGINE_VERSION, params, raw_documents, scope="corpus",
            document_ids=document_ids, build_settings=self.build_settings,
        )
        if agent_description is not None:
            manifest["agent_description"] = agent_description
        redirects = {doc.id for doc in documents if doc.text.strip() == REDIRECT_ONLY_TEXT}
        indexed_documents = [doc for doc in documents if doc.id not in redirects]
        if not indexed_documents:
            raise ValueError("Wikontic needs at least one document with content")
        if resume:
            if not self.staging_path.is_file():
                raise ValueError("Wikontic has no pending index to resume")
            staged = self.read_manifest(self.staging_path)
            manifest["index_id"] = staged["index_id"]
            manifest["collection_prefix"] = staged["collection_prefix"]
            staged_documents = staged.pop("redirect_only_document_ids", sorted(redirects))
            if manifest != staged or staged_documents != sorted(redirects):
                raise ValueError("pending Wikontic index has different documents or settings")
        elif self.staging_path.exists():
            raise ValueError("Wikontic already contains data for a pending index. Retry with resume=true or use another index directory.")
        if redirects:
            manifest["redirect_only_document_ids"] = sorted(redirects)
            LOG.info("Skipping redirect-only documents: %s", ", ".join(sorted(redirects)))
        index_id = manifest["index_id"]
        manifest["collection_prefix"] = f"wikontic_{index_id}"
        try:
            with self.qdrant_client() as client:
                if params["mode"] == "structured":
                    self.check_ontology(client)
                if not resume:
                    response = client.get("collections")
                    response.raise_for_status()
                    namespace = manifest["collection_prefix"] + SEPARATOR
                    if any(row["name"].startswith(namespace) for row in response.json()["result"]["collections"]):
                        raise ValueError("Qdrant already contains this Wikontic namespace")
            self.manifest = None
            if self.pipeline is not None:
                self.pipeline.close()
                self.pipeline = None
            if not resume:
                # The experiment runner mounts this live storage into Qdrant.
                reset_index_dir(self.index_dir, preserve=("qdrant_storage",))
                # Keep the intended namespace even if the build stops after writing to Qdrant.
                write_staging_json(self.staging_path, manifest, mode="xb")
                os.fsync(self.index_fd)
            with closing(self.pipeline_factory(self.settings, manifest, building=True)) as pipeline:
                started = perf_counter()
                pipeline.build_index(documents=indexed_documents, timer=timings, resume=resume)
                index_seconds = perf_counter() - started
            self.preflight(manifest)
            if resume:
                # Keep the pending manifest until the updated one is durable.
                write_staging_json(self.manifest_path, manifest)
                os.fsync(self.index_fd)
                self.staging_path.unlink()
            else:
                self.staging_path.replace(self.manifest_path)
            os.fsync(self.index_fd)
            (self.index_dir / INDEX_DONE).touch(exist_ok=False)
        except Exception as exc:
            LOG.exception("Wikontic index build failed")
            detail = str(exc) if isinstance(exc, ValueError) else "see server logs"
            raise APIError(500, f"Wikontic index build failed: {detail}") from exc
        self.manifest = manifest
        result = {"index_id": index_id, "count": len(documents), "index_seconds": index_seconds}
        if timings is not None:
            result["document_timings"] = timings.rows
        return result

    def answer(self, request):
        if request.keys() != {"index_id", "question", "params"}:
            raise ValueError("answer request requires index_id, question and params")
        if self.manifest is None:
            raise APIError(409, "no ready Wikontic index")
        if request["index_id"] != self.manifest["index_id"]:
            raise APIError(409, "index_id does not match the open index")
        params = validate_params(request["params"], ANSWER_DEFAULTS)
        question = request["question"]
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        try:
            from components.wikontic_pipeline import FAILED_ANSWER

            if self.pipeline is None:
                self.pipeline = self.pipeline_factory(self.settings, self.manifest, building=False)
            self.pipeline.hop_depth = params["hop_depth"]
            self.pipeline.use_qualifiers = params["use_qualifiers"]
            self.pipeline.use_filtered_triplets = params["use_filtered_triplets"]
            generate = self.pipeline.answer_with_collapsing if params["qa_collapsing"] else self.pipeline.generate_answer
            started = perf_counter()
            answer, supporting = generate(question)
            seconds = perf_counter() - started
            if not isinstance(answer, str) or not answer.strip() or answer == FAILED_ANSWER:
                raise ValueError("Wikontic returned no answer")
            context = self.pipeline.format_supporting(supporting)
            result = {"answer": answer, "extra": {"context": context}}
            if params["debug"]:
                debug = {"answer_seconds": seconds, "fragments": context}
                provenance = {(doc_id, "full_text"): doc_id for doc_id in self.manifest["document_ids"]}
                rows = [supporting] if isinstance(supporting, dict) else supporting or []
                ids = dict.fromkeys(
                    provenance[pair] for row in rows if isinstance(row, dict)
                    if (pair := (row.get("sample_id"), row.get("source_text_id"))) in provenance
                )
                if ids:
                    debug["document_ids"] = list(ids)
                result["extra"]["debug"] = debug
            return result
        except Exception as exc:
            LOG.exception("Wikontic answer failed")
            raise APIError(500, "Wikontic answer failed; see server logs") from exc


def main():
    parser = server_parser(__doc__)
    parser.add_argument("--qdrant-url", default=os.environ.get("WIKONTIC_QDRANT_URL"))
    parser.add_argument("--qdrant-timeout", type=int, default=os.environ.get("WIKONTIC_QDRANT_TIMEOUT", "120"))
    parser.add_argument("--hf-model-path", type=Path, default=os.environ.get("HF_MODEL_PATH"))
    parser.add_argument("--openai-base-url", default=(
        os.environ.get("WIKONTIC_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENROUTER_BASE_URL", "https://api.openai.com/v1")
    ))
    parser.add_argument("--llm-model", default=os.environ.get("WIKONTIC_MODEL") or os.environ.get("LLM_MODEL", "gpt-4o"))
    parser.add_argument("--answer-model", default=os.environ.get("ANSWER_MODEL", "gpt-4o-mini"))
    args = parser.parse_args()
    args.openai_api_key = (os.environ.get("WIKONTIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
                           or os.environ.get("KEY") or os.environ.get("OPENROUTER_KEY"))
    args.qdrant_api_key = os.environ.get("WIKONTIC_QDRANT_API_KEY")
    if not args.openai_api_key or not args.qdrant_url or args.hf_model_path is None:
        parser.error("set OPENAI_API_KEY, WIKONTIC_QDRANT_URL and HF_MODEL_PATH")
    if args.qdrant_timeout < 1:
        parser.error("--qdrant-timeout must be positive")
    args.hf_model_path = args.hf_model_path.expanduser().resolve()
    args.qdrant_url = args.qdrant_url.rstrip("/")

    logging.basicConfig(level=logging.INFO)

    def create_server():
        assert_http_url(args.qdrant_url, what="Qdrant URL")
        assert_http_url(args.openai_base_url, what="OpenAI base URL")
        return WikonticServer((args.host, args.port), args.index_dir, args)

    try:
        run_server(create_server)
    except Exception as exc:
        parser.exit(1, f"Cannot serve Wikontic index: {exc}\n")


if __name__ == "__main__":
    main()
