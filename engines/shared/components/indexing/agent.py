"""Prepare agent index inputs, then publish the artifacts for the selected mode."""

from contextlib import ExitStack
import json
import shutil

from components.indexing.augment import merge_rocsub
from components.indexing.guide import build_guide
from components.indexing.roc import build_roc, check_roc_paths
from components.indexing.rocsub import build_rocsub
from components.retrieval.corpus import document_paths, write_documents
from components.retrieval.sources import retrieval_fingerprint
from natural_rag.rest_api_rag.index_manifest import (
    INDEX_DONE, can_open_index, create_manifest, reset_index_dir, write_staging_json,
)


VERSION = "2"
GUIDE_MODES = ("llms", "roc", "rocsub")


def open_manifest(root, mode):
    path = root / "manifest.json"
    if not can_open_index(path, root / "manifest.tmp") or not (root / INDEX_DONE).exists():
        return None
    manifest = json.loads(path.read_bytes())
    if mode in GUIDE_MODES:
        return manifest if (root / "llms.txt").is_file() else None
    if not (root / "docs").is_dir() or not (root / "catalog.jsonl").is_file():
        return None
    return manifest


class AgentIndexBuild:
    def __init__(self, options, documents, description):
        """Validate all inputs before the server discards the current index."""
        self.options = options
        self.root = options.index_dir
        self.manifest = create_manifest(
            VERSION, {}, documents, agent_description=description,
            guide_model=options.guide_model, retrieval_fingerprint=retrieval_fingerprint(documents),
        )
        self.guide = None
        self.paths = document_paths(documents)
        if options.mode == "roc":
            check_roc_paths(path.removeprefix("docs/") for path in self.paths)
        if source := getattr(options, "rocsub_dir", None):
            documents, self.guide = merge_rocsub(source, documents, self.paths, self.manifest)
            self.paths = document_paths(documents)
        self.documents = documents

    def publish(self, agents):
        root = self.root
        reset_index_dir(root)
        (root / "docs").mkdir()
        write_documents(root, self.documents, self.paths, mode="x")
        if self.options.mode in GUIDE_MODES:
            self._generate(agents)
        else:
            if self.guide is not None:
                (root / "llms.txt").write_bytes(self.guide.encode())
                self._build_search()
            # Mount point for optional read-only ROC documents in the sandbox.
            (root / "roc").mkdir()

        staging = root / "manifest.tmp"
        write_staging_json(staging, self.manifest, mode="xb")
        staging.replace(root / "manifest.json")
        (root / INDEX_DONE).touch(exist_ok=False)

    def _generate(self, agents):
        options = self.options
        description = self.manifest["agent_description"]
        summaries = None
        if options.mode == "rocsub":
            self.guide, summaries = build_rocsub(
                options, agents, description, self.documents, self.paths,
                options.guide_trace.parent / "rocsub",
            )
            self.manifest["subagent_model"] = options.llm_model
        else:
            self.guide, trace = build_guide(options, agents, description)
            write_staging_json(options.guide_trace, trace, mode="wb")
            self.manifest["guide_usage"] = [step["usage"] for step in trace["steps"]]
        (self.root / "llms.txt").write_bytes(self.guide.encode())
        if options.mode == "roc":
            summaries = build_roc(
                options, agents, description, self.guide, source_dir=self.root / "docs",
                source_ids=(doc["id"] for doc in self.documents),
            )

        # Only generated files belong in guide and summary indexes.
        shutil.rmtree(self.root / "docs")
        (self.root / "catalog.jsonl").unlink()
        if summaries is not None:
            self.manifest.update(roc_iterations=options.roc_iterations, roc_documents=len(summaries))
            (self.root / "docs").mkdir()
            write_documents(self.root, summaries, document_paths(summaries), mode="x")

    def _build_search(self):
        from components.retrieval.dense import DenseRetriever

        path = self.root / "index"
        path.mkdir()
        with ExitStack() as resources:
            retriever = DenseRetriever(resources, self.options)
            index = retriever.build(self.documents, self.manifest)
        index.save(path, build_bm25=True)
