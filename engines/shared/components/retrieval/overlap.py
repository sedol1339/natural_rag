"""Reassemble intersecting retrieved passages using verified source offsets."""

from collections import defaultdict
from itertools import zip_longest
import logging

from components.retrieval.corpus import read_documents
from components.retrieval.markdown_sections import ranked_sections, section_ranges
from components.retrieval.models import passage_prompt_token_count
from components.retrieval.passages import iter_document_passages
from components.retrieval.sources import compatible_manifest, retrieval_fingerprint


LOG = logging.getLogger(__name__)


def log_baseline_overflow(cost, budget):
    LOG.warning("Merged prompt costs %d tokens and exceeds the %d-token cap. Keeping all merged passages.",
                cost, budget)


class PassageMerger:
    def __init__(self, root, index, *, complete_sections=False):
        compatible_manifest(root, index.manifest)
        documents = read_documents(root)
        corpus_hash = index.manifest.get("retrieval_fingerprint", index.manifest["corpus_fingerprint"])
        if retrieval_fingerprint(documents) != corpus_hash:
            raise ValueError(f"Different source corpus at {root}")
        self.documents = {doc["id"]: doc for doc in documents}
        self.ranges = []
        settings = index.manifest["build_settings"]
        reconstructed = iter_document_passages(documents, settings["chunk_size"], settings["chunk_overlap"])
        for row, (saved, passage) in enumerate(zip_longest(index.chunks, reconstructed)):
            if saved is None or passage is None:
                raise ValueError(f"Saved chunk count differs from source reconstruction at row {row}")
            chunk, start, end = passage
            if any(saved.get(key) != value for key, value in chunk.items()):
                raise ValueError(f"Saved chunk at row {row} differs from source reconstruction")
            self.ranges.append((chunk["doc_id"], start, end))

        self.sections = None
        if complete_sections:
            from markdown_it import MarkdownIt

            parser = MarkdownIt("commonmark")
            self.sections = {doc["id"]: section_ranges(parser, doc["text"]) for doc in documents}

    def merge(self, rows):
        return [self.passage(span) for span in merge_ranges(
            (*self.ranges[row], rank) for rank, row in enumerate(rows)
        )]

    def fill(self, question, rows, hits, top_k, guide=None, *, max_tokens=None):
        """Keep the original hits and fill the prompt budget with whole additional ranges."""
        selected = hits[:top_k]
        budget = max_tokens if max_tokens is not None else passage_prompt_token_count(question, selected, guide)
        ranked = [(*self.ranges[row], rank) for rank, row in enumerate(rows)]
        current = merge_ranges(ranked[:top_k])
        passages = [self.passage(span) for span in current]
        baseline_cost = passage_prompt_token_count(question, passages, guide)
        if baseline_cost > budget:
            if max_tokens is None:
                return selected, selected
            log_baseline_overflow(baseline_cost, budget)
            return passages, selected

        for candidate, hit in zip(ranked[top_k:], hits[top_k:], strict=True):
            doc_id, start, end, _ = candidate
            if any(doc == doc_id and left <= start and end <= right for doc, left, right, _ in current):
                continue
            trial = merge_ranges([*current, candidate])
            trial_passages = [self.passage(span) for span in trial]
            if passage_prompt_token_count(question, trial_passages, guide) <= budget:
                current, passages = trial, trial_passages
                selected.append(hit)
        return passages, selected

    def expand_documents(self, question, rows, budget, guide=None):
        """Try replacing each retrieved document's spans with the complete original."""
        ranked = [(*self.ranges[row], rank) for rank, row in enumerate(rows)]
        current = merge_ranges(ranked)
        passages = [self.passage(span) for span in current]
        baseline_cost = passage_prompt_token_count(question, passages, guide)
        if baseline_cost > budget:
            log_baseline_overflow(baseline_cost, budget)
            return passages

        if self.sections is not None:
            for candidate in ranked_sections(self.sections, ranked):
                doc_id, start, end, _ = candidate
                if any(doc == doc_id and left <= start and end <= right for doc, left, right, _ in current):
                    continue
                trial_ranges = merge_ranges([*current, candidate])
                trial = [self.passage(span) for span in trial_ranges]
                if passage_prompt_token_count(question, trial, guide) <= budget:
                    current, passages = trial_ranges, trial

        for doc_id in dict.fromkeys(passage["doc_id"] for passage in passages):
            source = self.documents[doc_id]
            full = {"doc_id": doc_id, "title": source["title"], "text": source["text"]}
            first = next(i for i, passage in enumerate(passages) if passage["doc_id"] == doc_id)
            if passages[first] == full:
                continue
            trial = passages[:first] + [full] + [
                passage for passage in passages[first + 1:] if passage["doc_id"] != doc_id
            ]
            if passage_prompt_token_count(question, trial, guide) <= budget:
                passages = trial
        return passages

    def passage(self, span):
        doc_id, start, end, _ = span
        doc = self.documents[doc_id]
        return {"doc_id": doc_id, "title": doc["title"], "text": doc["text"][start:end]}


def merge_ranges(spans):
    by_document = defaultdict(list)
    for doc_id, start, end, rank in spans:
        by_document[doc_id].append((start, end, rank))
    merged = []
    for doc_id, spans in by_document.items():
        groups = []
        for start, end, rank in sorted(spans):
            if groups and start <= groups[-1][1]:
                prev_start, prev_end, prev_rank = groups.pop()
                groups.append((prev_start, max(end, prev_end), min(rank, prev_rank)))
            else:
                groups.append((start, end, rank))
        merged.extend((doc_id, start, end, rank) for start, end, rank in groups)
    return sorted(merged, key=lambda span: span[3])
