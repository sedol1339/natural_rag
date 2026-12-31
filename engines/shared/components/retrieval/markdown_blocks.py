"""Complete intersected CommonMark blocks within a dense prompt's original budget."""

from bisect import bisect_right
from functools import cache
import json
import re

from components.retrieval.models import passage_fields, render_passage_prompt
from components.retrieval.overlap import merge_ranges
from components.retrieval.passages import TOKENIZER


def block_ranges(parser, text):
    # CommonMark uses LF line boundaries and normalizes CRLF and CR.
    offsets = [0, *(m.end() for m in re.finditer(r"\r\n|\r|\n", text))]
    if offsets[-1] != len(text):
        offsets.append(len(text))
    ranges = []
    for token in parser.parse(text):
        if token.map is None or token.level != 0:
            continue
        start, end = (offsets[line] for line in token.map)
        while end > start and text[end - 1] in "\r\n":
            end -= 1
        ranges.append((start, end))
    return [start for start, _ in ranges], ranges


class MarkdownBlockExpander:
    def __init__(self, merger):
        from markdown_it import MarkdownIt
        import tiktoken

        parser = MarkdownIt("commonmark")
        self.blocks = {doc_id: block_ranges(parser, doc["text"]) for doc_id, doc in merger.documents.items()}
        self.tokenizer = tiktoken.get_encoding(TOKENIZER)
        self.merger = merger

    def containing(self, doc_id, offset):
        starts, spans = self.blocks[doc_id]
        index = bisect_right(starts, offset) - 1
        if index >= 0:
            start, end = spans[index]
            if start < offset < end:
                return start, end
        return offset, offset

    def expand(self, question, rows, hits, guide=None):
        def prompt_cost(passages):
            return len(self.tokenizer.encode_ordinary(render_passage_prompt(question, passages, guide)))

        @cache
        def passage(span):
            return self.merger.passage(span)

        @cache
        def object_cost(span):
            # Include the usual list separator. The full prompt check handles edges of the list.
            payload = ", " + json.dumps(passage_fields(passage(span)), ensure_ascii=False)
            return len(self.tokenizer.encode_ordinary(payload))

        budget = prompt_cost(hits)
        base = merge_ranges((*self.merger.ranges[row], rank) for rank, row in enumerate(rows))
        baseline = [passage(span) for span in base]
        base_cost = prompt_cost(baseline)
        if base_cost > budget:
            return hits
        estimate = base_cost
        current = base
        previous = base
        for doc_id, start, end, _ in base:
            span = next(span for span in current if span[0] == doc_id and span[1] <= start and end <= span[2])
            _, start, end, rank = span
            left, _ = self.containing(doc_id, start)
            _, right = self.containing(doc_id, end)
            if (left, right) == (start, end):
                continue
            candidate = merge_ranges([other for other in current if other != span] + [(doc_id, left, right, rank)])
            cost = estimate + sum(map(object_cost, candidate)) - sum(map(object_cost, current))
            if cost <= budget:
                previous, current, estimate = current, candidate, cost

        if current == base:
            return baseline
        expanded = [passage(span) for span in current]
        if prompt_cost(expanded) <= budget:
            return expanded
        # The estimate can differ at JSON boundaries. Try undoing the last addition once.
        if previous != base:
            fallback = [passage(span) for span in previous]
            if prompt_cost(fallback) <= budget:
                return fallback
        return baseline
