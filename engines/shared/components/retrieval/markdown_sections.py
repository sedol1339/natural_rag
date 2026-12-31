"""CommonMark headings and sections in original character coordinates."""

from bisect import bisect_right
import re


def markdown_line_offsets(text):
    # CommonMark uses LF line boundaries and normalizes CRLF and CR.
    offsets = [0, *(match.end() for match in re.finditer(r"\r\n|\r|\n", text))]
    if offsets[-1] != len(text):
        offsets.append(len(text))
    return offsets


def section_ranges(parser, text):
    offsets = markdown_line_offsets(text)
    headings = [(offsets[token.map[0]], int(token.tag[1])) for token in parser.parse(text)
                if token.type == "heading_open" and token.level == 0]
    starts = [start for start, _ in headings]
    ends = [len(text)] * len(headings)
    pending = []
    for i, (start, level) in enumerate(headings):
        while pending and headings[pending[-1]][1] >= level:
            ends[pending.pop()] = start
        pending.append(i)
    return starts, ends


def ranked_sections(sections, ranked):
    """Offer the heading at a hit's start and any subsequent headings it crosses."""
    candidates = {}
    for doc_id, left, right, rank in ranked:
        starts, ends = sections[doc_id]
        first = max(0, bisect_right(starts, left) - 1)
        last = bisect_right(starts, right - 1)
        for start, end in zip(starts[first:last], ends[first:last], strict=True):
            if end > left:
                candidates.setdefault((doc_id, start, end), rank)
    return [(*span, rank) for span, rank in candidates.items()]
