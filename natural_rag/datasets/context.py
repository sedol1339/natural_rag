"""Resolve dataset annotations against the original document text."""
from collections.abc import Iterator
import re

from natural_rag.datasets.data import Document, Question


def matches(text: str, loc: str | tuple[int, int]) -> Iterator[tuple[int, int]]:
    if isinstance(loc, tuple):
        if 0 <= loc[0] < loc[1] <= len(text):
            yield loc
        return
    if not loc.strip():
        return
    if "<...>" in loc:
        if loc.count("<...>") != 1 or re.search(r"[\r\n]|\\[rn]", loc):
            return
        left, sep, right = loc.partition(" <...> ")
        if not sep or not left.strip() or not right.strip():
            return
        # Both anchors are literal. The omitted text may cross line boundaries.
        # A standalone heading takes precedence over its table-of-contents entry.
        starts = list(re.finditer("^" + re.escape(left) + "$", text, re.M))
        for start in starts or re.finditer(re.escape(left), text):
            end = text.find(right, start.end())
            if end >= 0:
                yield start.start(), end + len(right)
        return
    # Heading references in the benchmarks use <Title> or [Title].
    if (loc[0], loc[-1]) in {("<", ">"), ("[", "]")}:
        title = re.escape(loc[1:-1])
        heading = re.compile(
            rf"^(?:#{{1,6}}[ \t]+|Infobox: |(?=[^\n]+\n[-=]+$))\*{{0,2}}({title})\*{{0,2}}[ \t]*$", re.M,
        )
        matches = [match.span(1) for match in heading.finditer(text)]
        if matches:
            yield from matches
            return
    # Match whitespace and emphasis around words without altering displayed text.
    tokens = re.findall(r"\s+|\w+|[^\s\w]", loc.strip())
    separator = "" if "*" in loc else r"\*{0,2}+"
    pattern = separator.join(r"\s+" if token.isspace() else re.escape(token) for token in tokens)
    for match in re.finditer(r"(?=(" + pattern + r"))", text):
        yield match.span(1)


def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    # Merge overlaps before slicing by Python character offsets (including non-BMP text).
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return merged


def relevant_context(
    question: Question, documents: dict[str, Document], *, full_documents: bool = False,
) -> list[dict[str, str]]:
    by_document: dict[str, list[tuple[int, int]]] = {}
    for source in question.relevant or ():
        text = documents[source.doc_id].text
        if not text:
            raise ValueError(f"Missing text for {source.doc_id}")
        spans = by_document.setdefault(source.doc_id, [])
        if full_documents or not source.loc:
            spans.append((0, len(text)))
            continue
        for loc in source.loc:
            found = list(matches(text, loc))
            if not found:
                raise ValueError(f"Unmatched locator in {source.doc_id}: {loc!r}")
            spans.extend(found)
    context = []
    for doc_id, spans in by_document.items():
        text = documents[doc_id].text
        assert text is not None
        for start, end in merge_spans(spans):
            context.append({"doc_id": doc_id, "text": text[start:end]})
    return context
