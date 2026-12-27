"""Convert BL source prefixes to quotes. Run with python -m prepare_dataset.bl_spans."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re

import yaml

from natural_rag.dashboard.api import _matches
from natural_rag.utils import atomic_write
from prepare_dataset.bl_editor import DATA, RESULTS, CheckedLoader, Loader

OUTPUT = RESULTS.parent / "spans"
HEADING = re.compile(r"^(?:(#{1,6})[ \t]+[^\n]+|[^\n]+\n(=+|-+)[ \t]*$)", re.M)
# Select the matching subsection or infobox rather than the page title or acquisition loot.
SECTIONS = {("Infestation", "<Infestation>"): "#### Infestation",
            ("Anadia", "<Anadia>"): "Infobox: Anadia",
            ("Item Scroll", "<Loot>"): "Loot"}


def headings(text):
    for match in HEADING.finditer(text):
        level = len(match[1]) if match[1] else (1 if match[2][0] == "=" else 2)
        yield match.start(), level


def bounds(text, start, end):
    """Expand a prefix to a section, a list/table row, or the end of its sentence."""
    line = text.rfind("\n", 0, start) + 1
    stop = text.find("\n", end)
    if stop < 0:
        stop = len(text)
    levels = dict(headings(text))
    if line in levels:
        stop = next((pos for pos, depth in levels.items()
                     if pos > line and depth <= levels[line]), len(text))
        start = line
    elif re.match(r"\s*(?:\||[-*+] |\d+\. )", text[line:stop]):
        start = line
    else:
        if text[line:start].strip() in {"*", "**", '"', "“"}:
            start = line
        for match in re.finditer(r"""[.!?]+["'”)*\]]*(?=\s|$)""", text[start:stop]):
            if start + match.end() >= end and not text[start:start + match.end()].endswith(("e.g.", "i.e.")):
                stop = start + match.end()
                break
    start += len(text[start:stop]) - len(text[start:stop].lstrip())
    return start, start + len(text[start:stop].rstrip())


def encode(text, a, b):
    quote = text[a:b]
    if "\n" not in quote and len(quote) <= 150:
        return quote
    first, last = quote.split("\n")[0], quote.split("\n")[-1]
    # Keep both adjacent rows readable when each fits on its own YAML line.
    if quote.count("\n") == 1:
        left, right = first.rstrip(), last.lstrip()
        loc = left + " <...> " + right
        if (len(json.dumps(left, ensure_ascii=False)) <= 89
                and len(json.dumps(right, ensure_ascii=False)) <= 95
                and list(_matches(text, loc)) == [(a, b)]):
            return loc
    for width in (50, 75, 120, len(quote)):
        left = first[:width].rsplit(" ", 1)[0] if len(first) > width else first
        right = last[-width:].split(" ", 1)[-1] if len(last) > width else last
        if len(left) + len(right) >= len(quote):
            break
        loc = left.rstrip() + " <...> " + right.lstrip()
        if list(_matches(text, loc)) == [(a, b)]:
            return loc
    if "\n" not in quote:
        return quote
    return None


def encode_parts(text, a, b):
    value = encode(text, a, b)
    if value is not None:
        if re.search(r"[\r\n]|\\[rn]", value) or (a, b) not in _matches(text, value):
            raise ValueError((a, b, value))
        yield value
        return
    # Repeated final line, e.g. both lists in Sludge Plains end with "* Menhir, rarely".
    last = text[text.rfind("\n", a, b)+1:b]
    cut = text.find("\n", text.find(last, a), b)
    if cut < 0:
        cut = text.rfind("\n", a, b)
    if cut <= a:
        raise ValueError(text[a:b][:100])
    yield from encode_parts(text, a, cut)
    yield from encode_parts(text, b - len(text[cut:b].lstrip()), b)


@lru_cache(maxsize=256)
def document(doc):
    return (DATA / "docs" / (doc + ".md")).read_text()


def convert_loc(doc, loc):
    text = document(doc)
    if doc == "Moss" and loc == "Moss can be used to create fire by holding right-click.":
        loc = loc[:-1]
    hits = list(_matches(text, loc))
    if (doc, loc) in SECTIONS:
        line = SECTIONS[doc, loc]
        hits = [m.span() for m in re.finditer("^" + re.escape(line) + "$", text, re.M)]
    elif len(hits) > 1:
        titles = dict(headings(text))
        hits = [(a, b) for a, b in hits if a in titles] or hits
    if not hits:
        raise ValueError((doc, loc))
    result = []
    for hit in hits:
        for value in encode_parts(text, *bounds(text, *hit)):
            if value not in result:
                result.append(value)
    return result


def convert(source):
    # Replace scalar nodes only, preserving all other fields, comments and formatting.
    edits, review = [], []
    for index, question in enumerate(yaml.compose(source, Loader=Loader).value):
        fields = {k.value: v for k, v in question.value}
        if "relevant" not in fields:
            continue
        for entry in fields["relevant"].value:
            fields = {k.value: v for k, v in entry.value}
            doc = fields["doc_id"].value
            if "loc" not in fields:
                continue
            seen = set()
            for node in fields["loc"].value:
                values = [v for v in convert_loc(doc, node.value) if v not in seen]
                for value in values:
                    matches = list(_matches(document(doc), value))
                    if len(matches) > 1:
                        review.append(dict(question=index, doc=doc, loc=value,
                                           lines=[document(doc).count("\n", 0, a)+1 for a, b in matches]))
                replacements = [json.dumps(v, ensure_ascii=False) for v in values]
                seen.update(values)
                a, b = node.start_mark.index, node.end_mark.index
                prefix = source[source.rfind("\n", 0, a)+1:a]
                if replacements:
                    edits.append((a, b, ("\n"+prefix).join(replacements)))
                else:
                    edits.append((a-len(prefix), b+1, ""))
    return apply_edits(source, edits), review


def apply_edits(source, edits):
    parts = []
    cursor = 0
    for a, b, value in sorted(edits):
        parts.extend((source[cursor:a], value))
        cursor = b
    output = "".join(parts) + source[cursor:]
    yaml.load(output, Loader=CheckedLoader)
    return output


def merge_spans(spans, gap):
    """Merge half-open character intervals, including nested and transitive matches."""
    merged = []
    for a, b in sorted(spans):
        if merged and a - merged[-1][1] <= gap:
            merged[-1] = merged[-1][0], max(merged[-1][1], b)
        else:
            merged.append((a, b))
    return merged


def encode_merged(text, spans):
    """Disambiguate repeated table boundaries using one adjacent line if necessary."""
    wanted = set(spans)
    for a, b in spans:
        left = text.rfind("\n", 0, len(text[:a].rstrip())) + 1
        right = text.find("\n", len(text) - len(text[b:].lstrip()))
        if right < 0:
            right = len(text)
        for start, end in [(a, b), (left, b), (a, right), (left, right)]:
            loc = encode(text, start, end)
            if not loc or re.search(r"[\r\n]|\\[rn]", loc):
                continue
            hits = set(_matches(text, loc))
            if (start, end) in hits and hits - {(start, end)} <= wanted:
                yield loc, (start, end)
                break
        else:
            raise ValueError(f"Cannot encode range {a}..{b} unambiguously")


def aligned_spans(original, astra):
    """Both inputs are disjoint within each version. Only positive overlaps connect them."""
    unions = merge_spans(original + astra, -1)
    return tuple([span for span in unions if any(span[0] < b and a < span[1] for a, b in side)]
                 for side in (original, astra))


def span_index(source):
    result = {}
    for i, question in enumerate(yaml.load(source, Loader=CheckedLoader)):
        for entry in question.get("relevant") or []:
            doc = entry["doc_id"]
            if entry.get("loc"):
                result[i, doc] = sorted(hit for loc in entry["loc"] for hit in _matches(document(doc), loc))
    return result


def merge_questions(source, gap, aligned=None):
    """Rewrite only BL loc lists and remove duplicate source entries for the same page."""
    edits, review, extensions = [], [], []
    for index, question in enumerate(yaml.compose(source, Loader=Loader).value):
        sources = {k.value: v for k, v in question.value}.get("relevant")
        if not sources:
            continue
        grouped = {}
        for entry in sources.value:
            fields = {k.value: v for k, v in entry.value}
            doc = fields["doc_id"].value
            if "loc" not in fields:
                continue
            nodes = fields["loc"].value
            if doc in grouped:
                if set(fields) != {"doc_id", "loc"}:
                    raise ValueError(f"Extra fields in duplicate source {doc}")
                start = source.rfind("\n", 0, entry.start_mark.index) + 1
                edits.append((start, nodes[-1].end_mark.index + 1, ""))
            else:
                grouped[doc] = (nodes, [])
            for node in nodes:
                hits = list(_matches(document(doc), node.value))
                if not hits:
                    raise ValueError((index, doc, node.value))
                grouped[doc][1].extend(hits)

        for doc, (nodes, hits) in grouped.items():
            text = document(doc)
            spans = aligned[index, doc] if aligned is not None else merge_spans(hits, gap)
            values, actual = {}, []
            for old, (loc, span) in zip(spans, encode_merged(text, spans), strict=True):
                if old != span:
                    extensions.append(dict(question=index, doc=doc, original=old, expanded=span))
                actual.append(span)
                values[loc] = list(_matches(text, loc))
            if merge_spans(actual, gap) != actual:
                raise ValueError(f"Adjusted boundaries too close: {index}, {doc}")
            for loc, matches in values.items():
                if len(matches) > 1:
                    review.append(dict(question=index, doc=doc, loc=loc,
                                       lines=[text.count("\n", 0, a) + 1 for a, _ in matches]))
            a, b = nodes[0].start_mark.index, nodes[-1].end_mark.index
            prefix = source[source.rfind("\n", 0, a) + 1:a]
            edits.append((a, b, ("\n" + prefix).join(json.dumps(v, ensure_ascii=False) for v in values)))
    return apply_edits(source, edits), review, extensions


def wrap_location(line):
    """Fold a quoted loc at single spaces, keeping YAML's decoded value intact."""
    while len(line) > 100:
        cuts = [m.start() for m in re.finditer(r"(?<=\S) (?=\S)", line)
                if 6 < m.start() <= 100]
        if not cuts:
            raise ValueError(f"No safe YAML wrap point: {line[:100]}")
        cut = next((i for i in cuts if line.startswith(" <...> ", i)), cuts[-1])
        if line.startswith(" <...> ", cut) and len(line) - cut > 95 and cut + 6 in cuts:
            cut += 6
        yield line[:cut]
        line = "      " + line[cut + 1:]
    yield line


def format_questions(source):
    """Reorder top-level blocks without reserializing comments or scalar styles."""
    priority = ("text", "reference_answers", "relevant", "eval_rules")
    lines = source.splitlines()
    result = []
    for question in yaml.compose(source, Loader=Loader).value:
        fields = {}
        end = question.end_mark.line
        for key, _ in reversed(question.value):
            start = key.start_mark.line
            fields[key.value] = [lines[start][2:], *lines[start + 1:end]]
            end = start
        prefix = "- "
        for name in dict.fromkeys((*priority, *reversed(fields))):
            if name in fields:
                first, *rest = fields[name]
                result.append(prefix + first)
                result.extend(rest)
                prefix = "  "
    output = "".join(part + "\n" for line in result for part in
                     (wrap_location(line) if line.startswith('    - "') else [line]))
    if any(len(line) > 100 for line in output.splitlines()):
        raise ValueError("A YAML line exceeds 100 characters")
    if yaml.load(output, Loader=CheckedLoader) != yaml.load(source, Loader=CheckedLoader):
        raise ValueError("Formatting changed question values")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--merge-gap", type=int, default=500, help="Maximum gap in characters, -1 disables merging")
    args = parser.parse_args()
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    review = {"extensions": {}}
    versions = {}
    for key, base in [("original", DATA), ("astra", RESULTS)]:
        result, review[key] = convert((base / "questions.yaml").read_text())
        if args.merge_gap >= 0:
            result, review[key], review["extensions"][key] = merge_questions(result, args.merge_gap)
        versions[key] = result
    if args.merge_gap >= 0:
        old, new = map(span_index, (versions["original"], versions["astra"]))
        initial = {"original": old.copy(), "astra": new.copy()}
        for pair in old.keys() & new.keys():
            old[pair], new[pair] = aligned_spans(old[pair], new[pair])
        for key, index in [("original", old), ("astra", new)]:
            if index == initial[key]:
                continue
            versions[key], review[key], extra = merge_questions(versions[key], -1, index)
            if extra:
                raise ValueError(f"Alignment changed union boundaries: {extra}")
    versions = {key: format_questions(source) for key, source in versions.items()}
    for key, result in versions.items():
        atomic_write(directory / f"{key}.yaml", result)
        print(key, result.count(" <...> "), "ranges,", len(review[key]), "ambiguous")
    atomic_write(directory / "review.json", json.dumps(review, ensure_ascii=False, indent=2))
    working = directory / "questions.yaml"
    if working.exists():
        print(f"Kept existing working copy {working}")
    else:
        atomic_write(working, versions["astra"])


if __name__ == "__main__":
    main()
