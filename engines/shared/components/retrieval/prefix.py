"""Render a deterministic corpus prefix for an answer prompt."""

import re

from components.retrieval.passages import TOKENIZER


_BLOCK = re.compile(r"(?:#{1,6}\s|\||[-+*]\s|\d+[.)]\s|: +|[-=]{3,}$|>\s|~~~|```)")


def document_title(doc):
    return doc["title"] or doc["id"]


def prose(text):
    """Keep Markdown prose paragraphs and omit lists, tables, headings and code blocks."""
    paragraphs = []
    fence = None
    for block in re.split(r"\n[ \t]*\n", text.replace("\r\n", "\n")):
        lines = []
        skip = fence is not None
        for line in block.splitlines():
            stripped = line.strip()
            if stripped.startswith(("```", "~~~")):
                marker = stripped[:3]
                if fence is None:
                    fence = marker
                elif marker == fence:
                    fence = None
                skip = True
            if _BLOCK.match(stripped) or line.startswith(("    ", "\t")):
                skip = True
            lines.append(stripped)
        if not skip and lines:
            paragraphs.append(" ".join(lines))
    return "\n\n".join(paragraphs)


def corpus_text(documents, view, limit=None):
    if limit is not None:
        import tiktoken
        encoding = tiktoken.get_encoding(TOKENIZER)
    blocks = []
    for doc in sorted(documents, key=lambda d: (document_title(d).casefold(), d["id"])):
        text = prose(doc["text"]) if view == "prose" else doc["text"]
        if limit is not None:
            tokens = encoding.encode_ordinary(text)
            if len(tokens) > limit:
                text = encoding.decode(tokens[:limit], errors="ignore").rstrip() + "…"
        blocks.append(f"Document: {document_title(doc)}\n{text}")
    return "\n\n".join(blocks)
