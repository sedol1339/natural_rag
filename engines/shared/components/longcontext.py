"""Answer from a reusable corpus prefix and optional question-specific evidence."""

import json
from pathlib import Path
import re

from openai import OpenAI, OpenAIError

from components.retrieval.bm25 import search
from components.retrieval.corpus import read_documents
from components.retrieval.passages import TOKENIZER
from components.retrieval.sources import compatible_manifest, load_guide, retrieval_health
from natural_rag.rest_api_rag.arguments import server_parser
from natural_rag.rest_api_rag.server import APIError, EngineServer, require_question, run_server


def document_title(doc):
    return doc["title"] or doc["id"]


_BLOCK = re.compile(r"(?:#{1,6}\s|\||[-+*]\s|\d+[.)]\s|: +|[-=]{3,}$|>\s|~~~|```)")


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


def corpus_text(documents, view, limit):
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


class LongContextServer(EngineServer):
    def __init__(self, options, client):
        self.client = client
        self.model = options.llm_model
        self.position = options.question_position
        self.manifest = json.loads((options.index_dir / "manifest.json").read_bytes())
        self.guide = load_guide(options.guide_dir, self.manifest) if options.guide_dir else None
        self.bm25 = None
        if options.bm25_dir:
            compatible_manifest(options.bm25_dir, self.manifest)
            self.bm25 = options.bm25_dir / "passages.sqlite3"
            if not self.bm25.is_file():
                raise ValueError(f"Missing BM25 passages at {self.bm25}")
            self.top_k = options.bm25_top_k
        self.corpus = corpus_text(
            read_documents(options.index_dir), options.document_view, options.document_tokens,
        )
        super().__init__((options.host, options.port))

    def health(self):
        return retrieval_health("longcontext", self.manifest)

    def build(self, request):
        raise APIError(409, "longcontext requires an existing plain index")

    def prompt(self, question, passages=()):
        blocks = []
        if self.guide is not None:
            blocks.append("llms.txt:\n" + self.guide)
        if self.position == "pre":
            blocks.append("Question:\n" + question)
        blocks.append("Corpus:\n" + self.corpus)
        if description := self.manifest.get("agent_description"):
            blocks.append("Agent description:\n" + description)
        if passages:
            excerpts = "\n\n".join(
                f"Document: {p['title'] or p['doc_id']}\n{p['text']}" for p in passages
            )
            blocks.append("Retrieved excerpts from the original documents:\n" + excerpts)
        blocks.append("Question:\n" + question)
        return "\n\n".join(blocks)

    def answer(self, request):
        question = require_question(request, self.manifest)
        if request.get("params") != {}:
            raise ValueError("answer params must be empty")
        passages = search(self.bm25, question, self.top_k) if self.bm25 else []
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": self.prompt(question, passages)}],
                extra_body={"plugins": [{"id": "web", "enabled": False}]} if "/" in self.model else None,
            )
        except OpenAIError as exc:
            raise APIError(502, f"Chat completion failed ({type(exc).__name__})") from exc
        if not response.choices or not response.choices[0].message.content:
            raise APIError(502, "model returned no answer")
        result = {"answer": response.choices[0].message.content}
        if self.bm25:
            result["extra"] = {"context": passages}
        return result


def main(argv):
    parser = server_parser(__doc__)
    parser.add_argument("--guide-dir", type=Path)
    parser.add_argument("--document-view", choices=("full", "prose"), default="full")
    parser.add_argument("--document-tokens", type=int, help="Limit each document body in cl100k_base tokens")
    parser.add_argument("--bm25-dir", type=Path)
    parser.add_argument("--bm25-top-k", type=int, help="Append this many original BM25 passages (default 5)")
    parser.add_argument("--question-position", choices=("pre", "post"), required=True)
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--openai-base-url", required=True)
    options = parser.parse_args(argv)
    if options.document_tokens is not None and options.document_tokens < 1:
        parser.error("--document-tokens must be positive")
    if options.bm25_top_k is not None and (not options.bm25_dir or options.bm25_top_k < 1):
        parser.error("--bm25-top-k requires --bm25-dir and a positive value")
    options.bm25_top_k = options.bm25_top_k or 5
    with OpenAI(base_url=options.openai_base_url, timeout=2300, max_retries=0) as client:
        run_server(lambda: LongContextServer(options, client))
