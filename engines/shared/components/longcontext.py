"""Answer from the full corpus and its llms.txt guide, with optional dense passages."""

import json
import os
from pathlib import Path

from openai import OpenAI, OpenAIError

from components.retrieval.arguments import add_dense_arguments, validate_dense_arguments
from components.retrieval.combined import passages_prompt
from components.retrieval.corpus import read_documents
from components.retrieval.dense import DenseRetriever
from components.retrieval.sources import compatible_manifest, load_guide, retrieval_health
from natural_rag.rest_api_rag.arguments import server_parser
from natural_rag.rest_api_rag.index_manifest import INDEX_DONE, can_open_index
from natural_rag.rest_api_rag.server import APIError, EngineServer, require_question, run_server


def document_title(doc):
    return doc["title"] or doc["id"]


class LongContextServer(EngineServer):
    def __init__(self, options, client):
        self.client = client
        self.model = options.llm_model
        self.position = options.question_position
        self.manifest = json.loads((options.index_dir / "manifest.json").read_bytes())
        self.guide = load_guide(options.guide_dir, self.manifest)
        documents = read_documents(options.index_dir)
        documents.sort(key=lambda doc: (document_title(doc).casefold(), doc["id"]))
        self.corpus = "\n\n".join(
            f"Document: {document_title(doc)}\n{doc['text']}" for doc in documents
        )
        self.retriever = None
        super().__init__((options.host, options.port), bind_and_activate=False)
        with self.startup() as resources:
            if dense_dir := getattr(options, "dense_dir", None):
                path = dense_dir / "index"
                if not (dense_dir / INDEX_DONE).is_file() or not can_open_index(path, dense_dir / "index.tmp"):
                    raise ValueError(f"No completed index at {dense_dir}")
                dense_manifest = compatible_manifest(path, self.manifest)
                self.retriever = DenseRetriever(resources, options)
                self.dense_index = self.retriever.load(path, dense_manifest)
                self.dense_top_k = options.dense_top_k

    def health(self):
        return retrieval_health("longcontext", self.manifest)

    def build(self, request):
        raise APIError(409, "longcontext requires existing plain and llms indexes")

    def prompt(self, question, passages=None):
        blocks = ["llms.txt:\n" + self.guide]
        if self.position == "pre":
            blocks.append("Question:\n" + question)
        blocks.append("Corpus:\n" + self.corpus)
        if description := self.manifest.get("agent_description"):
            blocks.append("Agent description:\n" + description)
        if passages:
            blocks.append(passages_prompt([
                {field: passage[field] for field in ("doc_id", "title", "text")}
                for passage in passages
            ]))
        blocks.append("Question:\n" + question)
        return "\n\n".join(blocks)

    def answer(self, request):
        question = require_question(request, self.manifest)
        if request.get("params") != {}:
            raise ValueError("answer params must be empty")
        passages = None
        if self.retriever is not None:
            try:
                passages = self.retriever.search(self.dense_index, question, self.dense_top_k)
            except (OpenAIError, ValueError) as exc:
                raise APIError(502, f"Dense retrieval failed ({type(exc).__name__})") from exc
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
        if passages is not None:
            result["extra"] = {"context": passages}
        return result


def main(argv):
    parser = server_parser(__doc__)
    parser.add_argument("--guide-dir", type=Path, required=True)
    parser.add_argument("--question-position", choices=("pre", "post"), required=True)
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--openai-base-url", required=True)
    parser.add_argument("--dense-dir", type=Path, help="Completed dense index for question-specific passages")
    parser.add_argument("--dense-top-k", type=int, help="Number of passages to add before the final question")
    add_dense_arguments(parser)
    options = parser.parse_args(argv)
    if (options.dense_dir is None) != (options.dense_top_k is None):
        parser.error("--dense-dir and --dense-top-k must be set together")
    if options.dense_dir is not None:
        if options.dense_top_k < 1:
            parser.error("--dense-top-k must be positive")
        options.openai_api_key = os.getenv("OPENAI_API_KEY")
        validate_dense_arguments(parser, options)
    with OpenAI(base_url=options.openai_base_url, timeout=2300, max_retries=0) as client:
        run_server(lambda: LongContextServer(options, client))
