"""Answer from the full plain corpus and its llms.txt guide in one completion."""

import json
from pathlib import Path

from openai import OpenAI, OpenAIError

from components.retrieval.corpus import read_documents
from components.retrieval.sources import load_guide, retrieval_health
from natural_rag.rest_api_rag.arguments import server_parser
from natural_rag.rest_api_rag.server import APIError, EngineServer, run_server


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
        super().__init__((options.host, options.port))

    def health(self):
        return retrieval_health("longcontext", self.manifest)

    def build(self, request):
        raise APIError(409, "longcontext requires existing plain and llms indexes")

    def prompt(self, question):
        blocks = ["llms.txt:\n" + self.guide]
        if self.position == "pre":
            blocks.append("Question:\n" + question)
        blocks.append("Corpus:\n" + self.corpus)
        if description := self.manifest.get("agent_description"):
            blocks.append("Agent description:\n" + description)
        blocks.append("Question:\n" + question)
        return "\n\n".join(blocks)

    def answer(self, request):
        if request.get("index_id") != self.manifest["index_id"]:
            raise APIError(409, "missing or mismatched index")
        question = request.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("expected non-empty question")
        if request.get("params") != {}:
            raise ValueError("answer params must be empty")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": self.prompt(question)}],
                extra_body={"plugins": [{"id": "web", "enabled": False}]} if "/" in self.model else None,
            )
        except OpenAIError as exc:
            raise APIError(502, f"Chat completion failed ({type(exc).__name__})") from exc
        if not response.choices or not response.choices[0].message.content:
            raise APIError(502, "model returned no answer")
        return {"answer": response.choices[0].message.content}


def main(argv):
    parser = server_parser(__doc__)
    parser.add_argument("--guide-dir", type=Path, required=True)
    parser.add_argument("--question-position", choices=("pre", "post"), required=True)
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--openai-base-url", required=True)
    options = parser.parse_args(argv)
    with OpenAI(base_url=options.openai_base_url, timeout=2300, max_retries=0) as client:
        run_server(lambda: LongContextServer(options, client))
