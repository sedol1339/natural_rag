"""Independent OpenAI-compatible embedding and chat clients."""

from contextlib import ExitStack
from math import isfinite
from typing import Any

from openai import OpenAI

from natural_rag_evals.rest_api_rag.dense import embedding_text
from natural_rag_evals.rest_api_rag.passages import answer_from_passages


RERANK_BATCH_SIZE = 4


class Models:
    def __init__(self, resources: ExitStack, settings):
        self.settings = settings
        self.generator = resources.enter_context(
            OpenAI(base_url=settings.openai_base_url, api_key=settings.openai_api_key)
        )

    def rerank(self, question, matches, top_k):
        ranked = []
        for start in range(0, len(matches), RERANK_BATCH_SIZE):
            batch = matches[start:start + RERANK_BATCH_SIZE]
            response = self.generator.post("/rerank", cast_to=dict[str, Any], body={
                "model": self.settings.rerank_model,
                "query": question,
                "documents": [embedding_text(match) for match in batch],
                "return_documents": False,
            })
            scores = {}
            for result in response["results"]:
                index, score = result["index"], result["relevance_score"]
                if type(index) is not int or index in scores or not 0 <= index < len(batch):
                    raise ValueError("invalid index in rerank response")
                if type(score) not in (int, float) or not isfinite(score):
                    raise ValueError("invalid score in rerank response")
                scores[index] = score
            if len(scores) != len(batch):
                raise ValueError("rerank response did not score every candidate")
            ranked.extend(dict(match, rerank_score=scores[index]) for index, match in enumerate(batch))
        ranked.sort(key=lambda match: match["rerank_score"], reverse=True)
        return ranked[:top_k]

    def answer(self, question, matches, *, agent_description: str | None = None):
        return answer_from_passages(
            self.generator, self.settings.answer_model, question, matches,
            agent_description=agent_description,
        )
