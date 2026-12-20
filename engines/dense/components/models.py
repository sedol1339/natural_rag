"""Independent OpenAI-compatible embedding and chat clients."""

from contextlib import ExitStack

from openai import OpenAI

from natural_rag_evals.rest_api_rag.passages import answer_from_passages, rerank_passages


class Models:
    def __init__(self, resources: ExitStack, settings):
        self.settings = settings
        self.generator = resources.enter_context(
            OpenAI(base_url=settings.openai_base_url, api_key=settings.openai_api_key)
        )

    def rerank(self, question, matches, top_k):
        return rerank_passages(self.generator, self.settings.rerank_model, question, matches, top_k)

    def answer(self, question, matches, *, agent_description: str | None = None, guide=None):
        return answer_from_passages(
            self.generator, self.settings.answer_model, question, matches,
            agent_description=agent_description, guide=guide,
        )
