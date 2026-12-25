from collections.abc import Sequence
from dataclasses import replace
import logging
from pathlib import Path
from string import Template
from typing import Any, Protocol


LOG = logging.getLogger(__name__)


class Document(Protocol):
    @property
    def title(self) -> str | None: ...

    @property
    def text(self) -> str | None: ...


class HippoRAGPipeline:
    def __init__(
        self,
        save_dir: str | Path,
        llm_model_name: str,
        embedding_model_name: str,
        llm_base_url: str | None = None,
        embedding_base_url: str | None = None,
        retrieval_top_k: int = 200,
        qa_top_k: int = 5,
        force_index_from_scratch: bool = False,
        *,
        agent_description: str | None = None,
        answer_model: str | None = None,
        qa_prompt_tokens: int | None = None,
        **config_overrides: Any,
    ):
        from hipporag import HippoRAG
        from hipporag.utils.config_utils import BaseConfig

        self.retrieval_top_k = retrieval_top_k
        self.qa_prompt_tokens = qa_prompt_tokens

        config = BaseConfig(
            save_dir=str(save_dir),
            llm_name=llm_model_name,
            llm_base_url=llm_base_url,
            embedding_model_name=embedding_model_name,
            embedding_base_url=embedding_base_url,
            retrieval_top_k=retrieval_top_k,
            qa_top_k=qa_top_k,
            force_index_from_scratch=force_index_from_scratch,
            **config_overrides,
        )
        self._rag = HippoRAG(global_config=config)
        if answer_model and answer_model != llm_model_name:
            # HippoRAG derives storage paths from llm_name. Keep OpenIE and the
            # index on the builder model, and switch retrieval filtering and QA.
            from hipporag.llm import _get_llm_class

            answer_llm = _get_llm_class(replace(config, llm_name=answer_model))
            self._rag.llm_model = answer_llm
            self._rag.rerank_filter.llm_infer_fn = answer_llm.infer
            self._rag.rerank_filter.model_name = answer_model
        if agent_description is not None:
            self._add_agent_description(agent_description)

    def _add_agent_description(self, description: str) -> None:
        rerank_system = self._rag.rerank_filter.message_template[0]
        rerank_system["content"] = f"{description}\n\n{rerank_system['content']}"

        manager = self._rag.prompt_template_manager
        # Preserve literal dollar signs and leave upstream's shared templates intact.
        escaped = description.replace("$", "$$")
        for name in manager.list_template_names():
            if name.startswith("rag_qa_"):
                system, *messages = manager.get_template(name)
                scoped_system = {
                    **system,
                    "content": Template(f"{escaped}\n\n{system['content'].template}"),
                }
                manager.templates[name] = [scoped_system, *messages]

    def build_index(self, documents: Sequence[Document]) -> None:
        docs = [
            self._format_document(doc)
            for doc in documents
            if doc.text
        ]
        self._rag.index(docs=docs)

    def generate_answer(self, question: str) -> tuple[str, Any]:
        retrieval_results = self._rag.retrieve(
            queries=[question],
            num_to_retrieve=self.retrieval_top_k,
        )
        query_solutions, response_messages, metadata = self._answer_retrieved(retrieval_results)

        return query_solutions[0].answer, {
            "retrieval": retrieval_results[0],
            "response_message": response_messages[0],
            "metadata": metadata[0],
        }

    def _answer_retrieved(self, retrieval_results):
        if self.qa_prompt_tokens is None:
            return self._rag.rag_qa(retrieval_results)

        from openai import BadRequestError
        from tenacity import RetryError

        budget = self.qa_prompt_tokens
        while True:
            qa_results = [self._limit_qa_documents(result, budget) for result in retrieval_results]
            try:
                return self._rag.rag_qa(qa_results)
            except (BadRequestError, RetryError) as exc:
                cause = exc.last_attempt.exception() if isinstance(exc, RetryError) else exc
                if not isinstance(cause, BadRequestError) or budget <= 6000:
                    raise
                if cause.code != "context_length_exceeded" and "maximum context length" not in str(cause).lower():
                    raise
                budget //= 2
                LOG.warning("Retrying HippoRAG QA with a prompt budget of %d tokens", budget)

    def _limit_qa_documents(self, result, budget):
        import tiktoken

        encoding = tiktoken.get_encoding("o200k_base")
        manager = self._rag.prompt_template_manager
        template = f"rag_qa_{self._rag.global_config.dataset}"
        if not manager.is_template_name_valid(name=template):
            template = "rag_qa_musique"
        messages = manager.render(name=template, prompt_user=f"Question: {result.question}\nThought: ")
        remaining = budget - sum(len(encoding.encode_ordinary(message["content"])) for message in messages)
        if remaining <= 0:
            raise ValueError("HippoRAG QA instructions and question exceed the prompt budget")

        docs = []
        passages = result.docs[:self._rag.global_config.qa_top_k]
        framing = len(encoding.encode_ordinary("Wikipedia Title: \n\n"))
        for passage in passages:
            if remaining <= framing:
                break
            tokens = encoding.encode_ordinary(passage)
            available = remaining - framing
            docs.append(passage if len(tokens) <= available else encoding.decode(tokens[:available], errors="ignore"))
            remaining -= framing + len(tokens)

        if docs != passages:
            LOG.warning("Limited HippoRAG QA context to a prompt budget of %d tokens", budget)
        scores = result.doc_scores[:len(docs)] if result.doc_scores is not None else None
        return replace(result, docs=docs, doc_scores=scores)

    @staticmethod
    def _format_document(doc: Document) -> str:
        if doc.title:
            return f"Title: {doc.title}\n\n{doc.text}"
        return doc.text or ""
