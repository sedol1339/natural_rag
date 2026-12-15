from collections.abc import Sequence
from pathlib import Path
from string import Template
from typing import Any, Protocol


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
        **config_overrides: Any,
    ):
        from hipporag import HippoRAG
        from hipporag.utils.config_utils import BaseConfig

        self.retrieval_top_k = retrieval_top_k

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

    def check_index(self, documents: Sequence[Document] | None = None) -> None:
        # HippoRAG can open a directory with missing files as empty storage.
        # Prepare retrieval now to check the graph, embeddings and OpenIE cache
        # together without sending a question or calling the model provider.
        rag = self._rag
        passages = rag.chunk_embedding_store.get_all_id_to_rows()
        if not passages or not rag.fact_embedding_store.get_all_ids():
            raise ValueError("HippoRAG index requires passages and extracted facts")
        if documents is not None:
            expected = {self._format_document(doc) for doc in documents}
            actual = {row["content"] for row in passages.values()}
            if actual != expected:
                raise ValueError("HippoRAG index contents do not match the requested corpus")
        rag.prepare_retrieval_objects()

    def generate_answer(self, question: str) -> tuple[str, Any]:
        retrieval_results = self._rag.retrieve(
            queries=[question],
            num_to_retrieve=self.retrieval_top_k,
        )
        query_solutions, response_messages, metadata = self._rag.rag_qa(
            retrieval_results,
        )

        return query_solutions[0].answer, {
            "retrieval": retrieval_results[0],
            "response_message": response_messages[0],
            "metadata": metadata[0],
        }

    @staticmethod
    def _format_document(doc: Document) -> str:
        if doc.title:
            return f"Title: {doc.title}\n\n{doc.text}"
        return doc.text or ""
