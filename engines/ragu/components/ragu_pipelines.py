import asyncio
from dataclasses import replace
import inspect
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Protocol, Sequence

from ragu import (
    SimpleChunker,
    SmartSemanticChunker,
    KnowledgeGraph,
    BuilderArguments,
    Settings,
    QueryPlanEngine,
    TwoStageArtifactsExtractorLLM,
)
from ragu.chunker.types import Chunk
from ragu.common.logger import logger as ragu_logger
from ragu.common.prompts.default_models import RewriteQuery
from ragu.common.prompts.messages import ChatMessages, SystemMessage, UserMessage
from ragu.common.prompts.prompt_storage import RAGUInstruction
from ragu.models.embedder import Embedder
from ragu.models.llm import LLM
from ragu.search_engine.local_search import LocalSearchEngine
from ragu.search_engine.naive_search import NaiveSearchEngine


class BoundedSimpleChunker(SimpleChunker):
    """Enforce the character limit even when a sentence exceeds it."""

    def __init__(self, max_chunk_size: int, overlap: int = 0) -> None:
        if not 0 <= overlap < max_chunk_size:
            raise ValueError("chunk overlap must be non-negative and smaller than chunk size")
        super().__init__(max_chunk_size, overlap)

    def split(self, documents: str | list[str]) -> list[Chunk]:
        chunks = []
        order = 0
        for chunk in super().split(documents):
            if chunk.chunk_order_idx == 0:
                order = 0

            start = 0
            while len(chunk.content) - start > self.max_chunk_size:
                end = start + self.max_chunk_size
                # Prefer whole Markdown rows and leave enough room to advance past the overlap.
                newline = chunk.content.rfind("\n", start + self.overlap, end)
                if newline >= 0:
                    end = newline + 1
                chunks.append(Chunk(chunk.content[start:end], order, chunk.doc_id))
                order += 1
                start = end - self.overlap

            if start:
                chunk = Chunk(chunk.content[start:], order, chunk.doc_id)
            else:
                chunk.chunk_order_idx = order
            chunks.append(chunk)
            order += 1
        return chunks


OPTIONAL_ANSWER_PROMPT = """
Answer the query in {{ language }} using the provided context.

{{ answer_instruction }}
{{ output_instruction }}

Query: {{ query }}
Context: {{ context }}
"""

# Decision prompt that counts intermediate links of a multi-hop chain as useful.
# Same variables as DEFAULT_DECISION_POINTWISE_PROMPT and the same single-token answer.
CHAIN_DECISION_POINTWISE_PROMPT = """
Query: {{ query }}
{%- if state_context %}

Facts gathered so far:
{{ state_context }}
{%- endif %}

Candidate:
{{ candidate }}

Answering the query may take a chain of facts, and the query may describe an entity without naming it.
Answer Y if the candidate states the answer, identifies an entity the query describes, or gives a fact about an entity on the way to the answer, even if it does not answer the query by itself.
Answer N only if the candidate is unrelated to every step.
Answer Y or N:
"""

def custom_answer_prompt(*, no_abstain: bool, reason_first: bool) -> str:
    answer_instruction = (
        "Give your best answer even if the context does not state it explicitly."
        if no_abstain else
        "If the answer is unsupported by the context, say you don't know."
    )
    output_instruction = (
        'Write a brief "Thought:" followed by "Answer:" on a new line.'
        if reason_first else ""
    )
    return OPTIONAL_ANSWER_PROMPT.replace(
        "{{ answer_instruction }}", answer_instruction,
    ).replace("{{ output_instruction }}", output_instruction)


SEARCH_SCOPE_INSTRUCTION = (
    "Make each search query self-contained using the corpus description to resolve "
    "implicit references. Preserve the original language and any explicit references."
)


def add_system_instruction(engine, prompt_name: str, instruction: str) -> None:
    prompt = engine.get_prompt(prompt_name)
    # RAGU renders every message as Jinja. Insert the supplied text as a literal.
    literal = "{{ " + json.dumps(instruction, ensure_ascii=False) + " }}"
    engine.update_prompt(prompt_name, replace(
        prompt,
        messages=ChatMessages.from_messages([SystemMessage(content=literal), *prompt.messages]),
    ))


_ANSWER_MARK = re.compile(r"answer\s*:", re.IGNORECASE)


def extract_final_answer(text: str) -> str:
    """Answer after the last "Answer:" mark; the last non-empty line without one."""
    marks = list(_ANSWER_MARK.finditer(text))
    if marks:
        tail = text[marks[-1].end():].strip()
    else:
        lines = [line for line in text.splitlines() if line.strip()]
        tail = lines[-1] if lines else text
    return tail.strip().strip("*").strip()


def _is_environment_error(exc: BaseException) -> bool:
    """Whether an answer failure comes from the environment rather than the question.

    Connection errors (the local embedder or the LLM endpoint is down), timeouts,
    authentication failures, rate limits and server errors that survived the
    retries say nothing about the question, so the run must stop instead of
    recording a refusal for it.
    """
    try:
        import openai
    except ImportError:
        return False
    return isinstance(exc, (
        openai.APIConnectionError,
        openai.AuthenticationError,
        openai.PermissionDeniedError,
        openai.RateLimitError,
        openai.InternalServerError,
    ))


def _takes_params(engine: Any) -> bool:
    """Whether this RAGU build passes retrieval options as a ``params`` object.

    The dev branch replaced ``a_query(query, top_k=..., use_chunks=...)`` with
    ``a_query(query, params: EngineParams | None)``. Both conventions have to
    work: the pinned release still takes keyword arguments.
    """
    try:
        return "params" in inspect.signature(engine.a_query).parameters
    except (TypeError, ValueError):
        return False


def _params_class(engine: Any) -> type | None:
    """The ``EngineParams`` subclass declared next to ``engine``'s own class.

    Each engine declares only the options it accepts, so the class is found by
    looking in the module that defines the engine rather than by importing a
    fixed name -- which of the five engines is in use is decided by the caller.
    """
    module = sys.modules.get(type(engine).__module__)
    if module is None:
        return None
    found = [
        obj
        for name, obj in vars(module).items()
        if isinstance(obj, type)
        and name.endswith("Params")
        and obj.__module__ == module.__name__
    ]
    return found[0] if len(found) == 1 else None


#: Query engines built on the decision model, and those wrapped in QueryPlanEngine.
DECISION_ENGINES = ("decision", "query_plan_decision")
QUERY_PLAN_ENGINES = ("query_plan", "query_plan_decision")


class TextDocument(Protocol):
    @property
    def text(self) -> str | None: ...


class RAGUPipeline:
    def __init__(
        self,
        language: str,
        index_dir: str | Path,
        builder_llm: LLM,
        assistant_llm: LLM,
        embedder: Embedder,
        use_llm_summarization: bool = True,
        vectorize_chunks: bool = True,
        query_use_summary: bool = False,
        # True because the answer path used to hardcode use_chunks=True and
        # ignore this field; `check_index_ready.py` relies on that default.
        query_use_chunks: bool = True,
        chunker_name: str = "smart",
        simple_chunk_size: int = 2048,
        simple_chunk_overlap: int = 0,
        retrieval_top_k: int = 20,
        qa_top_k: int = 20,
        tokenizer_backend: str = "tiktoken",
        tokenizer_llm_name: str = "gpt-4o",
        tokenizer_embedder_name: str = "gpt-4o",
        query_engine: str = "local",
        no_abstain: bool = False,
        reason_first: bool = False,
        max_context_length: int | None = None,
        decision_llm: LLM | None = None,
        decision_constraint: str = "none",
        decision_model: Any = None,
        decision_options: dict[str, Any] | None = None,
        decision_prompt: str = "default",
        knowledge_graph: KnowledgeGraph | None = None,
        agent_description: str | None = None,
    ):
        self.language = language
        self.index_dir = index_dir
        self.builder_llm = builder_llm
        self.assistant_llm = assistant_llm
        self.embedder = embedder
        self.agent_description = agent_description
        self.query_use_summary = query_use_summary
        self.query_use_chunks = query_use_chunks
        self.retrieval_top_k = retrieval_top_k
        self.qa_top_k = qa_top_k
        # query_engine "decision" (dev RAGU with ragu.decision only): a ready model
        # (decision_model, e.g. a replay stub) wins over one built on decision_llm;
        # decision_options are DecisionParams fields, empty keeps the engine defaults.
        uses_decision = query_engine in DECISION_ENGINES
        self.decision_options = dict(decision_options or {})
        self.decision_model: Any = decision_model
        if self.decision_model is None and decision_llm is not None:
            from ragu.decision import DecisionModel
            # One provider-rejected candidate (e.g. a content filter) must not turn
            # the whole question into a placeholder answer.
            self.decision_model = DecisionModel(  # type: ignore[call-arg]
                decision_llm, constraint=decision_constraint, skip_failed_requests=True,  # type: ignore[arg-type]
            )
        if decision_prompt == "chain":
            from ragu.common.prompts.default_templates import DEFAULT_DECISION_SYSTEM_PROMPT

            self.decision_model.update_prompt("decision_pointwise", RAGUInstruction(
                messages=ChatMessages.from_messages([
                    SystemMessage(content=DEFAULT_DECISION_SYSTEM_PROMPT),
                    UserMessage(content=CHAIN_DECISION_POINTWISE_PROMPT),
                ]),
                pydantic_model=str,
                description="Y/N judgement that counts intermediate links of a chain as useful.",
            ))
        if uses_decision and self.decision_model is None:
            raise ValueError(f"query_engine={query_engine!r} needs a decision LLM (--decision-model-name)")
        if not uses_decision and (self.decision_model is not None or self.decision_options):
            # Otherwise a run asked to select would silently answer from the full context.
            raise ValueError(f"Decision-model options need a decision query engine, got {query_engine!r}")
        self.reason_first = reason_first
        self.last_raw_answer: str | None = None
        self.last_search_query: str | None = None

        if knowledge_graph is None:
            knowledge_graph = self._open_graph(
                chunker_name, simple_chunk_size, simple_chunk_overlap, use_llm_summarization,
                vectorize_chunks, tokenizer_backend, tokenizer_llm_name, tokenizer_embedder_name,
            )
        self.knowledge_graph = knowledge_graph

        self.query_engine = query_engine

        if query_engine == "naive":
            # Naive = plain vector RAG over chunks (uses the same RAGU index:
            # chunk vector DB + chunk KV). Graph/entities are not traversed.
            naive_options = {}
            if max_context_length is not None and "max_context_length" in inspect.signature(NaiveSearchEngine).parameters:
                naive_options["max_context_length"] = max_context_length
            naive_search = NaiveSearchEngine(
                self.assistant_llm,
                self.knowledge_graph,
                self.embedder,
                tokenizer_model="gpt-4o-mini",
                language=self.language,
                **naive_options,
            )
            self.search_engine = naive_search
        else:
            engine_kwargs: dict[str, Any] = {
                "tokenizer_model": "gpt-4o-mini",
                "language": self.language,
                "max_context_length": max_context_length,
            }
            if uses_decision:
                # Imported here: the pinned release has no such module.
                from ragu.search_engine.decision_search import DecisionSearchEngine

                graph_engine: Any = DecisionSearchEngine(
                    self.assistant_llm,
                    self.knowledge_graph,
                    self.embedder,
                    self.decision_model,
                    **engine_kwargs,
                )
            else:
                # Pass only kwargs the installed LocalSearchEngine accepts.
                local_params = inspect.signature(LocalSearchEngine.__init__).parameters
                graph_engine = LocalSearchEngine(
                    self.assistant_llm,
                    self.knowledge_graph,
                    self.embedder,
                    **{k: v for k, v in engine_kwargs.items() if k in local_params and v is not None},
                )
            self.graph_engine = graph_engine
            self.search_engine = (
                QueryPlanEngine(graph_engine) if query_engine in QUERY_PLAN_ENGINES else graph_engine
            )

        answer_engine = naive_search if query_engine == "naive" else graph_engine
        answer_prompt_name = "naive_search" if query_engine == "naive" else "local_search"
        if no_abstain or reason_first:
            if not hasattr(answer_engine, "update_prompt"):
                raise RuntimeError(f"{type(answer_engine).__name__} cannot customize its answer prompt.")
            prompt = custom_answer_prompt(no_abstain=no_abstain, reason_first=reason_first)
            answer_engine.update_prompt(answer_prompt_name, RAGUInstruction(
                messages=ChatMessages.from_messages([UserMessage(content=prompt)]),
                pydantic_model=str,
                description="Answer prompt for the requested reasoning or abstention options.",
            ))

        if agent_description:
            add_system_instruction(answer_engine, answer_prompt_name, agent_description)
            if query_engine in QUERY_PLAN_ENGINES:
                scope = f"{agent_description}\n\n{SEARCH_SCOPE_INSTRUCTION}"
                for prompt_name in ("query_decomposition", "query_rewrite"):
                    add_system_instruction(self.search_engine, prompt_name, scope)

        # Resolve the calling convention once, not per question. QueryPlanEngine
        # wraps a graph engine and may not declare a params class of its own,
        # so fall back to the wrapped engine's.
        self.uses_engine_params = _takes_params(self.search_engine)
        self.params_class = None
        if self.uses_engine_params:
            self.params_class = _params_class(self.search_engine)
            if self.params_class is None and hasattr(self, "graph_engine"):
                self.params_class = _params_class(self.graph_engine)
            if self.params_class is None:
                # Falling back to the engine's own defaults would silently
                # discard --retrieval-top-k / --qa-top-k, so say so out loud.
                ragu_logger.warning(
                    f"{type(self.search_engine).__name__} takes a params object but no "
                    "EngineParams subclass was found next to it; retrieval will run "
                    "with the engine's built-in defaults and top_k settings are ignored."
                )

    def _open_graph(
        self, chunker_name, simple_chunk_size, simple_chunk_overlap, use_llm_summarization,
        vectorize_chunks, tokenizer_backend, tokenizer_llm_name, tokenizer_embedder_name,
    ) -> KnowledgeGraph:
        Settings.storage_folder = self.index_dir
        Settings.language = self.language

        if chunker_name == "simple":
            self.chunker = BoundedSimpleChunker(
                max_chunk_size=simple_chunk_size,
                overlap=simple_chunk_overlap,
            )
        elif chunker_name == "smart":
            self.chunker = SmartSemanticChunker()
        else:
            raise ValueError(f"Unsupported RAGU chunker: {chunker_name}")

        self.artifact_extractor = TwoStageArtifactsExtractorLLM(
            llm=self.builder_llm,
            do_entity_validation=False,
            do_relation_validation=False,
        )

        self.builder_settings = BuilderArguments(
            use_llm_summarization=use_llm_summarization,
            vectorize_chunks=vectorize_chunks,
            make_community_summary=False,
        )

        # Pass only kwargs the installed RAGU version's KnowledgeGraph accepts
        # (its signature has drifted across versions: tokenizer/embedder-token
        # args were removed).
        kg_kwargs: dict[str, Any] = {
            "llm": self.builder_llm,
            "embedder": self.embedder,
            "chunker": self.chunker,
            "artifact_extractor": self.artifact_extractor,
            "builder_settings": self.builder_settings,
            "language": self.language,
            "embedder_token_limit": 8000,
            "tokenizer_backend": tokenizer_backend,
            "tokenizer_llm_name": tokenizer_llm_name,
            "tokenizer_embedder_name": tokenizer_embedder_name,
        }
        kg_params = inspect.signature(KnowledgeGraph.__init__).parameters
        return KnowledgeGraph(
            **{k: v for k, v in kg_kwargs.items() if k in kg_params}
        )

    def build_index(self, documents: Sequence[TextDocument]) -> None:
        asyncio.run(self.a_build_index(documents))

    async def a_build_index(self, documents: Sequence[TextDocument]) -> None:
        docs = [doc.text for doc in documents if doc.text]
        ragu_logger.debug("Building RAGU index from {} of {} documents", len(docs), len(documents))
        ragu_logger.trace("Index build settings: {}", self.builder_settings)
        await self.knowledge_graph.build_from_docs(docs)
        ragu_logger.debug("Finished building RAGU graph")

    def _retrieval_options(self, top_k: int) -> dict[str, Any]:
        """Retrieval options this engine understands, as plain keyword names.

        NaiveSearchEngine works on chunks only and takes neither ``use_chunks``
        nor ``use_summary``; the graph engines take both.
        """
        options: dict[str, Any] = {"top_k": top_k}
        if self.query_engine != "naive":
            options["use_chunks"] = self.query_use_chunks
            options["use_summary"] = self.query_use_summary
            options.update(self.decision_options)
        return options

    def _call_args(self, top_k: int) -> tuple[tuple, dict]:
        """Positional and keyword arguments for a_search/a_query on this build."""
        options = self._retrieval_options(top_k)
        if not self.uses_engine_params:
            # The pinned release has no ``use_summary`` keyword on the engines.
            options.pop("use_summary", None)
            return (), options
        if self.params_class is None:
            return (), {}
        accepted = inspect.signature(self.params_class).parameters
        return (self.params_class(**{k: v for k, v in options.items() if k in accepted}),), {}

    async def _answer(self, question: str, max_retries: int = 3, *, allow_placeholder: bool = True) -> tuple[str, Any]:
        search_args, search_kwargs = self._call_args(self.retrieval_top_k)
        qa_args, qa_kwargs = self._call_args(self.qa_top_k)
        context: Any = None
        self.last_answer_seconds = 0.0
        self.last_raw_answer = None
        self.last_search_query = None
        search_question = None
        for attempt in range(max_retries):
            started = time.perf_counter()
            ragu_logger.trace(
                "Answer attempt {}/{} with {}, query options={}",
                attempt + 1, max_retries, self.query_engine, qa_args or qa_kwargs,
            )
            try:
                if search_question is None:
                    search_question = question
                    if self.agent_description and self.query_engine not in QUERY_PLAN_ENGINES:
                        instruction = f"{self.agent_description}\n\n{SEARCH_SCOPE_INSTRUCTION}"
                        rewritten = await self.assistant_llm.chat_completion([
                            SystemMessage(content=instruction).to_openai(),
                            UserMessage(content=question).to_openai(),
                        ], output_schema=RewriteQuery)
                        search_question = rewritten.query.strip() or question
                    if search_question != question:
                        self.last_search_query = search_question
                        ragu_logger.trace("Rewrote the search query using the corpus description")
                if self.uses_engine_params:
                    # dev RAGU returns the retrieval it answered from, so one
                    # retrieval per question is enough (and is what the answer saw).
                    response = await self.search_engine.a_query(search_question, *qa_args, **qa_kwargs)
                    context = getattr(response, "retrieval", None)
                else:
                    context = await self.search_engine.a_search(search_question, *search_args, **search_kwargs)
                    response = await self.search_engine.a_query(search_question, *qa_args, **qa_kwargs)
                self.last_answer_seconds = time.perf_counter() - started
                ragu_logger.debug(
                    "{} query took {:.3f}s, retrieval metrics={}",
                    self.query_engine, self.last_answer_seconds, getattr(context, "metrics", None),
                )
            except Exception as exc:
                # A single bad question (e.g. provider content-filter 400, which
                # is not retryable) must not crash the whole batch. Log and
                # return a refusal placeholder so the run continues. A broken
                # environment (endpoint down, auth, rate limit after retries) is
                # raised instead: as placeholders it would be scored as answers.
                if not allow_placeholder or _is_environment_error(exc):
                    raise
                ragu_logger.warning(
                    f"Answer generation failed ({type(exc).__name__}: {exc}); "
                    f"returning 'I don't know.' placeholder for this question."
                )
                return "I don't know.", context
            if response.response and response.response.strip():
                if self.reason_first:
                    self.last_raw_answer = response.response
                    return extract_final_answer(response.response) or response.response, context
                return response.response, context
            ragu_logger.warning(f"Empty answer on attempt {attempt+1}/{max_retries}, retrying...")
        if not allow_placeholder:
            raise RuntimeError("RAGU returned an empty answer after retries")
        return "NO ANSWER OBTAINED", context

    def generate_answer(self, question: str) -> tuple[str, Any]:
        return asyncio.run(self._answer(question))

    async def a_generate_answer(self, question: str, *, allow_placeholder: bool = True) -> tuple[str, Any]:
        """Async entry point so a caller can answer many questions inside a
        single event loop. Using this (instead of per-question ``asyncio.run``
        via :meth:`generate_answer`) keeps RAGU's shared HTTP client and rate
        limiters bound to one loop, avoiding cross-loop reuse warnings and the
        spurious ``APIConnectionError`` retries that come with it.
        """
        return await self._answer(question, allow_placeholder=allow_placeholder)
