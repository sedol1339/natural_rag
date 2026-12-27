from __future__ import annotations

import json
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from openai import AsyncOpenAI


class Document(BaseModel):
    """A document in a RAG corpus."""

    id: str = Field(description=(
        'A unique string identifier for a document. If all the documents have'
        ' unique titles, `id` can be equal to the `.title`. Should be a valid'
        ' filepath without extension (that is, may contain slash "/"'
        ' characters).'
    ))

    title: str | None = Field(default=None, description=(
        'A document title, may be None if document is untitled.'
    ))

    text: str | None = Field(default=None, description=(
        'A full text. May be omitted if, for example, no pre-defined PDF'
        ' parsing is given for the dataset. For documents with images, one can'
        ' subclass `Document` with additional fields.'
    ))

    text_path: str | None = Field(default=None, exclude=True)  # Relative to docs/ at load time.

    source: bytes | None = Field(default=None, description=(
        'A source in the original format. For example, PDF bytes or HTML. May'
        ' be omitted, typically in cases when the `text` is given.'
    ))
    
    source_ext: str = Field(default='', description=(
        'An extension for the `.source` as file, starting from dot, if'
        ' specified.'
    ))

    metadata: dict[str, Any] = Field(default_factory=dict, description=(
        'Any additional metadata.'
    ))


class SourceLoc(BaseModel):
    """A location of relevant information in a corpus. If the relevant
    information is scattered across muitple documents, it can be
    represented as a list of `SourceLoc`.
    """
    
    doc_id: str = Field(description=(
        'A unique string identifier for a document.'
    ))
    
    loc: list[tuple[int, int] | str] | None = Field(
        default=None,
        description=(
            'A list of relevant spans. A relevant span is represented either'
            ' as a verbatim quote, as "start <...> end" with single-line'
            ' literal anchors, as character offsets, as a start'
            ' substring (until end of sentence), or as a heading for a section'
            ' in markdown (should be enclosed here in [brackets]).'
        )
    )


class Question(BaseModel):
    """A question for a RAG corpus, supplemented with data to evaluate
    responses (such as the reference answer).
    """

    text: str = Field(description=(
        'A question text.'
    ))
    
    reference_answers: list[str] = Field(
        default_factory=list[str],
        description=(
            'A ground truth answer, if provided. May be more than one.'
        ),
    )
    
    eval_rules: LLMJudgeEvalRubrics | None = Field(
        default=None,
        description=(
            'One or more rubrics if the question supports fine-grained evaluation.'
        )
    )
    
    relevant: list[SourceLoc] | None = Field(default=None, description=(
        'Locations of the relevant information in the corpus, if provided.'
    ))
  
    metadata: dict[str, Any] = Field(default_factory=dict, description=(
        'Any additional metadata. For example, may have "tags" field with a'
        ' list of tags for the question. May also contain "comment" field'
        ' which is an optional commentary about the question. The comment may'
        ' explain why the qustion have some tag, or why it lacks the ground'
        ' truch answer etc. Is for practioners to read. By default is also'
        ' used by LLM-as-judge.'
    ))


class LLMJudgeEvalRubrics(BaseModel):
    """Rubrics for fine-grained evaluation of an answer by an LLM judge."""

    rubrics: dict[str, LLMJudgeEvalRubric] = Field(default_factory=dict, description=(
        'Rubrics keyed by identifiers that are unique within the question.'
    ))


class LLMJudgeEvalRubric(BaseModel):
    """A single rule for LLM judge to evaluate the answer granularly."""

    score: int = Field(description=(
        'Points awarded when the rubric applies. Positive scores reward correct'
        ' content, negative scores penalize mistakes, and zero scores mark optional details.'
    ))
    
    rubric: str = Field(description=(
        'An instruction for LLM-as-judge, typically in form of "mention'
        ' <something> in the answer". Should be unambiguous, so that the LLM'
        ' judge can decide whether the rubric applies.'
    ))
  
    metadata: dict[str, Any] = Field(default_factory=dict, description=(
        'Any additional metadata. May contain "comment" field in the same way'
        ' as the `Question` may contain it. By default is also used by'
        ' LLM-as-judge.'
    ))



# classes for LLM judge response:


class RubricsEvaluated(BaseModel):
    """Evaluated LLMJudgeEvalRubrics."""

    rubrics: dict[str, RubricEvaluated] = Field(default_factory=dict, description=(
        'Identifiers and evaluations for each rubric.'
    ))

    @classmethod
    def judge_response_schema(cls, rubric_ids: Iterable[str]) -> dict[str, Any]:
        schema = cls.model_json_schema()
        schema['required'] = ['rubrics']
        schema['additionalProperties'] = False
        schema['$defs']['RubricEvaluated']['additionalProperties'] = False

        rubrics = schema['properties']['rubrics']
        verdict_schema = rubrics['additionalProperties']
        rubrics['properties'] = dict.fromkeys(rubric_ids, verdict_schema)
        rubrics['required'] = list(rubrics['properties'])
        rubrics['additionalProperties'] = False
        return schema

    @classmethod
    def for_empty_answer(cls, rubric_ids: Iterable[str]) -> RubricsEvaluated:
        return cls(rubrics={
            rubric_id: RubricEvaluated(
                decision=False, reasoning="The model returned an empty answer.", confidence="high",
            )
            for rubric_id in rubric_ids
        })

class RubricEvaluated(BaseModel):
    """Evaluated LLMJudgeEvalRubric."""

    reasoning: str = Field(description=(
        'One or two sentences to justify your decision.'
    ))

    confidence: Literal['low', 'moderate', 'high'] = Field(description=(
        'Lower your confidence if you are not sure, or the rubric is ambiguous.'
    ))

    decision: bool = Field(description=(
        'Whether this rubric applies to the answer. If the rubric is negative'
        ' (such as "wrongly mention something"), then decision=True means'
        ' this happened and the assistant should be penalized.'
    ))


HAIKU_5_5 = "anthropic/claude-haiku-5.5"

_RUBRIC_SYSTEM_PROMPT = """You are judge for evaluating the quality of an assistant's
response. The assistant which was guided by the following policy:

{agent_description}

# Your goal as a judge

Evaluate the system answer using the rubrics below.
Use the reference answers as background. For each rubric, decide whether its text
applies to the system answer.

For both positive and negative rubrics, decision=True means that we accept this rubric
(that is, for positive rubrics when decision=True we increase the total score, for
negative rubrics when decision=True we penalize the total score).

If the negative criteria contain wording such as "wrongly mention (something
superfluous)" they apply to the direct answer to the user's question, because
their goal is to penalize false answers to the main question. So, they should
not be applied to extraneous additions to the main answer.

# Example evaluation

For example, the question is: "What are the strongest bosses in the game?"

Reference answer: "Bosses A, B, C."

Rubric 1: +1 score for mentioning A, B, C.
Rubric 2: -1 score for mentioning any other bosses.

Case 1: the assistatnt answers "Strong bosses A, B, C, D".

This case should trigger both rubrics (i.e., on both rubrics decision=true).

Case 2: the assistatnt answers "Strong bosses A, B, C. There are also weaker mini‑bosses D and E".

This case should trigger 1st, but not the 2nd rubric, because D and E are
formulated as useful additions and not an answer to the user's question."""

_RUBRIC_USER_PROMPT = """Your current question to evaluate:

Question: {question}
Reference answer(s): {references}
System answer: {answer}

Rubrics: {rules}

Reply with a JSON object with a "rubrics" field keyed by the exact rubric IDs.
Return one object per ID with "decision" (boolean), "reasoning" (short explanation)
and "confidence" ("low", "moderate", or "high"). Include every ID exactly once."""


class RAGAnswerAndEvals(BaseModel):
    """Container for RAG assistant prompt, answer and evaluation.
    
    Typically one forms a dict from question index to RAGAnswerAndEvals.
    """

    prompt: str | None = Field(default=None, description=(
        'Optional: a prompt passed into RAG assistant that generated the answer.'
    ))

    answer: str = Field(description=(
        'RAG assistant answer.'
    ))

    rubric_evals: RubricsEvaluated | None = Field(default=None, description=(
        'Rubric evaluations for the answer.'
    ))

    async def evaluate(
        self, question: Question, *, client: AsyncOpenAI, model: str,
        max_completion_tokens: int | None = None, agent_description: str | None = None,
        reasoning: str | None = None,
    ) -> None:
        """Evaluate this answer against the question's rubrics and update it in place."""
        rules = question.eval_rules
        if not rules or not rules.rubrics:
            raise ValueError("Question has no evaluation rubrics")

        references = [str(ref) for ref in [
            *question.reference_answers, *(question.metadata.get("answer_aliases") or []),
        ] if str(ref).strip()]
        system_prompt = _RUBRIC_SYSTEM_PROMPT.format(
            agent_description=agent_description or "(no assistant policy were provided)",
        )
        user_prompt = _RUBRIC_USER_PROMPT.format(
            question=question.text,
            references=json.dumps(references, ensure_ascii=False),
            answer=self.answer,
            rules=rules.model_dump_json(),
        )
        sampling_options = {}
        if reasoning is not None:
            sampling_options["reasoning_effort"] = reasoning
        elif model not in {HAIKU_5_5, "openai/gpt-6-luna", "openai/gpt-6.3-astra"}:
            sampling_options["temperature"] = 0
        if max_completion_tokens is not None:
            sampling_options["max_completion_tokens"] = max_completion_tokens
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "rubric_verdicts",
                    "strict": True,
                    "schema": RubricsEvaluated.judge_response_schema(rules.rubrics),
                },
            },
            extra_body={"provider": {"require_parameters": True}}
            if client.base_url.host == "openrouter.ai" else None,
            **sampling_options,
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("Judge reply did not contain a JSON object")
        evaluated = RubricsEvaluated.model_validate_json(content, strict=True)
        if evaluated.rubrics.keys() != rules.rubrics.keys():
            raise ValueError("Judge reply did not match the rubric IDs")
        self.rubric_evals = evaluated


class RAGAnswerAndEvalsWithTrimmedAnswer(RAGAnswerAndEvals):
    """Evaluate only the beginning of a long answer."""

    TRIM_ANSWER_SYMBOLS: ClassVar[int] = 1200
    TRIM_ANSWER_NOTE: ClassVar[str] = "... (The answer was trimmed. Treat this excerpt as the full answer.)"

    async def evaluate(
        self, question: Question, *, client: AsyncOpenAI, model: str,
        max_completion_tokens: int | None = None, agent_description: str | None = None,
        reasoning: str | None = None,
    ) -> None:
        if len(self.answer) > self.TRIM_ANSWER_SYMBOLS:
            self.answer = (
                self.answer[:self.TRIM_ANSWER_SYMBOLS] + self.TRIM_ANSWER_NOTE
            )
        await super().evaluate(
            question, client=client, model=model, max_completion_tokens=max_completion_tokens,
            agent_description=agent_description, reasoning=reasoning,
        )
