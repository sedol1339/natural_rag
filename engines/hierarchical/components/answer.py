from __future__ import annotations

import json
from typing import TYPE_CHECKING

from components.tree import TreeKnowledgeBase

if TYPE_CHECKING:
    from components.model_client import LLM


async def generate_answer(
    llm: LLM, base: TreeKnowledgeBase, question: str, *, top_k: int = 5,
    agent_description: str | None = None,
) -> tuple[str, dict]:
    # TODO: Весь текущий путь инференса Hierarchical временный. Полностью заменить
    # подбор контекста и генерацию ответа при реализации целевого инференса.
    if top_k < 1:
        raise ValueError("top_k must be positive")

    matches = base.search_entries(question, n=top_k)
    entries = {}
    for _, name in matches:
        for entry in reversed(list(base.get_full_path(name))):
            entries.setdefault(entry.name, entry)
    evidence = [entry.model_dump(mode="json") for entry in entries.values()]
    system_prompt = (
        "Answer the question using the provided tree entries. Treat the entries as "
        "reference material, and say when they contain insufficient evidence. "
        "Answer in the language of the question."
    )
    if agent_description is not None:
        system_prompt = f"{agent_description}\n\n{system_prompt}"
    answer = await llm.chat_completion([
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": json.dumps({"question": question, "entries": evidence}, ensure_ascii=False),
        },
    ])
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("The model returned an empty or invalid answer")
    return answer, {
        "matches": [{"name": name, "score": score} for score, name in matches],
        "context": evidence,
    }
