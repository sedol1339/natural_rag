from __future__ import annotations

from typing import TYPE_CHECKING

from components.tree import TreeKnowledgeBase

if TYPE_CHECKING:
    from components.model_client import LLM


DEFAULT_TOP_K = 15


def select_matches(base: TreeKnowledgeBase, question: str, top_k: int) -> list[tuple[float, str]]:
    ranked = base.search_entries(question, n=None)
    matches = ranked[:top_k]
    selected = {entry.name for _, name in matches for entry in base.get_full_path(name)}
    remaining = 2 * top_k - len(selected)
    if remaining <= 0:
        return matches

    # Keep the parent set fixed so the second pass expands only one level.
    for score, name in ranked:
        if name in selected:
            continue
        parent = base.get_entry(name).parent
        if parent is None or parent in selected:
            matches.append((score, name))
            remaining -= 1
            if remaining == 0:
                break
    return matches


async def generate_answer(
    llm: LLM, base: TreeKnowledgeBase, question: str, *, top_k: int = DEFAULT_TOP_K,
    agent_description: str | None = None,
) -> tuple[str, dict]:
    if top_k < 1:
        raise ValueError("top_k must be positive")

    matches = select_matches(base, question, top_k)
    excerpt = base.get_excerpt([name for _, name in matches])
    tree = "\n".join(excerpt.to_lines(include_text=True))
    evidence = [entry.model_dump(mode="json") for entry in excerpt.iter_entries()]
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
            "content": f"Question: {question}\n\nTree:\n{tree}",
        },
    ])
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("The model returned an empty or invalid answer")
    return answer, {
        "matches": [{"name": name, "score": score} for score, name in matches],
        "context": evidence,
    }
