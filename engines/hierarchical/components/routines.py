from __future__ import annotations
import logging
from pathlib import Path
from typing import TYPE_CHECKING, cast
from collections import defaultdict
from itertools import chain, islice

import numpy as np
import pandas as pd
from openai import LengthFinishReasonError, OpenAIError
from pydantic import ValidationError

if TYPE_CHECKING:
    from components.model_client import LLM

from components.tree import TreeKnowledgeBase, Excerpt
from components.prompts import (
    CLARIFY_PROMPT, INSERT_PROMPT, BUILD_PROMPT, OPTIMIZE_PROMPT, SPLITTING_PROMPT # , KEYWORDS_PROMPT
)
from components.entry_models import (
    Change, Changes, EntriesList, Entry, Names, SplitDocument #, Keywords
)
from components.utils import redirect_to_stdout

routines_logger = logging.getLogger("routines")
routines_logger.propagate = False
redirect_to_stdout(routines_logger)

# llm routines

async def split_large_document(llm: LLM, doc: str) -> list[tuple[str, str]]:
    sections = doc.split('\n\n')
    doc_with_marked_sections = '\n\n'.join([
        f'(Sec {i})\n' + sec for i, sec in enumerate(sections)
    ])
    split_rules = cast(SplitDocument, await llm.chat_completion(
        [{"role": "user", "content": SPLITTING_PROMPT.format(
            document_with_marked_sections=doc_with_marked_sections,
        )}],
        output_schema=SplitDocument,
    ))
    if split_rules.parts is None:
        return [('', doc)]

    if split_rules.parts and split_rules.parts[0].starting_section_id == 1:
        split_rules.parts[0].starting_section_id = 0

    starts = [part.starting_section_id for part in split_rules.parts]
    if not starts or starts[0] != 0 or starts != sorted(set(starts)) or starts[-1] >= len(sections):
        routines_logger.warning('Invalid split boundaries %r; processing the entire document as one part', starts)
        return [('', doc)]
    for part in split_rules.parts:
        routines_logger.info(f'Extracted part: {part}')
    
    results: list[tuple[str, str]] = []
    for part_idx, part_info in enumerate(split_rules.parts):
        end_section_idx = (
            split_rules.parts[part_idx + 1].starting_section_id
            if part_idx != len(split_rules.parts) - 1
            else None
        )
        part = '\n\n'.join(sections[part_info.starting_section_id:end_section_idx])
        results.append((part_info.header, part))
    
    return results


# async def extract_keywords(llm: LLM, doc: str) -> Keywords:
#     keywords = cast(Keywords, await llm.chat_completion(
#         [{"role": "user", "content": KEYWORDS_PROMPT.format(document=doc)}],
#         output_schema=Keywords,
#     ))
#     logger.info(f'Main keywords:', keywords.main)
#     logger.info(f'Additional keywords:', keywords.additional)
#     return keywords


async def extract_entries(llm: LLM, doc: str, doc_header: str = '') -> list[Entry]:
    new_entries = cast(EntriesList, await llm.chat_completion(
        [{"role": "user", "content": BUILD_PROMPT.format(
            document_metainfo=doc_header,
            document=doc,
            # excerpt_tree='\n'.join(excerpt.to_lines()),
        )}],
        output_schema=EntriesList,
    )).entries
    routines_logger.info(f'Extracted {len(new_entries)} entries')
    return new_entries


async def select_entries_of_interest(llm: LLM, new_entries: list[Entry], excerpt: Excerpt) -> list[str]:
    prompt = CLARIFY_PROMPT.format(
        new_entries='\n'.join([e.model_dump_json() for e in new_entries]),
        excerpt_tree='\n'.join(excerpt.to_lines()),
    )
    try:
        names_to_clarify = cast(Names, await llm.chat_completion(
            [{"role": "user", "content": prompt}], output_schema=Names,
        )).names
    except (LengthFinishReasonError, ValidationError):
        routines_logger.warning('Invalid clarification response; retrying with explicit JSON instructions')
        try:
            names_to_clarify = cast(Names, await llm.chat_completion(
                [{"role": "user", "content": prompt + (
                    '\nReturn only a JSON object with a names array. Use exact entry names, '
                    'without summaries, explanations, or repeated names. Finish immediately '
                    'after the closing brace.'
                )}], output_schema=Names,
            )).names
        except (LengthFinishReasonError, ValidationError):
            routines_logger.warning('Clarification retry failed; selecting all entries in the excerpt')
            names_to_clarify = []
            remaining = list(reversed(list(excerpt.children.values())))
            while remaining:
                node = remaining.pop()
                if node.value != 'root':
                    names_to_clarify.append(node.value.name)
                remaining.extend(reversed(list(node.children.values())))
    routines_logger.info(f'{names_to_clarify=}')
    return names_to_clarify


async def refine_entries(
    llm: LLM, base: TreeKnowledgeBase, new_entries: list[Entry], excerpt: Excerpt, names_to_clarify: list[str]
) -> list[Entry]:
    prompt = INSERT_PROMPT.format(
        new_entries='\n'.join(e.model_dump_json() for e in new_entries),
        excerpt_tree='\n'.join(excerpt.to_lines()),
        excerpt_entries='\n'.join(
            base.get_entry(name).model_dump_json() for name in names_to_clarify if name in base
        ),
    )
    retry_instruction = (
        '\nReturn only a compact JSON object with a nonempty entries array. Include all required '
        'fields and keep text concise and factual. Do not write reasoning or instructions in any '
        'field. Omit unchanged existing entries and finish immediately after the closing brace.'
    )
    for attempt_prompt in (prompt, prompt + retry_instruction):
        try:
            refined_new_entries = cast(EntriesList, await llm.chat_completion(
                [{"role": "user", "content": attempt_prompt}], output_schema=EntriesList,
            )).entries
        except (LengthFinishReasonError, ValidationError) as exc:
            routines_logger.warning('REFINE returned an invalid response: %s', type(exc).__name__)
        else:
            if refined_new_entries:
                break
            routines_logger.warning('REFINE returned no entries')
    else:
        routines_logger.warning('REFINE retry failed; keeping entries from BUILDING')
        return new_entries

    old_and_new_parents: dict[str, list[str]] = defaultdict(lambda: ['', ''])
    for entry in new_entries:
        old_and_new_parents[entry.name][0] = entry.parent or ''
    for entry in refined_new_entries:
        old_and_new_parents[entry.name][1] = entry.parent or ''
    diff_df = pd.DataFrame([
        {'name': name, 'old_parent': old_parent, 'new_parent': new_parent}
        for name, (old_parent, new_parent) in old_and_new_parents.items()
    ])

    with pd.option_context(
        "display.max_rows", None,
        "display.max_columns", None,
        'display.max_colwidth', None,
        'display.width', None,
    ):
        routines_logger.info(diff_df)

    return refined_new_entries


async def propose_optimizations(llm: LLM, base: TreeKnowledgeBase, excerpt: Excerpt) -> list[Change]:
    excerpt_text = '\n'.join(excerpt.to_lines())
    try:
        proposed_changes = cast(Changes, await llm.chat_completion(
            [{"role": "user", "content": OPTIMIZE_PROMPT.format(
                excerpt_tree=excerpt_text,
            )}],
            output_schema=Changes,
            max_retries=0,
        )).changes
    except (OpenAIError, ValueError) as exc:
        routines_logger.warning('Skipping OPTIMIZING: %s', type(exc).__name__)
        return []

    entries = base.entries()
    names_by_label = {f'{entry.name}: {entry.summary}': entry.name for entry in entries.values()}
    for change in proposed_changes:
        if change.entry not in entries:
            change.entry = names_by_label.get(change.entry, change.entry)
        if change.new_parent is not None and change.new_parent not in entries:
            change.new_parent = names_by_label.get(change.new_parent, change.new_parent)

    proposed_changes = [
        change for change in proposed_changes
        if change.entry in entries
        and (change.new_parent is None or change.new_parent in entries)
        and entries[change.entry].parent != change.new_parent
    ]

    diff_df = pd.DataFrame([
        {
            'entry': change.entry,
            'old_parent': base.get_entry(change.entry).parent,
            'new_parent': change.new_parent
        }
        for change in proposed_changes
    ])

    with pd.option_context(
        "display.max_rows", None,
        "display.max_columns", None,
        'display.max_colwidth', None,
        'display.width', None,
    ):
        routines_logger.info(diff_df)
    
    return proposed_changes


# knowledge base routines


# def find_entries_by_keywords(
#     base: TreeKnowledgeBase, keywords: Keywords, additional_multiplier: float = 1 / 3,
# ) -> list[str]:
#     found_relevant_entries: dict[str, float] = defaultdict(float)
#     for query in keywords.main:
#         for score, name in base.search_entries(query, n=50):
#             found_relevant_entries[name] += score
#     for query in keywords.additional:
#         for score, name in base.search_entries(query, n=50):
#             found_relevant_entries[name] += score * additional_multiplier

#     top_relevant_entries = sorted(
#         found_relevant_entries.items(),
#         key=lambda item: -item[1]
#     )[:50]
#     logger.info(f'Top relevant entries from keywords: {top_relevant_entries}')
#     return [name for name, _score in top_relevant_entries]


def find_similar_entries(base: TreeKnowledgeBase, entries: list[Entry]) -> list[str]:
    found_relevant_entries: dict[str, float] = defaultdict(float)
    for entry in entries:
        for query in entry.get_all_fields():
            for score, name in base.search_entries(query, n=50):
                found_relevant_entries[name] += score

    top_relevant_entries = sorted(
        found_relevant_entries.items(),
        key=lambda item: -item[1]
    )[:50]
    routines_logger.info(f'Top relevant entries: {top_relevant_entries}')
    return [name for name, _score in top_relevant_entries]


def insert_entries_inplace(base: TreeKnowledgeBase, new_entries: list[Entry]):
    existing = base.entries()
    incoming = {entry.name: entry for entry in new_entries}
    # Tree excerpts display both names and summaries; parent references need only names.
    names_by_label = {
        f'{entry.name}: {entry.summary}': entry.name
        for entry in chain(existing.values(), incoming.values())
    }
    missing_parents: dict[str, list[str]] = defaultdict(list)
    for entry in incoming.values():
        if entry.parent is not None and entry.parent not in existing and entry.parent not in incoming:
            entry.parent = names_by_label.get(entry.parent, entry.parent)
            if entry.parent not in existing and entry.parent not in incoming:
                missing_parents[entry.parent].append(entry.name)
    for parent, children in missing_parents.items():
        routines_logger.warning(f'Creating missing parent {parent!r} under root for {children!r}')
        incoming[parent] = Entry(
            name=parent, summary=parent, text=f'Parent category of: {", ".join(children)}.',
            keywords=[], parent=None,
        )

    parents = {name: entry.parent for name, entry in (existing | incoming).items()}
    for entry in incoming.values():
        ancestors = set()
        parent = entry.parent
        while parent is not None and parent not in ancestors:
            ancestors.add(parent)
            parent = parents[parent]
        if entry.name in ancestors:
            previous_parent = existing[entry.name].parent if entry.name in existing else None
            # Keep the old parent when its proposed ancestry is acyclic.
            parent = previous_parent
            visited = {entry.name}
            while parent is not None and parent not in visited:
                visited.add(parent)
                parent = parents[parent]
            if parent is not None:
                previous_parent = None
            routines_logger.warning(
                f'Replacing cyclic parent {entry.parent!r} of {entry.name!r} with {previous_parent!r}'
            )
            entry.parent = previous_parent
            parents[entry.name] = previous_parent

    for entry in incoming.values():
        base.add_or_replace_entry(entry)
    base.check_if_entry_tree_valid()
    routines_logger.info(f'Inserted/modified entries: {[entry.name for entry in new_entries]}')


def get_random_excerpt(base: TreeKnowledgeBase, seed: int, n_seed_entries: int = 5, max_siblings: int = 20):
    rng = np.random.default_rng(seed)
    seed_entries = rng.choice(sorted(base.entries()), n_seed_entries)
    routines_logger.info(f'Seed entries: {seed_entries}')
    seed_entries_with_parents = sorted(set([
        e.name for e in chain(*[base.get_full_path(e) for e in seed_entries])
    ]))
    all_entries_to_include = sorted(set(chain(*[
        islice(sorted(base.get_siblings(e)), max_siblings) for e in seed_entries_with_parents
    ])))
    rng.shuffle(all_entries_to_include)
    excerpt = base.get_excerpt(all_entries_to_include)
    routines_logger.info(f'Total excerpt lines: {len(excerpt.to_lines())}')
    return excerpt


def apply_optimizations_inplace(base: TreeKnowledgeBase, changes: list[Change]):
    # Apply root moves first so reversing a parent-child relationship is possible.
    for change in sorted(changes, key=lambda change: change.new_parent is not None):
        if change.entry not in base or (change.new_parent is not None and change.new_parent not in base):
            continue
        if change.new_parent is not None and any(
            ancestor.name == change.entry for ancestor in base.get_full_path(change.new_parent)
        ):
            routines_logger.warning(f'Skipping cyclic parent change: {change.entry!r} -> {change.new_parent!r}')
            continue
        base.get_entry(change.entry).parent = change.new_parent
