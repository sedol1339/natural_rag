from __future__ import annotations
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Protocol

import numpy as np

if TYPE_CHECKING:
    from components.model_client import LLM

from components.tree import TreeKnowledgeBase
from components.routines import (
    apply_optimizations_inplace, extract_entries, routines_logger,  # extract_keywords, find_entries_by_keywords,
    find_similar_entries, get_random_excerpt, insert_entries_inplace,
    propose_optimizations, refine_entries, select_entries_of_interest, split_large_document
)
from components.utils import log_to_file


class Document(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def title(self) -> str | None: ...

    @property
    def text(self) -> str | None: ...

async def add_document_to_base(
    llm: LLM, base: TreeKnowledgeBase, doc: str, seed: int = 0, doc_header: str = ''
):
    # print(f'---------------- KEYWORDS ----------------')
    # keywords = await extract_keywords(llm, doc)
    # top_relevant_entry_names_from_keywords = find_entries_by_keywords(base, keywords)
    # excerpt = base.get_excerpt(top_relevant_entry_names_from_keywords)

    print(f'---------------- BUILDING ----------------')
    new_entries = await extract_entries(llm, doc, doc_header)
    if not new_entries:
        routines_logger.warning('Skipping document part: BUILDING returned no entries')
        return
    top_relevant_entry_names = find_similar_entries(base, new_entries)

    if len(top_relevant_entry_names):
        print(f'---------------- REFINING ----------------')
        excerpt = base.get_excerpt(top_relevant_entry_names)
        entries_of_interest = await select_entries_of_interest(llm, new_entries, excerpt)
        new_entries = await refine_entries(llm, base, new_entries, excerpt, entries_of_interest)
    
    insert_entries_inplace(base, new_entries)

    print(f'---------------- OPTIMIZING ----------------')
    excerpt = get_random_excerpt(base, seed=seed, n_seed_entries=5, max_siblings=20)
    proposed_changes = await propose_optimizations(llm, base, excerpt)
    apply_optimizations_inplace(base, proposed_changes)
    base.check_if_entry_tree_valid()


async def build_base_from_docs(
    llm: LLM, base: TreeKnowledgeBase, docs: Iterable[Document], dump_stages_dir: Path | None = None,
):
    rng = np.random.default_rng(0)
    if dump_stages_dir is not None:
        dump_stages_dir.mkdir(exist_ok=True, parents=True)

    for doc_idx, doc in enumerate(docs):
        log_context = (
            log_to_file(routines_logger, dump_stages_dir / f'step_{doc_idx:04d}.log')
            if dump_stages_dir is not None else nullcontext()
        )
        with log_context:
            print(f'Doc {doc_idx}: id={doc.id} title={doc.title}')

            if not doc.text or not doc.text.strip():
                print('No text, skipping')
                continue

            if len(doc.text) > 4000:
                doc_parts = await split_large_document(llm, doc.text)
                for part_idx, (part_header, part) in enumerate(doc_parts):
                    print(f'Processing part {part_idx}/{len(doc_parts)}')
                    seed = int(rng.integers(0, 2**32))
                    await add_document_to_base(llm, base, part, seed=seed, doc_header=part_header)
            else:
                seed = int(rng.integers(0, 2**32))
                await add_document_to_base(llm, base, doc.text, seed=seed)

            if dump_stages_dir is not None:
                base_repr_file = dump_stages_dir / f'step_{doc_idx:04d}.txt'
                staging_file = base_repr_file.with_suffix('.txt.tmp')
                staging_file.write_text('\n'.join(base.get_excerpt().to_lines()), encoding="utf-8")
                staging_file.replace(base_repr_file)
