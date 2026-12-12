"""Answer questions through a Wikontic pipeline and persist the results."""
from __future__ import annotations

import json
from pathlib import Path

from wikontic_pipeline import FAILED_ANSWER, WikonticPipeline

# Wikontic's answer prompts live inside the installed package and are not
# parameterised, so short-answer mode is applied by appending an instruction to
# the question text. Keep this in mind when comparing against RAGU, whose
# --short-answers replaces the prompt template itself.
SHORT_ANSWER_SUFFIX = (
    "\n\nAnswer as briefly as possible: output only the direct answer — a single "
    "entity, name, number, date, or a short semicolon-separated list. No "
    "explanations, no full sentences. If the answer is unsupported, output "
    "exactly: I don't know."
)


def sample_id_for(question, index: int) -> str:
    """Stable per-question sample id."""
    return str(question.metadata.get("id") or index)


def run_answers(
    pipeline: WikonticPipeline,
    questions: list,
    answers_dir: Path,
    *,
    scope: str = "corpus",
    qa_collapsing: bool = False,
    short_answers: bool = False,
    save_context: bool = True,
    force: bool = False,
) -> dict[str, int]:
    """Answer ``questions`` into ``answers_dir``/<i>.txt.

    Shared by ``wikontic_run.py`` and by ``local/answer_from_index.py``, which
    answers from an index exported off the cluster. Both must skip, retry and
    count identically or the two sets of numbers stop being comparable.
    """
    answers_dir.mkdir(parents=True, exist_ok=True)
    n_failed = 0
    n_written = 0
    n_skipped = 0
    collapsing_context_warned = False

    for q_idx, question in enumerate(questions):
        answer_path = answers_dir / f"{q_idx}.txt"
        if answer_path.exists() and not force:
            n_skipped += 1
            continue
        text = question.text + (SHORT_ANSWER_SUFFIX if short_answers else "")
        sample_id = sample_id_for(question, q_idx) if scope == "per_sample" else None
        if qa_collapsing:
            answer, supporting = pipeline.answer_with_collapsing(text, sample_id=sample_id)
        else:
            answer, supporting = pipeline.generate_answer(text, sample_id=sample_id)
        if not answer or answer == FAILED_ANSWER:
            # Do not persist the failure placeholder: it would satisfy the
            # "answer already exists" check above and the question would
            # never be retried. Missing files are counted by
            # judge_answers.py and build_graphrag_bench_input.py instead.
            n_failed += 1
            continue
        answer_path.write_text(answer, encoding="utf-8")
        n_written += 1

        if save_context:
            context = pipeline.format_supporting(supporting)
            if qa_collapsing and not collapsing_context_warned:
                # answer_with_qa_collapsing returns no triplets at all, so the
                # context files would be uniformly empty. Say so once rather
                # than letting retrieval metrics silently read as zero.
                print("NOTE: --qa-collapsing returns no supporting triplets; "
                      "context files will be empty and retrieval metrics "
                      "(evidence_recall / context_relevancy) are not computable "
                      "for this run")
                collapsing_context_warned = True
            (answers_dir / f"{q_idx}.context.json").write_text(
                json.dumps(
                    {"context": context, "n_triplets": len(context)},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    if n_failed:
        print(f"WARNING: {n_failed} question(s) produced no answer; "
              f"no file written, rerun to retry them")
    if pipeline.empty_answers:
        print(f"NOTE: {pipeline.empty_answers} question(s) got an empty answer "
              f"from Wikontic; see 'Empty answer:' lines for whether retrieval "
              f"or the model came up short")
    if pipeline.entity_shape_fixes:
        # Worth reporting: it measures how far this model's replies drift
        # from the shape Wikontic's prompts assume.
        print(f"NOTE: reshaped {pipeline.entity_shape_fixes} entity reply(ies) "
              f"that did not match Wikontic's expected bare-array format")

    return {
        "written": n_written,
        "skipped": n_skipped,
        "failed": n_failed,
        "empty_answers": pipeline.empty_answers,
    }
