"""Registry of supported benchmarks.

Single source of truth for "which benchmarks exist, where their data lives,
and which flags they need". Used by:

* ``python -m natural_rag.datasets.benchmarks`` — prints the registry as a table;
* run scripts — dataset names map to ``datasets/<name>`` paths and answer
  file patterns.

Datasets flagged ``in_repo=False`` require manual installation at their
registered paths. See the ``source`` and ``notes`` fields for each dataset.
Each dataset is a directory of YAML files.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from natural_rag.datasets.dataset import load_agent_description


DATASET_ROOT = Path(__file__).resolve().parents[2] / "datasets"


@dataclass(frozen=True)
class Benchmark:
    name: str
    path: str                    # relative to the repo root
    language: str                # ISO code, for prompts/notes
    docs: int                    # documents in the corpus
    questions: int               # questions with reference answers
    in_repo: bool                # data committed vs manual install
    source: str                  # provenance / paper / URL
    notes: str = ""
    answers_pattern: str = ""    # glob for the consolidated answers JSON
    @cached_property
    def agent_description(self) -> str | None:
        return load_agent_description(DATASET_ROOT.parent / self.path)

    def default_answers_pattern(self) -> str:
        return self.answers_pattern or f"{self.name}_*.json"


BENCHMARKS: dict[str, Benchmark] = {
    b.name: b
    for b in [
        Benchmark(
            name="bl_tiny",
            path="datasets/bl_tiny",
            language="en",
            docs=102,
            questions=12,
            in_repo=True,
            source="The Betweenlands mod wiki (custom corpus), tiny slice",
            notes="Smoke-test dataset. The full indexing and inference cycle "
                  "takes about 20 minutes on one GPU. Evaluation uses "
                  "a checklist instead of an LLM judge.",
        ),
        Benchmark(
            name="bl_medium",
            path="datasets/bl_medium",
            language="en",
            docs=265,
            questions=38,
            in_repo=True,
            source="The Betweenlands mod wiki (custom corpus), medium slice",
        ),
        Benchmark(
            name="bl",
            path="datasets/bl",
            language="en",
            docs=752,
            questions=138,
            in_repo=True,
            source="The Betweenlands mod wiki (custom corpus), full",
            notes="Prepared with the notebooks in notebooks/.",
        ),
    ]
}


def get_benchmark(name: str) -> Benchmark:
    try:
        return BENCHMARKS[name]
    except KeyError:
        known = ", ".join(sorted(BENCHMARKS))
        raise KeyError(f"Unknown benchmark {name!r}. Known: {known}") from None


def _main() -> None:
    """Print the registry as a Markdown table."""
    header = (
        "| Benchmark | Language | Documents | Questions | "
        "In repository | Source |"
    )
    print(header)
    print("|---|---|---|---|---|---|")
    for b in BENCHMARKS.values():
        docs = str(b.docs) if b.in_repo else "—"
        questions = str(b.questions) if b.in_repo else "—"
        print(
            f"| `{b.name}` | {b.language} | {docs} | {questions} | "
            f"{'yes' if b.in_repo else 'manual'} | {b.source} |"
        )


if __name__ == "__main__":
    _main()
