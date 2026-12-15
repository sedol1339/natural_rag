"""Registry of supported benchmarks.

Single source of truth for "which benchmarks exist, where their data lives,
and which flags they need". Used by:

* ``python -m natural_rag.benchmarks`` — prints the registry as a table;
* run scripts — dataset names map to ``datasets/<name>`` paths and answer
  file patterns.

Datasets flagged ``in_repo=False`` require manual installation at their
registered paths. See the ``source`` and ``notes`` fields for each dataset.
Each dataset is a directory of YAML files.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from natural_rag.dataset import load_agent_description


DATASET_ROOT = Path(__file__).resolve().parents[1] / "datasets"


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
    agent_description: str | None = None


    def default_answers_pattern(self) -> str:
        return self.answers_pattern or f"{self.name}_*.json"


BENCHMARKS: dict[str, Benchmark] = {
    b.name: b
    for b in [
        Benchmark(
            name="bl_tiny",
            path="datasets/bl_tiny",
            language="en",
            docs=9,
            questions=12,
            in_repo=True,
            source="The Betweenlands mod wiki (custom corpus), tiny slice",
            agent_description=load_agent_description(DATASET_ROOT / "bl_tiny"),
            notes="Набор для smoke-теста: полный цикл индексация+ответы "
                  "занимает ~20 минут на одном GPU. Используется "
                  "чек-лист-оценка, не LLM-судья.",
        ),
        Benchmark(
            name="bl_medium",
            path="datasets/bl_medium",
            language="en",
            docs=114,
            questions=38,
            in_repo=True,
            source="The Betweenlands mod wiki (custom corpus), medium slice",
            agent_description=load_agent_description(DATASET_ROOT / "bl_medium"),
        ),
        Benchmark(
            name="bl",
            path="datasets/bl",
            language="en",
            docs=752,
            questions=109,
            in_repo=True,
            source="The Betweenlands mod wiki (custom corpus), full",
            agent_description=load_agent_description(DATASET_ROOT / "bl"),
            notes="Загрузчик читает только questions.yaml (109 вопросов); "
                  "questions2.yaml — доп. набор для ручных прогонов. "
                  "Готовится ноутбуками из notebooks/.",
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
        "| Бенчмарк | Язык | Документов | Вопросов | "
        "В репо | Источник |"
    )
    print(header)
    print("|---|---|---|---|---|---|")
    for b in BENCHMARKS.values():
        docs = str(b.docs) if b.in_repo else "—"
        questions = str(b.questions) if b.in_repo else "—"
        print(
            f"| `{b.name}` | {b.language} | {docs} | {questions} | "
            f"{'да' if b.in_repo else 'вручную'} | {b.source} |"
        )


if __name__ == "__main__":
    _main()
