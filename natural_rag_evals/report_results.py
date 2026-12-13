"""Report the evaluation artifacts available for one benchmark run.

Reads the evaluation summary and counts saved answers.

    python natural_rag_evals/report_results.py \\
        --output-dir generated/<RUN_ID>__gpt-4o-mini \\
        --dataset-path <dataset> --index-model gpt-oss-20b
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import date
from pathlib import Path

from natural_rag_evals.run_layout import resolve_run_dirs

REPO_ROOT = Path(__file__).resolve().parent.parent

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dataset-path", type=Path, required=True)
    p.add_argument("--index-model", default=None)
    p.add_argument("--answer-model")
    p.add_argument("--judge-model")
    p.add_argument("--hop-depth", type=int)
    p.add_argument("--bundle", type=Path, default=None,
                   help="Bundle directory; its manifest.json supplies indexing "
                        "facts that belong next to the scores (empty_docs, mode).")
    p.add_argument("--note", action="append", default=[],
                   help="Caveat to list under 'Оговорки'. Repeatable.")
    p.add_argument("--out", type=Path, default=None,
                   help="Default: RESULTS_<dataset>.md in the repo root.")
    return p.parse_args()


def load(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def is_score(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def fmt(value) -> str:
    return f"{value:.3f}" if is_score(value) else "—"


def main() -> int:
    args = parse_args()
    _, answers_dir, base = resolve_run_dirs(
        args.output_dir, args.dataset_path, args.index_model
    )
    dataset_name = base.parent.name if args.index_model else base.name

    # judge_answers.py wraps its numbers in {"summary": ..., "rows": [...]}.
    evaluation = load(base / "eval_results.json")
    summary = evaluation.get("summary", evaluation)
    answer_count = sum(path.stem.isdecimal() and path.is_file()
                       for path in answers_dir.glob("*.txt"))
    if not (summary or answer_count):
        raise SystemExit(f"No evaluation results or saved answers in {base}")

    lines: list[str] = []
    add = lines.append
    add(f"# Результаты — {dataset_name}")
    add("")
    labels = [
        f"{label} **{value}**"
        for label, value in (("Индексация", args.index_model), ("Ответы", args.answer_model),
                             ("Судья", args.judge_model), ("Глубина поиска", args.hop_depth))
        if value is not None
    ]
    if labels:
        add(" · ".join(labels))
    if answers_dir.is_dir():
        add(f"Сохранено ответов **{answer_count}**.")
    add(f"Собрано {date.today().isoformat()} из `{base}`.")
    add("")

    if summary:
        add("## Оценка LLM-судьёй")
        add("")
        add("| Группа | По рубрикам | Средняя доля баллов | По эталону | Доля верных |")
        add("|---|---:|---:|---:|---:|")
        groups = summary.get("by_group", {})
        for label, scores in [*sorted(groups.items()), ("**всего**", summary)]:
            add(f"| {label} | {scores.get('n_rubric', '—')} | {fmt(scores.get('rubric_score_ratio'))} "
                f"| {scores.get('n_reference', '—')} | {fmt(scores.get('judge_accuracy'))} |")
        for key, label in (("n_unscorable", "Без рубрик и эталона"),
                           ("n_missing", "Без файла ответа"), ("n_failed", "Ошибок судьи")):
            if key in summary:
                add("")
                add(f"{label} **{summary[key]}**.")
        add("")

    # ── caveats ───────────────────────────────────────────────────
    notes = list(args.note)
    if args.bundle:
        manifest = load(args.bundle / "manifest.json")
        if manifest.get("empty_docs"):
            notes.append(
                f"Манифест учитывает {manifest['empty_docs']} документов без записей в индексе "
                f"(`empty_docs`)."
            )
        index_facts = [
            f"{label} `{manifest[key]}`"
            for key, label in (("mode", "режим"), ("scope", "scope"),
                               ("n_docs", "документов"), ("llm_calls", "вызовов LLM"))
            if manifest.get(key) is not None
        ]
        if is_score(manifest.get("wall_seconds")):
            index_facts.append(f"{manifest['wall_seconds'] / 3600:.1f} ч индексации")
        if index_facts:
            notes.append(f"Индексация по манифесту · {', '.join(index_facts)}.")
    if notes:
        add("## Оговорки")
        add("")
        for note in notes:
            add(f"- {note}")
        add("")

    out_path = args.out or (REPO_ROOT / f"RESULTS_{dataset_name}.md")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
