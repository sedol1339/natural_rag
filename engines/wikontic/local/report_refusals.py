"""Split GraphRAG-Bench metrics by whether Wikontic answered or refused.

Wikontic's ``qa`` prompt tells the model to return ``None`` when the retrieved
triplets do not contain an answer. Those refusals score a flat zero on ROUGE
and coverage. Reporting only the pooled average hides whether a low number
means "answers badly" or "often declines to answer".

    python engines/wikontic/local/report_refusals.py \
        --output-dir generated/<RUN_ID>__gpt-4o-mini \
        --dataset-path <dataset> --index-model gpt-oss-20b
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from natural_rag_evals.run_layout import resolve_run_dirs  # noqa: E402

METRIC_ORDER = ["rouge_score", "answer_correctness", "coverage_score", "faithfulness"]
TYPE_ORDER = ["Fact Retrieval", "Complex Reasoning",
              "Contextual Summarize", "Creative Generation"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--index-model", default=None)
    parser.add_argument("--out", type=Path, default=None,
                        help="Default: RESULTS_<dataset>_REFUSALS.md in the repo root.")
    return parser.parse_args()


def mean(values: list) -> float | None:
    clean = [v for v in values if isinstance(v, (int, float)) and not math.isnan(v)]
    return statistics.mean(clean) if clean else None


def fmt(value) -> str:
    return f"{value:.3f}" if isinstance(value, float) else "—"


def sort_types(names) -> list:
    return sorted(names, key=lambda t: (TYPE_ORDER.index(t) if t in TYPE_ORDER else 99, t))


def main() -> int:
    args = parse_args()
    _, _, base = resolve_run_dirs(
        args.output_dir, args.dataset_path, args.index_model
    )
    dataset_name = base.parent.name if args.index_model else base.name
    generation_path = base / "generation_results.json"
    if not generation_path.exists():
        raise SystemExit(f"No generation_results.json in {base}")
    generation = json.loads(generation_path.read_text(encoding="utf-8"))

    present = [m for m in METRIC_ORDER
               if any(m in (r.get("average_scores") or r) for r in generation.values())]
    lines: list[str] = []
    add = lines.append
    add(f"# GraphRAG-Bench — {dataset_name}")
    add("")
    add("## Отказы")
    add("")
    add("Wikontic возвращает `None`, когда в извлечённых триплетах ответа нет. "
        "Такие случаи дают ноль по ROUGE и coverage, поэтому общее среднее "
        "смешивает «отвечает плохо» и «часто не отвечает».")
    add("")
    add("| Тип вопроса | метрика | все | ответившие | отказы | отказов |")
    add("|---|---|---:|---:|---:|---:|")
    for qtype in sort_types(generation):
        detailed = generation[qtype].get("detailed") or []
        if not detailed:
            continue
        answered = [x for x in detailed if str(x.get("generated_answer", "")).strip() != "None"]
        refused = [x for x in detailed if str(x.get("generated_answer", "")).strip() == "None"]
        for metric in present:
            if metric not in (detailed[0].get("metrics") or {}):
                continue
            pick = lambda rows: mean([r["metrics"].get(metric) for r in rows])
            add(f"| {qtype} | {metric} | {fmt(pick(detailed))} | "
                f"{fmt(pick(answered))} | {fmt(pick(refused))} | {len(refused)} |")
    add("")

    out_path = args.out or (REPO_ROOT / f"RESULTS_{dataset_name}_REFUSALS.md")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
