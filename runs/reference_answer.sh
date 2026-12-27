#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root: bash runs/reference_answer.sh None bl_medium
source runs/common.sh
MODEL_PRESET=${1:?Specify None for reference_answer}
if [[ $MODEL_PRESET != None ]]; then
  echo "reference_answer requires the None preset" >&2
  exit 1
fi
DATASET_NAME=${2:-${DATASET_NAME:-bl_medium}}
JUDGE_PRESET=${3:-}
CONFIG_NAME=reference_answer
unset USE_INDEX REPLACE_INDEX
OUTPUT_DIR=generated/$DATASET_NAME/$MODEL_PRESET/$CONFIG_NAME
ANSWERS_DIR=$OUTPUT_DIR/answers
EVAL_DIR=$OUTPUT_DIR/evals

python - "$DATASET_NAME" "$ANSWERS_DIR" "$EVAL_DIR" <<'PY'
import json
from pathlib import Path
import sys

from natural_rag.datasets.benchmarks import get_benchmark
from natural_rag.datasets.dataset import RAGDataset
from natural_rag.utils import atomic_write, lock_output

name, answers_path, eval_path = sys.argv[1:]
dataset = RAGDataset.load_from_dir(get_benchmark(name).path, load_texts=False)
answers_dir = Path(answers_path)
answers = {}
for i, question in enumerate(dataset.questions):
    # If there are multiple reference answers, use the first non-empty one.
    answer = next((ref for ref in question.reference_answers if ref.strip()), None)
    if answer is None:
        if question.eval_rules and question.eval_rules.rubrics:
            raise ValueError(f"Question {i} has rubrics but no reference answer")
        continue
    answers[i] = answer

answers_dir.mkdir(parents=True, exist_ok=True)
with lock_output(answers_dir / ".infer.lock"):
    (answers_dir / ".done").unlink(missing_ok=True)
    changed = any(
        not (answers_dir / f"{i}.json").is_file()
        or json.loads((answers_dir / f"{i}.json").read_bytes()).get("answer") != answer
        for i, answer in answers.items()
    )
    if changed:
        evals = Path(eval_path)
        (evals / ".done").unlink(missing_ok=True)
        for folder in evals.glob("*"):
            if folder.is_dir() and not folder.is_symlink():
                (folder / ".done").unlink(missing_ok=True)
    manifest = {"engine": "reference_answer", "source": "reference_answers"}
    atomic_write(answers_dir / "run.json", json.dumps(manifest, indent=2) + "\n")
    for i, answer in answers.items():
        atomic_write(answers_dir / f"{i}.json", json.dumps({"answer": answer}, ensure_ascii=False) + "\n")
    (answers_dir / ".done").touch()
print(f"Wrote {len(answers)} reference answers to {answers_dir}")
PY

source runs/serve_judge.sh
trap 'stop_models' EXIT
python -m natural_rag evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
