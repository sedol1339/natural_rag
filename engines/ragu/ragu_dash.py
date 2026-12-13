import argparse
import json
from pathlib import Path

import yaml

from natural_rag.dashboard import run_dashboard
from natural_rag.data import RAGAnswerAndEvals
from natural_rag.dataset import RAGDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Review checklist verdicts for a run.")
    parser.add_argument("--dataset-path", type=Path, default=Path("datasets/bl_medium"))
    parser.add_argument("--run-dir", type=Path, help="Directory containing eval_results.json.")
    args = parser.parse_args()
    dataset = RAGDataset.load_from_dir(args.dataset_path)
    run_dir = args.run_dir or Path(f"generated/ragu_{args.dataset_path.name}")
    report = run_dir / "eval_results.json"
    if report.is_file():
        rows = json.loads(report.read_text(encoding="utf-8"))["rows"]
        evals = {
            row["q_idx"]: RAGAnswerAndEvals(answer=row["answer"], evals={"checks": row["checks"]})
            for row in rows if "checks" in row
        }
    else:
        evals = {
            int(path.stem): RAGAnswerAndEvals.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
            for path in (run_dir / "evals").glob("*.yaml")
        }
    run_dashboard(dataset, {run_dir.name: evals})


if __name__ == "__main__":
    main()
