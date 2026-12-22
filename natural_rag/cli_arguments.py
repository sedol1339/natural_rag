"""Dataset and artifact arguments shared by the evaluation commands."""

import argparse
from pathlib import Path


def benchmark_path(name: str) -> Path:
    from natural_rag.datasets.benchmarks import get_benchmark

    try:
        return Path(get_benchmark(name).path)
    except KeyError as exc:
        raise argparse.ArgumentTypeError(exc.args[0]) from exc


def add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    dataset = parser.add_mutually_exclusive_group(required=True)
    dataset.add_argument("--dataset", dest="dataset_path", type=benchmark_path,
                         metavar="NAME", help="Name from natural_rag.datasets.benchmarks")
    dataset.add_argument("--dataset-path", type=Path, help="Path to a dataset directory")
    parser.add_argument("--no-agent-description", dest="include_agent_description", action="store_false",
                        help="Skip loading the dataset's agent_description.txt")


def add_answers_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--answers-dir", "--answers", type=Path, required=True,
                        help="Directory with numbered answer files")
