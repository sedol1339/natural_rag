"""Score MuSiQue-Ans route decisions against paired Dense Docs and Agent G answers."""

import argparse
from collections import Counter
import json
from pathlib import Path

from natural_rag.datasets.benchmarks import get_benchmark
from natural_rag.load_results import load_answer
from prepare_dataset.bl_router import load_routes, routing_quality
from prepare_dataset.musique_ans import HOPS, NAME, PER_HOP, answer_scores, require_matching_answers


def score(dataset_path: Path, route_answers: Path, dense_answers: Path, agent_answers: Path) -> dict:
    dataset = require_matching_answers(dataset_path, route_answers, dense_answers, agent_answers)
    ids = [question.metadata["musique_id"] for question in dataset.questions]
    hop_counts = Counter(question.metadata["hops"] for question in dataset.questions)
    if hop_counts != {hop: PER_HOP for hop in HOPS} or len(set(ids)) != len(ids):
        raise ValueError("Expected the fixed 90-question MuSiQue-Ans slice")
    indexed_routes, collection = load_routes(route_answers, len(ids))
    routes = {qid: indexed_routes[index] for index, qid in enumerate(ids)}

    controls = []
    for directory in (dense_answers, agent_answers):
        em, f1 = {}, {}
        for index, (qid, question) in enumerate(zip(ids, dataset.questions, strict=True)):
            saved = load_answer(directory, index)
            if saved is None or saved.is_failed_answer:
                raise ValueError(f"Missing or failed control answer for {qid} in {directory}")
            if isinstance(saved.extra, dict) and "route" in saved.extra:
                raise ValueError(f"Found a routing decision in the answer control for {qid} in {directory}")
            em[qid], f1[qid] = answer_scores(saved.answer, question.reference_answers)
        controls.append((em, f1))

    dense, agent = controls
    return {
        **collection,
        "quality": {metric: routing_quality(sorted(ids), routes, dense[i], agent[i])
                    for i, metric in enumerate(("answer_em", "answer_f1"))},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route_answers", type=Path)
    parser.add_argument("dense_answers", type=Path)
    parser.add_argument("agent_answers", type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=Path(get_benchmark(NAME).path))
    args = parser.parse_args()
    print(json.dumps(score(args.dataset_dir, args.route_answers, args.dense_answers, args.agent_answers), indent=2))


if __name__ == "__main__":
    main()
