"""Score BL routing decisions using paired saved Haiku 5.5 rubric verdicts."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from random import Random
from statistics import mean, median, quantiles

from natural_rag.dashboard.scores import calculate_score
from natural_rag.datasets.dataset import RAGDataset
from natural_rag.load_results import load_answer, load_eval_results
from natural_rag.rest_api_rag.protocol import fingerprint


DENSE = "DENSE_DOCS"
AGENT = "AGENT_G"
JUDGE = "haiku_5_5"
BL = Path("datasets/bl")
CONTROLS = Path("generated/bl/Qwen 4 35B")


def require_matched_run(answers: Path, questions: list[dict]) -> None:
    if not (answers / ".done").is_file():
        raise ValueError(f"Incomplete answer archive {answers}")
    manifest = json.loads((answers / "run.json").read_bytes())
    expected = fingerprint({"corpus_fingerprint": manifest["corpus_fingerprint"], "questions": questions})
    if manifest["dataset_fingerprint"] != expected:
        raise ValueError(f"Question order or annotations differ in {answers}")
    if (manifest.get("question_indices") is not None
            or (manifest.get("limit_questions") is not None and manifest["limit_questions"] < len(questions))):
        raise ValueError(f"Expected a full-BL run in {answers}")


def routing_quality(ids, routes, dense, agent):
    actual = mean(agent[i] if routes[i] == AGENT else dense[i] for i in ids)
    n_agent = sum(routes[i] == AGENT for i in ids)
    dense_mean, agent_mean = mean(dense.values()), mean(agent.values())
    expected_random = dense_mean + n_agent / len(ids) * (agent_mean - dense_mean)
    # Hold the exact Agent G count fixed on the paired scored questions.
    rng = Random(0)
    deltas = {i: agent[i] - dense[i] for i in ids}
    random_scores = [dense_mean + sum(deltas[i] for i in rng.sample(ids, n_agent)) / len(ids)
                     for _ in range(10_000)]
    percentiles = quantiles(random_scores, n=40, method="inclusive")
    return {
        "questions": len(ids),
        "agent_g_count": n_agent,
        "router": actual,
        "always_dense_docs": dense_mean,
        "always_agent_g": agent_mean,
        "quality_by_route": {arm: mean(values) if values else None for arm, values in (
            (DENSE, [dense[i] for i in ids if routes[i] == DENSE]),
            (AGENT, [agent[i] for i in ids if routes[i] == AGENT]),
        )},
        "matched_random": {"seed": 0, "draws": len(random_scores), "expected": expected_random,
                           "p025": percentiles[0], "p975": percentiles[-1]},
        "lift_over_matched_random": actual - expected_random,
    }


def load_routes(route_answers: Path, question_count: int) -> tuple[dict[int, str], dict]:
    routes, timings = {}, []
    fallbacks = Counter({"empty": 0, "invalid": 0, "timeout": 0})
    for i in range(question_count):
        saved = load_answer(route_answers, i)
        if saved is None or saved.answer or not isinstance(saved.extra, dict):
            raise ValueError(f"Missing decision-only record for question {i}")
        extra = saved.extra
        route, fallback = extra.get("route"), extra.get("route_fallback")
        if ("route_fallback" not in extra or route not in (DENSE, AGENT)
                or (fallback is not None and (fallback not in ("empty", "invalid", "timeout") or route != DENSE))):
            raise ValueError(f"Invalid decision record for question {i}")
        routes[i] = route
        if fallback is not None:
            fallbacks[fallback] += 1
        if saved.started_at and saved.finished_at:
            duration = datetime.fromisoformat(saved.finished_at) - datetime.fromisoformat(saved.started_at)
            if duration.total_seconds() < 0:
                raise ValueError(f"Negative route duration for question {i}")
            timings.append(duration.total_seconds())

    return routes, {
        "collection": {"questions": len(routes), "agent_g_count": sum(route == AGENT for route in routes.values()),
                       "fallbacks": dict(fallbacks)},
        "route_request_wall_seconds": {"questions": len(timings), "p50": median(timings) if timings else None,
                                       "p90": quantiles(timings, n=10, method="inclusive")[-1]
                                       if len(timings) > 1 else next(iter(timings), None)},
    }


def score(route_answers: Path, controls: Path = CONTROLS) -> dict:
    dataset = RAGDataset.load_from_dir(BL, load_texts=False)
    questions = [question.model_dump(mode="json") for question in dataset.questions]
    require_matched_run(route_answers, questions)
    routes, collection = load_routes(route_answers, len(questions))

    scored = {}
    for label, config in ((DENSE, "dense 128 thinking top20 merged docs"), (AGENT, "agentG thinking")):
        run = controls / config
        require_matched_run(run / "answers", questions)
        evals = run / "evals" / JUDGE
        if not (evals / ".done").is_file():
            raise ValueError(f"Incomplete judge archive {evals}")
        evaluations = load_eval_results(evals, run / "answers", dataset)
        scored[label] = {}
        for i, evaluation in evaluations.items():
            result = calculate_score(dataset.questions[i].eval_rules, evaluation.rubric_evals)
            if result.maximum <= 0:
                raise ValueError(f"Question {i} has no positive rubric points")
            scored[label][i] = result.actual / result.maximum
    dense, agent = scored[DENSE], scored[AGENT]
    if not dense or dense.keys() != agent.keys():
        raise ValueError("The archived controls must have identical rubric question coverage")

    return {
        "judge": JUDGE,
        **collection,
        "quality": routing_quality(sorted(dense), routes, dense, agent),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route_answers", type=Path, help="Qwen 3.5 4B router answers directory")
    parser.add_argument("--controls", type=Path, default=CONTROLS, help="Directory holding the two archived runs")
    args = parser.parse_args()
    print(json.dumps(score(args.route_answers, args.controls), indent=2))


if __name__ == "__main__":
    main()
