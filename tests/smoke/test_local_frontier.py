import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from natural_rag.datasets.data import RAGAnswerAndEvalsWithTrimmedAnswer as Trimmed
from natural_rag.datasets.dataset import RAGDataset
from natural_rag.judge_presets import DEFAULT_JUDGE
from runs.analysis.local_frontier import Run, collect_runs, compare, frontier, read_run


STARTED = "2026-01-01T00:00:00+00:00"
READY = "2026-01-01T00:00:01+00:00"
FINISHED = "2026-01-01T00:00:02+00:00"
RULES = {"rubrics": {
    "fact": {"score": 3, "rubric": "Has fact"},
    "error": {"score": -2, "rubric": "Has error"},
}}


def archive(path, **record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(record, stream)


def verdict(answer, *, penalty=False):
    return {"answer": answer, "rubric_evals": {"rubrics": {
        key: {"decision": decision, "confidence": "high", "reasoning": "Evidence"}
        for key, decision in (("fact", True), ("error", penalty))
    }}}


class LocalFrontierTest(unittest.TestCase):
    def test_completed_run_uses_rubric_questions_and_last_uncached_request(self):
        dataset = RAGDataset(
            questions=[{"text": str(i), "eval_rules": RULES} for i in range(10)] + [{"text": "No rubric"}],
            eval_class_name=Trimmed.__name__,
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "Qwen 4 35B/dense"
            evals = path / "evals" / DEFAULT_JUDGE
            evals.mkdir(parents=True)
            (evals / ".done").touch()
            answers = path / "answers"
            answers.mkdir()
            (answers / ".done").touch()
            for i in range(11):
                answer = "x" * (Trimmed.TRIM_ANSWER_SYMBOLS + 1) if i == 3 else "Current answer"
                (answers / f"{i}.json").write_text(json.dumps({
                    "answer": answer, "started_at": STARTED, "answer_ready_at": READY, "finished_at": FINISHED,
                    "first_token_at": "2026-01-01T00:00:00.010+00:00",
                }))
                eval_answer = "Earlier answer" if i == 2 else answer
                if i == 3:
                    eval_answer = answer[:Trimmed.TRIM_ANSWER_SYMBOLS] + Trimmed.TRIM_ANSWER_NOTE
                (evals / f"{i}.json").write_text(json.dumps(verdict(eval_answer, penalty=i == 0)))
                raw = path / "requests/infer" / str(i) / "raw"
                archive(raw / "9-earlier.json.gz", response={"body": {"metrics": {
                    "first_token_at": "2026-01-01T00:00:00.100+00:00",
                }}})
                archive(raw / "10-last.json.gz", backend="local", cache_hit=i == 1, response={"body": {"metrics": {
                    "first_token_at": "2026-01-01T00:00:00.500+00:00" if i != 10 else READY,
                }}})
            judge = path / "requests/evaluate" / DEFAULT_JUDGE / "0/raw"
            archive(judge / "1-paid.json.gz", response={"body": {"usage": {"cost": .002}}})
            archive(judge / "2-cached.json.gz", cache_hit=True, response={"body": {"usage": {"cost": .1}}})
            archive(judge / "3-unpriced.json.gz", response={"body": {"error": "No usage"}})
            existing_files = {p.relative_to(path) for p in path.rglob("*")}

            run = read_run(path, dataset, list(range(10)))

            self.assertTrue(run.eligible)
            self.assertEqual(len(run.ttft_seconds), 9)
            self.assertEqual(run.median_ttft, .5)
            self.assertAlmostEqual(run.mean_quality, (9 + 1 / 3) / 10)
            self.assertEqual(run.issues, {"proxy_cache_hit": [1], "evaluated_answer_mismatch": [2]})
            self.assertEqual(run.judge_cost.recorded_usd, .002)
            self.assertEqual(run.judge_cost.proxy_cache_hits, 1)
            self.assertEqual(run.judge_cost.unpriced_requests, 1)
            self.assertEqual(run.judge_cost.questions_without_archives, 9)
            self.assertEqual({p.relative_to(path) for p in path.rglob("*")}, existing_files)

            # A token after answer_ready_at is unavailable even before finished_at.
            raw = path / "requests/infer/0/raw"
            archive(raw / "11-outside.json.gz", response={"body": {"metrics": {
                "first_token_at": "2026-01-01T00:00:01.100+00:00",
            }}})
            self.assertIsNone(read_run(path, dataset, list(range(10))).median_ttft)

    def test_collection_filters_graph_and_remote_runs(self):
        dataset = RAGDataset(questions=[{"text": "Q", "eval_rules": RULES}])
        with TemporaryDirectory() as tmp:
            generated = Path(tmp)
            for name in ("dense", "lightrag hybrid", "dense 128"):
                path = generated / "bl" / "Qwen 4 35B" / name
                (path / "answers").mkdir(parents=True)
                (path / "answers/.done").touch()
                (path / "answers/0.json").write_text(json.dumps({"answer": "A", "started_at": STARTED}))
                archive(path / "requests/infer/0/raw/1.json.gz",
                        backend="openrouter" if name == "dense 128" else "local")

            with self.assertLogs(level="WARNING") as messages:
                runs = collect_runs("bl", dataset, generated, ["Qwen 4 35B"])
            self.assertEqual([run.name for run in runs], ["Qwen 4 35B/dense"])
            self.assertIsNone(runs[0].mean_quality)  # No completed default evaluation.
            self.assertIn("remote backend", messages.output[0])

    def test_frontier_and_bootstrap_use_paired_questions(self):
        def result(name, score, elapsed):
            return Run(name, 2, score, {0: score, 1: score}, {0: elapsed, 1: elapsed})

        baseline = result("baseline", .5, 1)
        candidate = result("candidate", .75, 2)
        tied = result("tied", .4, 1)
        dominated = result("dominated", .6, 3)
        self.assertEqual(frontier([tied, dominated, baseline, candidate]), [baseline, candidate])
        comparison = compare(candidate, baseline, 10, 7)
        self.assertEqual(comparison["mean_quality"], {"questions": 2, "delta": .25, "ci95": [.25, .25]})
        self.assertEqual(comparison["median_ttft_seconds"], {"questions": 2, "delta": 1, "ci95": [1, 1]})

        # Both medians qualify with a missing value, though their common sample is smaller.
        a = Run("a", 10, .5, ttft_seconds={i: 1 for i in range(9)})
        b = Run("b", 10, .5, ttft_seconds={i: 2 for i in range(1, 10)})
        a.quality = b.quality = {i: .5 for i in range(10)}
        self.assertEqual(compare(a, b, 10, 7)["median_ttft_seconds"]["questions"], 8)


if __name__ == "__main__":
    unittest.main()
