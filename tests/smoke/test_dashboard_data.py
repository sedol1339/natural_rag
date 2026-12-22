import gzip
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from natural_rag.data import LLMJudgeEvalRubrics, RAGAnswerAndEvals
from natural_rag.dataset import RAGDataset
from natural_rag_evals.dashboard.discovery import discover, scan
from natural_rag_evals.dashboard.api import answer_card, timing_summary
from natural_rag_evals.dashboard.scores import Score, mean_score
from natural_rag_evals.dashboard.timings import elapsed_ms
from natural_rag_evals.load_results import load_eval_results


class DashboardDataTest(unittest.TestCase):
    def test_independent_stages_and_sparse_questions(self):
        rules = LLMJudgeEvalRubrics.model_validate({"rubrics": {
            "fact": {"score": 3, "rubric": "Has fact"},
            "error": {"score": -2, "rubric": "Has error"},
        }})
        dataset = SimpleNamespace(
            questions=[SimpleNamespace(eval_rules=rules)] * 4, eval_class=RAGAnswerAndEvals,
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            generated = root / "generated"
            for name in ("selected/index_only", "selected/full", "other/ignored"):
                run = generated / name
                (run / "index").mkdir(parents=True)
                (run / "index/.done").touch()
            index_only = generated / "selected/index_only"
            (index_only / "answers").mkdir()
            (index_only / "answers/0.json").write_text("unfinished")
            run = generated / "selected/full"
            (run / "index/.done").unlink()
            for stage in ("answers", "evals"):
                (run / stage).mkdir()
                (run / stage / ".done").touch()
            timing = dict(started_at="2026-01-01T00:00:00+00:00", finished_at="2026-01-01T00:00:01+00:00")
            (run / "index_timing.json").write_text(json.dumps(dict(timing, status="error")))
            for i in (0, 2, 3):
                answer = dict(
                    timing, answer="text", first_token_at="2026-01-01T00:00:00.250+00:00",
                )
                if i == 2:
                    answer["answer_ready_at"] = "2026-01-01T00:00:00.750+00:00"
                (run / f"answers/{i}.json").write_text(json.dumps(answer))
            for i in (2, 3):
                verdict = {"rubrics": {
                    key: dict(decision=key == "error" and i == 3, confidence="high", reasoning="test")
                    for key in rules.rubrics
                }}
                (run / f"evals/{i}.json").write_text(json.dumps(verdict))
            with self.assertRaises(FileNotFoundError):
                load_eval_results(run / "evals", run / "answers", dataset)
            with patch.object(RAGDataset, "load_from_dir", return_value=dataset) as load:
                results = discover("selected", dataset_root=root, generated=generated)
                load.assert_called_once_with(root / "selected", load_texts=False)

            mixed_dataset = SimpleNamespace(questions=[
                SimpleNamespace(eval_rules=None), SimpleNamespace(eval_rules=LLMJudgeEvalRubrics(rubrics={})),
                *dataset.questions[2:],
            ])
            with_rubrics = scan("selected", mixed_dataset, generated)
            self.assertEqual(with_rubrics.rubric_questions, [2, 3])
            self.assertEqual(with_rubrics.runs["full"].mean, 0)
            answer_timing = answer_card(results, results.runs["full"], 0)["timing"]
            raw = run / "requests/infer/2/raw"
            raw.mkdir(parents=True)
            for seq, ms in [(9, 100), (10, 600)]:
                metrics = {"first_token_at": f"2026-01-01T00:00:00.{ms}+00:00"}
                with gzip.open(raw / f"{seq}-id.json.gz", "wt") as stream:
                    json.dump({"response": {"body": {"metrics": metrics, "usage": {
                        "prompt_tokens": seq * 100, "completion_tokens": 0,
                    }}}}, stream)
            measured_card = answer_card(results, results.runs["full"], 2)
            measured_timing = measured_card["timing"]
            self.assertEqual(measured_card["usage"], {"input_tokens": 1000, "output_tokens": 0})
            # A cache from the previous dashboard version must recover the usage counts.
            cache_path = run / "infer_ttft.json"
            cache = json.loads(cache_path.read_bytes())
            cache["2"].pop("input_tokens")
            cache["2"].pop("output_tokens")
            cache_path.write_text(json.dumps(cache))
            self.assertEqual(answer_card(results, results.runs["full"], 2)["usage"], measured_card["usage"])
            with patch("natural_rag_evals.dashboard.ttft_calculation.read_record",
                       side_effect=AssertionError("cache miss")):
                self.assertEqual(answer_card(results, results.runs["full"], 2), measured_card)
                self.assertEqual(timing_summary(results), {"runs": {"full": {0: None, 2: 600, 3: None}}})
            with patch("natural_rag_evals.dashboard.api.load_answer", side_effect=AssertionError), \
                 patch("natural_rag_evals.dashboard.ttft_calculation.archives", side_effect=AssertionError), \
                 patch("natural_rag_evals.dashboard.ttft_calculation.atomic_write", side_effect=AssertionError):
                self.assertEqual(timing_summary(results), {"runs": {"full": {0: None, 2: 600, 3: None}}})
            cache = json.loads(cache_path.read_bytes())
            del cache["2"]
            cache_path.write_text(json.dumps(cache))
            self.assertEqual(timing_summary(results)["runs"]["full"][2], 600)
            with gzip.open(raw / "11-id.json.gz", "wt") as stream:
                json.dump({"response": {"body": {}}}, stream)
            marker = run / "answers/.done"
            stamp = marker.stat().st_mtime_ns + 10**9
            os.utime(marker, ns=(stamp, stamp))
            self.assertEqual(timing_summary(results)["runs"]["full"][2], None)
            updated_card = answer_card(results, results.runs["full"], 2)
            self.assertIsNone(updated_card["timing"]["first_token_offset_ms"])
            self.assertEqual(updated_card["usage"], {"input_tokens": None, "output_tokens": None})
            (raw / "11-id.json.gz").unlink()
            self.assertEqual(answer_card(results, results.runs["full"], 2), measured_card)
            self.assertEqual(timing_summary(results)["runs"]["full"][2], 600)
            marker.unlink()
            self.assertEqual(timing_summary(results)["runs"]["full"], {})
        self.assertEqual(list(results.runs), ["full", "index_only"])
        self.assertEqual(results.question_indices, [0, 2, 3])
        partial = results.runs["index_only"]
        self.assertTrue(partial.index_done)
        self.assertFalse(partial.answers_done or partial.evals_done)
        self.assertEqual(partial.answers, set())
        self.assertIsNone(partial.mean)
        self.assertIsNone(partial.index_timing.duration_ms)
        full = results.runs["full"]
        self.assertFalse(full.index_done)
        self.assertTrue(full.answers_done and full.evals_done)
        self.assertEqual(full.index_timing.status, "error")
        self.assertEqual(full.index_timing.duration_ms, 1000)
        self.assertEqual(answer_timing["duration_ms"], 1000)
        self.assertIsNone(answer_timing["answer_ready_offset_ms"])
        self.assertIsNone(answer_timing["first_token_offset_ms"])
        self.assertEqual(measured_timing["answer_ready_offset_ms"], 750)
        self.assertEqual(measured_timing["first_token_offset_ms"], 600)
        self.assertEqual(full.scores, {2: Score(0, 3), 3: Score(0, 3)})
        self.assertIsNone(full.mean)

    def test_mean_of_fractions(self):
        self.assertEqual(mean_score([Score(1, 1), Score(0, 4)], 2), 0.5)
        self.assertIsNone(mean_score([Score(1, 1), Score(0, 0)], 2))

    def test_unavailable_measurements(self):
        start = "2026-01-01T00:00:00+00:00"
        for end in (None, "bad", "2026-01-01", "2025-12-31T23:59:59+00:00"):
            self.assertIsNone(elapsed_ms(start, end))
        self.assertEqual(elapsed_ms(start, start), 0)

    def test_dataset_name_cannot_be_a_path(self):
        for name in ("", "..", "../other", "/other", "other/config"):
            with self.assertRaises(ValueError):
                discover(name)
