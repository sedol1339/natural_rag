import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from natural_rag_evals.dashboard.timings import inference_timing
from natural_rag_evals.load_results import SavedAnswer
from natural_rag_evals.serve_models import vllm_timing
from natural_rag_evals.serve_models.client import logged_first_token
from natural_rag_evals.serve_models.recorder import write_record


class FirstTokenTest(unittest.TestCase):
    def test_engine_clock_to_question_latency(self):
        build = vllm_timing.with_first_token(lambda stats, count: SimpleNamespace())
        with patch.object(vllm_timing, "time", time=lambda: 100, monotonic=lambda: 25):
            metrics = build(SimpleNamespace(first_token_ts=22.5), 10)
            self.assertFalse(hasattr(build(None, 1), "first_token_at"))
            self.assertFalse(hasattr(build(SimpleNamespace(first_token_ts=0), 0), "first_token_at"))
        answer = SavedAnswer(
            answer="text", started_at="1970-01-01T00:01:35+00:00",
            first_token_at=metrics.first_token_at, answer_ready_at="1970-01-01T00:01:41+00:00",
            finished_at="1970-01-01T00:01:42+00:00",
        )
        timing = inference_timing(answer)
        self.assertEqual(timing.first_token_offset_ms, 2500)
        self.assertEqual(timing.answer_ready_offset_ms, 6000)
        self.assertEqual(timing.duration_ms, 7000)
        answer.first_token_at = answer.finished_at
        self.assertIsNone(inference_timing(answer).first_token_offset_ms)

    @patch("natural_rag_evals.serve_models.client.set_directory")
    def test_only_unique_final_message(self, drain):
        with TemporaryDirectory() as root, patch.dict(os.environ, LLM_PROXY_URL="proxy", LLM_PROXY_ROOT=root):
            directory = Path(root) / "infer/4/raw"
            for i, text in enumerate(["plan", "answer", "answer"]):
                body = dict(choices=[dict(message=dict(content=text))], metrics=dict(first_token_at=str(i)))
                write_record(directory, dict(sequence=i, request_id="test", backend="local",
                                              response=dict(status=200, body=body)))
                self.assertEqual(logged_first_token(4, "answer"), "1" if i == 1 else None)
            drain.assert_called_with(None)
