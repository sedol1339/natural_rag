import gzip
import json
import unittest
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

from natural_rag.data import Question, RAGAnswerAndEvalsWithTrimmedAnswer
from natural_rag.dataset import RAGDataset
from natural_rag_evals.dashboard.discovery import discover
from natural_rag_evals.dashboard.export import build
from natural_rag_evals.dashboard.server import create_server


class DashboardExportTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "site"
        self.run = self.root / "generated/example/config"
        for stage in ("index", "answers", "evals"):
            (self.run / stage).mkdir(parents=True)
            (self.run / stage / ".done").touch()
        self.dataset = RAGDataset(
            eval_class_name=RAGAnswerAndEvalsWithTrimmedAnswer.__name__,
            questions=[Question.model_validate({
                "text": "Question", "metadata": {"comment": "Test"},
                "eval_rules": {"rubrics": {"id": {
                    "score": 1, "rubric": "Fact", "metadata": {"comment": "Note", "private": "SECRET"},
                }}},
            })],
        )
        self.prefix = "я" * self.dataset.eval_class.TRIM_ANSWER_SYMBOLS
        (self.run / "answers/0.json").write_text(json.dumps({
            "answer": self.prefix + " tail", "extra": {"context": "SECRET"},
        }))
        self.verdict = {
            "answer": self.prefix + self.dataset.eval_class.TRIM_ANSWER_NOTE, "prompt": "Prompt",
            "rubric_evals": {"rubrics": {"id": {
                "decision": False, "reasoning": "Reason", "confidence": "high",
            }}},
        }
        (self.run / "evals/0.json").write_text(json.dumps(self.verdict))

    def snapshot(self):
        with patch.object(RAGDataset, "load_from_dir", return_value=self.dataset):
            results = discover("example", generated=self.root / "generated")
        build(results, self.out)
        return json.loads((self.out / "summary.json").read_text())

    def test_only_selected_public_fields_and_logs(self):
        for file in ("index/db", "work/debug", "requests/infer/0/raw/1.json.gz",
                     "../../other/broken/answers/0.json"):
            path = self.run / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("SECRET")
        (self.root / "generated/other/broken/answers/.done").touch()
        (self.run / "index.log").write_text("Authorization: Bearer SECRET\nOK")
        (self.run / "answers/0").mkdir()
        (self.run / "answers/0/infer.log").symlink_to(self.run / "work/debug")
        summary = self.snapshot()
        self.assertEqual(summary["questions"], [0])
        run, = summary["runs"]
        self.assertEqual(run["config"], "config")
        self.assertTrue(run["index"]["has_log"])
        cell = run["cells"]["0"]
        self.assertFalse(cell["has_log"])
        self.assertEqual(cell["inference"], 1)
        self.assertEqual(cell["score"], {"actual": 0, "maximum": 1})
        data = self.out / summary["build"]
        question = json.loads((data / "questions/0.json").read_text())
        self.assertEqual(question["rules"]["id"]["comment"], "Note")
        self.assertEqual(self.dataset.questions[0].metadata, {"comment": "Test"})
        card = json.loads((data / "runs/0/0.json").read_text())
        self.assertEqual(card["answer"], self.prefix)
        self.assertEqual(card["unevaluated_tail"], " tail")
        self.assertEqual(card["verdicts"]["id"]["reasoning"], "Reason")
        for path in self.out.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"SECRET", path.read_bytes())

    def test_rebuild_and_mismatch(self):
        old = self.snapshot()["build"]
        self.verdict["answer"] = "x" + self.verdict["answer"][1:]
        (self.run / "evals/0.json").write_text(json.dumps(self.verdict))
        new = self.snapshot()["build"]
        self.assertNotEqual(old, new)
        self.assertFalse((self.out / old).exists())
        card = json.loads((self.out / new / "runs/0/0.json").read_text())
        self.assertEqual(card["answer"], self.prefix + " tail")
        self.assertIsNone(card["unevaluated_tail"])
        unrelated = self.out / "notes"
        unrelated.write_text("keep")
        with self.assertRaises(ValueError):
            self.snapshot()
        self.assertEqual(unrelated.read_text(), "keep")

    def test_http(self):
        version = self.snapshot()["build"]
        with create_server(self.out, 0) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                assets = list((self.out / "assets").iterdir())
                self.assertEqual({asset.suffix for asset in assets}, {".css", ".js"})
                for asset in assets:
                    self.assertIn(asset.name, (self.out / "index.html").read_text())
                    client.request("GET", "/assets/" + asset.name)
                    self.assertEqual(client.getresponse().read(), asset.read_bytes())
                for path, status in [("/", 200), ("/summary.json", 200), ("/%2e%2e/private", 404),
                                     ("/.natural-rag-dashboard", 404), (f"/{version}/runs/", 404)]:
                    client.request("GET", path)
                    response = client.getresponse()
                    self.assertEqual(response.status, status)
                    response.read()
                client.request("GET", f"/{version}/runs/0/0.json", headers={"Accept-Encoding": "gzip"})
                response = client.getresponse()
                self.assertEqual(response.getheader("Content-Encoding"), "gzip")
                self.assertIn("immutable", response.getheader("Cache-Control"))
                self.assertEqual(json.loads(gzip.decompress(response.read()))["answer"], self.prefix)
            finally:
                client.close()
                server.shutdown()
                thread.join()
