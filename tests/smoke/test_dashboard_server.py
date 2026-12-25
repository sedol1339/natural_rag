import gzip
import json
import os
import unittest
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

from natural_rag.datasets.data import Document, Question, RAGAnswerAndEvalsWithTrimmedAnswer
from natural_rag.datasets.dataset import RAGDataset
from natural_rag.dashboard.server import STATIC, Dashboard, create_server


class DashboardServerTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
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

    def start(self):
        with patch.object(RAGDataset, "load_from_dir", return_value=self.dataset):
            self.dashboard = Dashboard("example", self.root / "generated")
        return self.dashboard.lookup("api/summary.json")

    def test_corpus_documents_and_question_highlights(self):
        docs = self.root / "datasets/example/docs"
        docs.mkdir(parents=True)
        text = "😀abcde **Some** words Some words\nTitle\n-----\n"
        (docs / "example.md").write_text(text)
        (docs / "link.md").symlink_to(self.run / "answers/0.json")
        self.dataset.documents = {
            "A/B": Document(id="A/B", text_path="example.md"),
            "link": Document(id="link", text_path="link.md"),
        }
        self.dataset.questions[0] = Question.model_validate({
            "text": "Question", "relevant": [
                {"doc_id": "A/B", "loc": [[1, 4], "cde", "Some words"]},
                {"doc_id": "A/B", "loc": ["<Title>", "missing"]},
                {"doc_id": "link", "loc": ["😀"]},
            ],
        })
        self.start()
        self.assertEqual(self.dashboard.lookup("api/corpus.json"), {"documents": ["A/B", "link"]})
        with patch("natural_rag.dashboard.server.PROJECT_ROOT", self.root):
            self.assertEqual(self.dashboard.lookup("api/corpus/0.json")["tail"], text)
            card = self.dashboard.lookup("api/corpus/0/0.json")
            self.assertEqual([p["match"] for p in card["parts"]], [
                "abcde", "Some** words", "Some words", "Title",
            ])
            self.assertEqual(card["missing"], ["missing"])
            self.assertEqual("".join(p["before"] + p["match"] for p in card["parts"]) + card["tail"], text)
            for path in ("1", "2", "0/1", "../answers/0"):
                with self.assertRaises(FileNotFoundError):
                    self.dashboard.lookup(f"api/corpus/{path}.json")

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
        summary = self.start()
        self.assertEqual(summary["questions"], [0])
        run, = summary["runs"]
        self.assertEqual(run["config"], "config")
        self.assertTrue(run["index"]["has_log"])
        cell = run["cells"][0]
        self.assertFalse(cell["has_log"])
        self.assertEqual(cell["inference"], 1)
        self.assertEqual(cell["score"], {"actual": 0, "maximum": 1})
        self.assertEqual(self.dashboard.lookup("api/timings.json"), {"runs": {"config": {0: None}}})
        question = self.dashboard.lookup("api/questions/0.json")
        self.assertEqual(question["rules"]["id"]["comment"], "Note")
        self.assertEqual(self.dataset.questions[0].metadata, {"comment": "Test"})
        card = self.dashboard.lookup("api/runs/config/0.json")
        self.assertEqual(card["answer"], self.prefix)
        self.assertEqual(card["unevaluated_tail"], " tail")
        self.assertEqual(card["verdicts"]["id"]["reasoning"], "Reason")
        log = self.dashboard.lookup("api/runs/config/index.txt")
        self.assertNotIn("SECRET", json.dumps([question, card, log, summary]))
        self.assertIn("OK", log)
        with self.assertRaises(FileNotFoundError):
            self.dashboard.lookup("api/runs/config/0.txt")

    def test_live_changes_and_mismatch(self):
        self.start()
        self.verdict["answer"] = "x" + self.verdict["answer"][1:]
        self.verdict["rubric_evals"]["rubrics"]["id"]["decision"] = True
        (self.run / "evals/0.json").write_text(json.dumps(self.verdict))
        (self.run / "dashboard_summary.json").unlink()
        (self.run.parent / "another/index").mkdir(parents=True)
        (self.run.parent / "another/index/.done").touch()
        summary = self.dashboard.lookup("api/summary.json")
        self.assertEqual([r["config"] for r in summary["runs"]], ["another", "config"])
        self.assertEqual(summary["runs"][1]["mean"], 1)
        card = self.dashboard.lookup("api/runs/config/0.json")
        self.assertEqual(card["answer"], self.prefix + " tail")
        self.assertIsNone(card["unevaluated_tail"])
        (self.run / "answers/0.json").write_text('{"answer":"updated"}')
        self.assertEqual(self.dashboard.lookup("api/runs/config/0.json")["answer"], "updated")
        (self.run / "evals/.done").unlink()
        summary = self.dashboard.lookup("api/summary.json")
        self.assertIsNone(summary["runs"][1]["mean"])
        self.assertIsNone(self.dashboard.lookup("api/runs/config/0.json")["verdicts"])

    def test_lazy_access(self):
        raw = self.run / "requests/infer/0/raw"
        raw.mkdir(parents=True)
        (raw / "000002-error.json.gz").write_bytes(b"invalid")
        tools = [{"type": "function", "function": {
            "name": "lookup", "description": "Find a document",
            "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}},
        }}]
        with gzip.open(raw / "000001-test.json.gz", "wt") as stream:
            json.dump({"model": "demo", "sequence": 1, "started_at": "2026-01-01T00:00:00+00:00",
                       "timing_ms": {"upstream_sent": 2, "response_complete": 9, "finished": 11},
                       "request": {"headers": {"authorization": "SECRET"},
                                   "body": {"messages": [{"role": "user", "content": "question"}],
                                            "tools": tools}},
                       "response": {"status": 200, "body": {
                           "metrics": {"first_token_at": "2026-01-01T00:00:00.005+00:00"},
                           "choices": [
                           {"message": {"role": "assistant", "content": "reply",
                                        "reasoning_content": "Analysis", "reasoning": "Reason",
                                        "thinking": "Thought", "reasoning_details": [
                                            {"type": "reasoning.summary", "summary": "Summary"},
                                        ]}}]}}}, stream)
        (self.run / "answers/0.json").write_bytes(b"invalid")
        with patch("gzip.open", side_effect=AssertionError):
            self.assertEqual(self.start()["runs"][0]["cells"][0]["inference"], 2)
        info, broken = self.dashboard.lookup("api/runs/config/0/inference.json")["requests"]
        self.assertEqual(info["duration_ms"], 11)
        self.assertEqual(info["waterfall"], {
            "start_ms": 1767225600000, "duration_ms": 11, "ttft_ms": 5,
        })
        self.assertEqual(info["archive_name"], "000001-test.json.gz")
        self.assertEqual(info["ttft_ms"], 3)
        self.assertEqual(info["full_duration_ms"], 7)
        self.assertEqual([m["text"] for m in info["previews"]], ["question", "reply"])
        self.assertNotIn("messages", info)
        self.assertNotIn("tools", info)
        self.assertNotIn("SECRET", json.dumps(info))
        self.assertTrue(broken["unreadable"])
        inference, unreadable = self.dashboard.lookup("api/runs/config/inference/pages/0.json")["requests"]
        self.assertEqual((inference["question"], inference["number"]), (0, 1))
        self.assertEqual([m["text"] for m in inference["previews"]], ["question", "reply"])
        self.assertEqual(unreadable, {"question": 0, "number": 2, "unreadable": True,
                                      "archive_name": "000002-error.json.gz"})
        self.assertNotIn("SECRET", json.dumps(inference))
        self.assertEqual(self.dashboard.lookup("api/runs/config/inference/pages/1.json"),
                         {"requests": [unreadable]})
        self.assertEqual(self.dashboard.lookup("api/runs/config/index.json"), {"requests": []})
        index_raw = self.run / "requests/index/raw"
        index_raw.mkdir(parents=True)
        with gzip.open(index_raw / "000001-preview.json.gz", "wt") as stream:
            json.dump({
                "request": {"headers": {"authorization": "SECRET"}, "body": {"messages": [
                    {"role": "system", "content": "x" * 1000},
                    {"role": "user", "content": "Question"},
                ]}},
                "response": {"body": {"usage": {"prompt_tokens": 15, "completion_tokens": 0},
                                      "choices": [{"message": {"role": "assistant", "content": "Reply"}}]}},
            }, stream)
        preview, = self.dashboard.lookup("api/runs/config/index.json")["requests"]
        self.assertEqual((preview["input_tokens"], preview["output_tokens"]), (15, 0))
        self.assertIsNone(preview["ttft_ms"])
        self.assertIsNone(preview["full_duration_ms"])
        self.assertEqual([m["role"] for m in preview["previews"]], ["system", "user", "assistant"])
        self.assertEqual(preview["previews"][0]["text"], "x" * 320)
        self.assertNotIn("SECRET", json.dumps(preview))
        self.assertEqual(self.dashboard.lookup("api/runs/config/index/pages/0.json"), {"requests": [preview]})
        self.assertEqual(self.dashboard.lookup("api/runs/config/index/pages/1000.json"), {"requests": []})
        paths = [Path(str(i)) for i in range(2001)]
        with patch("natural_rag.dashboard.logs.archives", return_value=paths), \
             patch("natural_rag.dashboard.logs.read_record", return_value={}) as read:
            page = self.dashboard.lookup("api/runs/config/index/pages/1000.json")["requests"]
            self.assertEqual(len(page), 1000)
            self.assertEqual([call.args[0] for call in read.call_args_list], paths[1000:2000])
        record = self.dashboard.lookup("api/runs/config/0/inference/1.json")
        self.assertEqual(record["duration_ms"], 11)
        self.assertEqual(record["ttft_ms"], 3)
        self.assertEqual(record["full_duration_ms"], 7)
        (self.run / "requests/infer").rename(self.run / "requests/evaluate")
        base = "api/runs/config/0/evaluation"
        for key in ("duration_ms", "ttft_ms", "full_duration_ms"):
            self.assertNotIn(key, self.dashboard.lookup(base + "/1.json"))
            self.assertNotIn(key, self.dashboard.lookup(base + ".json")["requests"][0])
        self.assertEqual(record["reply"]["content"], "reply")
        self.assertEqual(record["reply"]["reasoning_content"], "Analysis")
        self.assertEqual(record["reply"]["reasoning"], "Reason")
        self.assertEqual(record["reply"]["thinking"], "Thought")
        self.assertEqual(record["reply"]["reasoning_details"], [
            {"type": "reasoning.summary", "summary": "Summary"},
        ])
        self.assertEqual(record["tools"], tools)
        self.assertNotIn("SECRET", json.dumps(record))
        with self.assertRaises(FileNotFoundError):
            self.dashboard.lookup(base + "/0.json")

    def test_multiple_index_owners(self):
        for i, name in enumerate(("dense 512", "bm25", "llms"), 1):
            owner = self.run.with_name(name)
            (owner / "index").mkdir(parents=True)
            (owner / "index/.done").touch()
            start = f"2026-01-0{i}T00:00:00+00:00"
            (owner / "index_timing.json").write_text(json.dumps({
                "started_at": start, "finished_at": f"2026-01-0{i}T00:00:0{i}+00:00",
            }))
            (owner / "index.log").write_text(f"built {name}")
            raw = owner / "requests/index/raw"
            raw.mkdir(parents=True)
            with gzip.open(raw / "1-same.json.gz", "wt") as stream:
                json.dump({"model": name, "started_at": start, "timing_ms": {"finished": 100}}, stream)
        shared = self.run.with_name("combined")
        shared.mkdir()
        (shared / "use_index.txt").write_text("dense 512\nbm25\nllms\n")
        runs = {run["config"]: run for run in self.start()["runs"]}
        self.assertTrue(runs["combined"]["index_done"])
        self.assertEqual(runs["combined"]["index"]["duration_ms"], 6000)
        self.assertEqual(runs["combined"]["index"]["requests"], 3)
        lookup = self.dashboard.lookup
        prefix = "api/runs/combined/index"
        self.assertIn("built bm25", lookup(prefix + ".txt"))
        self.assertEqual(lookup(prefix + "/3.json")["model"], "llms")
        self.assertEqual(lookup(prefix + "/pages/1.json")["requests"][0]["model"], "bm25")
        rows = lookup(prefix + "/waterfall.json")["requests"]
        self.assertEqual([r["number"] for r in rows], [1, 2, 3])
        self.assertEqual([r["start_ms"] for r in rows], [0, 100, 200])
        (owner / "index/.done").unlink()
        (owner / "index_timing.json").unlink()
        runs = {run["config"]: run for run in lookup("api/summary.json")["runs"]}
        self.assertFalse(runs["combined"]["index_done"])
        self.assertIsNone(runs["combined"]["index"]["duration_ms"])

    def test_replacement_index_adds_build_time_and_counts_each_input_once(self):
        for name, seconds, sources in (
            ("rocsub", 30, {}), ("combined", 10, {"rocsub": "rocsub-id"}), ("llms", 5, {}),
        ):
            run = self.run.with_name(name)
            index = run / "index"
            index.mkdir(parents=True)
            (index / ".done").touch()
            if name == "combined":
                index = index / "index"
                index.mkdir()
            (index / "manifest.json").write_text(json.dumps({
                "index_id": name + "-id", "index_sources": sources,
            }))
            (run / "index_timing.json").write_text(json.dumps({
                "started_at": "2026-01-01T00:00:00+00:00",
                "finished_at": f"2026-01-01T00:00:{seconds:02d}+00:00",
            }))
        shared = self.run.with_name("shared")
        shared.mkdir()
        (shared / "use_index.txt").write_text("combined\nllms\nrocsub\n")
        runs = {run["config"]: run for run in self.start()["runs"]}
        self.assertEqual(runs["combined"]["index"]["duration_ms"], 40000)
        self.assertEqual(runs["shared"]["index"]["duration_ms"], 45000)
        source = self.run.with_name("rocsub") / "index/manifest.json"
        source.write_text(json.dumps({"index_id": "rebuilt"}))
        runs = {run["config"]: run for run in self.dashboard.lookup("api/summary.json")["runs"]}
        self.assertTrue(runs["combined"]["index_done"])
        self.assertIsNone(runs["combined"]["index"]["duration_ms"])

    def test_shared_index_artifacts(self):
        (self.run / "index_timing.json").write_text(json.dumps({
            "started_at": "2026-01-01T00:00:00+00:00",
            "finished_at": "2026-01-01T00:00:02+00:00",
        }))
        (self.run / "index.log").write_text("Index built")
        raw = self.run / "requests/index/raw"
        raw.mkdir(parents=True)
        with gzip.open(raw / "000001-test.json.gz", "wt") as stream:
            json.dump({"model": "demo", "started_at": "2026-01-01T00:00:00+00:00",
                       "timing_ms": {"finished": 2000}}, stream)
        shared = self.run.with_name("shared")
        (shared / "requests").mkdir(parents=True)
        for artifact in ("index", "index_timing.json", "index.log", "requests/index"):
            (shared / artifact).symlink_to(self.run / artifact)
        outside = self.root / "index.log"
        outside.write_text("SECRET")
        rejected = self.run.with_name("rejected")
        rejected.mkdir()
        (rejected / "index.log").symlink_to(outside)
        runs = {run["config"]: run for run in self.start()["runs"]}
        self.assertTrue(runs["shared"]["index_done"])
        self.assertEqual(runs["shared"]["index"], runs["config"]["index"])
        self.assertEqual(runs["shared"]["index"]["duration_ms"], 2000)
        for resource in ("index.txt", "index.json", "index/pages/0.json", "index/1.json",
                         "index/waterfall.json"):
            self.assertEqual(self.dashboard.lookup(f"api/runs/shared/{resource}"),
                             self.dashboard.lookup(f"api/runs/config/{resource}"))
        self.assertFalse(runs["rejected"]["index"]["has_log"])
        with self.assertRaises(FileNotFoundError):
            self.dashboard.lookup("api/runs/rejected/index.txt")

    def test_index_waterfall(self):
        raw = self.run / "requests/index/raw"
        raw.mkdir(parents=True)
        for number, stamp, first_token, duration in [
            (1, "2026-01-01T00:00:02+00:00", "2026-01-01T00:00:03+00:00", 2000),
            (2, "2026-01-01T00:00:01+00:00", None, 3000),
            (3, "2026-01-01T00:00:03+00:00", "2026-01-01T00:00:05+00:00", 1000),
            (4, None, None, 1000),
        ]:
            with gzip.open(raw / f"{number:06d}-test.json.gz", "wt") as stream:
                json.dump({"started_at": stamp, "timing_ms": {"finished": duration},
                           "response": {"body": {"metrics": {"first_token_at": first_token}}},
                           "request": {"body": "SECRET"}}, stream)
        (raw / "000005-broken.json.gz").write_bytes(b"invalid")
        self.start()
        url = "api/runs/config/index/waterfall.json"
        expected = {
            "requests": [
                {"number": 2, "start_ms": 0, "duration_ms": 3000, "ttft_ms": None},
                {"number": 1, "start_ms": 1000, "duration_ms": 2000, "ttft_ms": 1000},
                {"number": 3, "start_ms": 2000, "duration_ms": 1000, "ttft_ms": None},
            ],
            "skipped": 2,
        }
        self.assertEqual(self.dashboard.lookup(url), expected)
        path = self.run / "index_ttft.json"
        cache = json.loads(path.read_bytes())
        self.assertEqual(cache["requests"], expected["requests"])
        self.assertNotIn("SECRET", json.dumps(cache))
        with patch("natural_rag.dashboard.logs.read_record", side_effect=AssertionError):
            self.assertEqual(self.dashboard.lookup(url), expected)

        with gzip.open(raw / "000005-broken.json.gz", "wt") as stream:
            json.dump({"started_at": "2026-01-01T00:00:00+00:00", "timing_ms": {"finished": 10}}, stream)
        updated = self.dashboard.lookup(url)
        self.assertEqual(updated["skipped"], 1)
        self.assertEqual(updated["requests"][0],
                         {"number": 5, "start_ms": 0, "duration_ms": 10, "ttft_ms": None})
        self.assertEqual(updated["requests"][1]["start_ms"], 1000)
        path.write_text("{", encoding="utf-8")
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.dashboard.lookup(url), updated)

    def test_bind_address(self):
        with patch.object(RAGDataset, "load_from_dir", return_value=self.dataset):
            with create_server("example", 0, generated=self.root / "generated") as server:
                self.assertEqual(server.server_address[0], "127.0.0.1")
            with create_server("example", 0, host="0.0.0.0", generated=self.root / "generated") as server:
                self.assertEqual(server.server_address[0], "0.0.0.0")

    def test_http(self):
        with patch.object(RAGDataset, "load_from_dir", return_value=self.dataset):
            server = create_server("example", 0, generated=self.root / "generated")
        with server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                assets = list((STATIC / "assets").iterdir())
                self.assertEqual({asset.suffix for asset in assets}, {".css", ".js"})
                for asset in assets:
                    self.assertIn(asset.name, (STATIC / "index.html").read_text())
                    client.request("GET", "/assets/" + asset.name)
                    self.assertEqual(client.getresponse().read(), asset.read_bytes())
                for path, status in [("/", 200), ("/api/summary.json", 200), ("/%2e%2e/private", 404),
                                     ("/.natural-rag-dashboard", 404), ("/api/runs/config/work/debug", 404),
                                     ("/api/runs/config/index/db", 404), ("/api/runs/config/3.json", 404),
                                     ("/api/runs/config/requests/infer/0/raw/1.json.gz", 404)]:
                    client.request("GET", path)
                    response = client.getresponse()
                    self.assertEqual(response.status, status)
                    response.read()
                client.request("GET", "/api/runs/config/0.json", headers={"Accept-Encoding": "gzip"})
                response = client.getresponse()
                self.assertEqual(response.getheader("Content-Encoding"), "gzip")
                self.assertIn("no-store", response.getheader("Cache-Control"))
                self.assertEqual(json.loads(gzip.decompress(response.read()))["answer"], self.prefix)
            finally:
                client.close()
                server.shutdown()
                thread.join()

    def test_summary_cache_reused_after_restart_and_rebuilt_on_damage(self):
        raw = self.run / "requests/infer/0/raw"
        raw.mkdir(parents=True)
        (raw / "1.json.gz").touch()
        (raw / "2.json.gz").symlink_to(raw / "1.json.gz")
        (raw / "3.json.gz").mkdir()
        snapshot = self.start()
        self.assertEqual(snapshot["runs"][0]["cells"][0]["inference"], 1)
        path = self.run / "dashboard_summary.json"
        with patch("natural_rag.dashboard.discovery.count_archives", side_effect=AssertionError), \
             patch("natural_rag.dashboard.discovery.read_score", side_effect=AssertionError), \
             patch("natural_rag.dashboard.summary_cache.atomic_write", side_effect=AssertionError):
            self.assertEqual(self.start(), snapshot)
        for data in ("{", '{"version": 0}', '{"version": 1, "index": {}}'):
            path.write_text(data)
            with self.assertLogs(level="WARNING"):
                self.assertEqual(self.start(), snapshot)
            self.assertEqual(json.loads(path.read_bytes())["version"], 2)

    def test_summary_stage_revisions_and_live_counts(self):
        self.start()
        for stage, folder, key in (("answers", "infer/0", "inference"),
                                   ("evals", "evaluate/0", "evaluation"), ("index", "index", None)):
            raw = self.run / "requests" / folder / "raw"
            raw.mkdir(parents=True)
            (raw / "1.json.gz").touch()
            marker = self.run / stage / ".done"
            stamp = marker.stat().st_mtime_ns + 10**9
            os.utime(marker, ns=(stamp, stamp))
            with patch("natural_rag.dashboard.discovery.count_archives", return_value=1) as count:
                self.dashboard.lookup("api/summary.json")
                count.assert_called_once_with(raw.parent)
            run = self.dashboard.lookup("api/summary.json")["runs"][0]
            self.assertEqual(run["cells"][0][key] if key else run["index"]["requests"], 1)
        (self.run / "evals/.done").unlink()
        (self.run / "requests/evaluate/0/raw/2.json.gz").touch()
        cell = self.dashboard.lookup("api/summary.json")["runs"][0]["cells"][0]
        self.assertEqual(cell["evaluation"], 2)
        self.assertIsNone(cell["score"])

    def test_summary_rubric_change_and_read_only_cache(self):
        with patch("natural_rag.dashboard.summary_cache.atomic_write", side_effect=PermissionError):
            with self.assertLogs(level="WARNING"):
                snapshot = self.start()
        self.assertEqual(self.start(), snapshot)
        self.dataset.questions[0].eval_rules.rubrics["id"].score = 7
        cell = self.start()["runs"][0]["cells"][0]
        self.assertEqual(cell["score"]["maximum"], 7)

    def test_judge_rows_share_answers_but_isolate_verdicts_logs_and_cache(self):
        base = "Claude Opus 5.6/nocorpus"
        run = self.run.parent / base
        run.parent.mkdir()
        self.run.rename(run)
        (run / "evals").rename(run / "trimmed")
        (run / "evals").mkdir()
        (run / "trimmed").rename(run / "evals/haiku_5_5")
        full = run / "evals/haiku_5_5_no_trim"
        full.mkdir()
        self.verdict["answer"] = self.prefix + " tail"
        self.verdict["rubric_evals"]["rubrics"]["id"]["decision"] = True
        (full / "0.json").write_text(json.dumps(self.verdict))
        (full / ".done").touch()
        stamp = (run / "evals/haiku_5_5/.done").stat().st_mtime_ns
        os.utime(full / ".done", ns=(stamp, stamp))
        for judge in ("haiku_5_5", "haiku_5_5_no_trim"):
            raw = run / "requests/evaluate" / judge / "0/raw"
            raw.mkdir(parents=True)
            with gzip.open(raw / "1.json.gz", "wt") as stream:
                json.dump({"model": judge, "request": {"body": {}}, "response": {}}, stream)
        snapshot = self.start()
        self.assertEqual(self.start(), snapshot)
        trimmed, untrimmed = snapshot["runs"]
        self.assertEqual(snapshot["config_groups"]["Other"], [base, base + "@haiku_5_5_no_trim"])
        self.assertEqual([r["mean"] for r in snapshot["runs"]], [0, 1])
        self.assertFalse(trimmed["custom_judge"])
        self.assertTrue(untrimmed["custom_judge"])
        self.assertEqual(untrimmed["judge"], "Haiku 5.5 noTrim")
        self.assertEqual(trimmed["judge_description"], "Haiku 5.5 (reasoning: medium)")
        self.assertEqual(untrimmed["judge_description"],
                         "Haiku 5.5 (reasoning: medium), do not trim the answer before evaluating for BL dataset")
        for row, tail in ((trimmed, " tail"), (untrimmed, None)):
            self.assertEqual(row["run_path"], base)
            self.assertEqual(row["config_name"], "nocorpus")
            url = "api/runs/" + row["config"] + "/0"
            self.assertEqual(self.dashboard.lookup(url + ".json")["unevaluated_tail"], tail)
            self.assertEqual(row["cells"][0]["evaluation"], 1)
            logs = self.dashboard.lookup(url + "/evaluation.json")["requests"]
            self.assertEqual(logs[0]["model"], row["judge_preset"])
            self.assertEqual(self.dashboard.lookup(url + "/evaluation/1.json")["model"], row["judge_preset"])
        (full / ".done").unlink()
        default, pending = self.start()["runs"]
        self.assertEqual(default["mean"], 0)
        self.assertIsNone(pending["mean"])
        self.assertEqual(pending["cells"][0]["evaluation"], 1)

    def test_preset_run_ids_and_shared_index(self):
        root = self.run.parent
        owner = root / "Qwen 3.6 35B/plain"
        owner.parent.mkdir()
        self.run.rename(owner)
        (owner / "index.log").write_text("shared log")
        for preset in ("Astra 6.3", "Sol 6.2"):
            path = root / preset / "nocorpus"
            (path / "answers").mkdir(parents=True)
            (path / "answers/.done").touch()
            (path / "answers/0.json").write_text(json.dumps({"answer": preset}))
            (path / "use_index.txt").write_text("Qwen 3.6 35B/plain\n")
        runs = self.start()
        self.assertEqual(runs["config_groups"]["Other"], ["Astra 6.3/nocorpus", "Sol 6.2/nocorpus"])
        for row in runs["runs"][1:]:
            self.assertEqual(row["config_name"], "nocorpus")
            self.assertEqual(set(row["models"]), {"INFERENCE_LLM"})
            self.assertNotIn(row["models"]["INFERENCE_LLM"], row["description"])
            self.assertEqual(runs["tooltip_labels"]["INFERENCE_LLM"], "LLM (inference)")
            url = "api/runs/" + row["config"]
            self.assertEqual(self.dashboard.lookup(url + "/0.json")["answer"], row["preset"])
            self.assertEqual(self.dashboard.lookup(url + "/index.txt"), "shared log")
        with self.assertRaises(FileNotFoundError):
            self.dashboard.lookup("api/runs/../plain/index.txt")

    def test_build_timing_follows_revision_across_presets(self):
        for name, revision, seconds, sources in (
            ("A/rocsub", "new", 30, {}),
            ("B/rocsub", "original", 20, {}),
            ("A/combined", "derived", 5, {"rocsub": "original"}),
        ):
            run = self.run.parent / name
            (run / "index").mkdir(parents=True)
            (run / "index/.done").touch()
            (run / "index/manifest.json").write_text(json.dumps({
                "index_id": revision, "index_sources": sources,
            }))
            (run / "index_timing.json").write_text(json.dumps({
                "started_at": "2026-01-01T00:00:00+00:00",
                "finished_at": f"2026-01-01T00:00:{seconds:02d}+00:00",
            }))
        runs = {run["config"]: run for run in self.start()["runs"]}
        self.assertEqual(runs["A/combined"]["index"]["duration_ms"], 25000)
