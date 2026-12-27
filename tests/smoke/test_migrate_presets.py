import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from natural_rag.index_sources import owners
from runs.migrate_presets import apply, destination, plan


class MigrationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / ".runner-incoming").mkdir()
        (self.root / "reference_answer_JudgeAstra").mkdir()
        index = self.root / "plain/index"
        index.mkdir(parents=True)
        (index / "manifest.json").write_text('{"index_id":"id"}')
        self.run_dir = self.root / "longcontext_qwen4_pre"
        (self.run_dir / "answers").mkdir(parents=True)
        (self.run_dir / "use_index.txt").write_text("plain\n")
        sources = {"index_sources": {"plain": "id"}}
        (self.run_dir / "answers/run.json").write_text(json.dumps(dict(sources, targeted_refresh=sources)))

    def test_pipeline_names(self):
        self.assertEqual(destination("dense_512").name, "dense")
        self.assertEqual(destination("agent_comb_rocsub_bash_thinking_bm25").name,
                         "agentB dense+ roc+ thinking bm25")
        self.assertEqual(destination("agent_qwen4_comb30_bash_thinking_bm25"),
                         Path("Qwen 4 35B/agentB dense+30 thinking bm25"))

    def test_move(self):
        moves, edits = plan(self.root)
        self.assertTrue(self.run_dir.exists())
        apply(moves, edits)
        self.assertTrue((self.root / ".runner-incoming").is_dir())
        self.assertTrue((self.root / "None/reference_answer judgeAstra").is_dir())
        run = self.root / "Qwen 4 35B/longcontext pre"
        owner = "Qwen 3.6 35B/plain"
        self.assertEqual(owners(run), [owner])
        data = json.loads((run / "answers/run.json").read_text())
        for record in (data, data["targeted_refresh"]):
            self.assertEqual(record["index_sources"], {owner: "id"})
        with self.assertRaises(ValueError):
            plan(self.root)

    def test_collision(self):
        (self.root / "reference_answer_judgeAstra").mkdir()
        with self.assertRaises(ValueError):
            plan(self.root)

    def test_reject_symlink(self):
        (self.run_dir / "index").symlink_to("../plain/index")
        with self.assertRaises(ValueError):
            plan(self.root)

    def test_rollback(self):
        moves, edits = plan(self.root)
        original = os.replace
        calls = 0

        def fail_second_write(src, dest):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("write failed")
            original(src, dest)

        with patch("runs.migrate_presets.os.replace", fail_second_write), self.assertRaises(OSError):
            apply(moves, edits)
        self.assertEqual(plan(self.root), (moves, edits))
