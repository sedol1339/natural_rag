import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from natural_rag.index_sources import owners
from runs.migrate_presets import apply, plan


class MigrationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / ".runner-incoming").mkdir()
        (self.root / "oracle_JudgeAstra").mkdir()
        index = self.root / "plain/index"
        index.mkdir(parents=True)
        (index / "manifest.json").write_text('{"index_id":"id"}')
        self.run_dir = self.root / "longcontext_qwen4_pre"
        (self.run_dir / "answers").mkdir(parents=True)
        (self.run_dir / "use_index.txt").write_text("plain\n")
        sources = {"index_sources": {"plain": "id"}}
        (self.run_dir / "answers/run.json").write_text(json.dumps(dict(sources, targeted_refresh=sources)))

    def test_move(self):
        moves, edits = plan(self.root)
        self.assertTrue(self.run_dir.exists())
        apply(moves, edits)
        self.assertTrue((self.root / ".runner-incoming").is_dir())
        self.assertTrue((self.root / "None/oracle_judgeAstra").is_dir())
        run = self.root / "Qwen4_35B_preset/longcontext_pre"
        owner = "Qwen3.6_35B_preset/plain"
        self.assertEqual(owners(run), [owner])
        data = json.loads((run / "answers/run.json").read_text())
        for record in (data, data["targeted_refresh"]):
            self.assertEqual(record["index_sources"], {owner: "id"})
        with self.assertRaises(ValueError):
            plan(self.root)

    def test_collision(self):
        (self.root / "oracle_judgeAstra").mkdir()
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
