from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from components.agent import run_agent
from components.tools import command
from serve import AgentServer


class AgentTest(unittest.TestCase):
    @patch("serve.Sandbox")
    def test_index(self, sandbox):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = Namespace(index_dir=root, sandbox_socket="", host="127.0.0.1", port=0)
            doc = dict(id="../id", title="Заголовок", metadata={"key": 7}, text="  Первая\r\nВторая  ")
            with AgentServer(opts) as server:
                result = server.build(dict(documents=[doc], params={}))
                self.assertEqual((root / "docs/000001.txt").read_bytes(), doc["text"].encode())
                self.assertEqual(json.loads((root / "catalog.jsonl").read_bytes())["id"], doc["id"])
            with AgentServer(opts) as server:
                self.assertEqual(server.health()["index_id"], result["index_id"])
            (root / "docs/000001.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                AgentServer(opts)

    def test_restricted_tools(self):
        allowed = ["grep", "read_file"]
        with self.assertRaises(ValueError):
            command("bash", {"command": "ls"}, allowed)
        with self.assertRaises(ValueError):
            command("read_file", dict(path="../x", start=1, end=2), allowed)
        self.assertIn("--", command("grep", {"pattern": "-v"}, allowed))

    @patch("components.agent.complete")
    def test_budget(self, complete):
        opts = Namespace(tools=["bash"], max_steps=4, max_calls=1, llm_model="test")
        calls = [{"id": str(i), "function": {"name": "bash", "arguments": '{"command":"ls"}'}}
                 for i in range(2)]
        complete.side_effect = [
            {"choices": [{"message": {"tool_calls": calls}}]},
            {"choices": [{"message": {"content": "done"}}]},
        ]
        sandbox = Mock(side_effect=[{"ok": True}, {"output": "docs"}])
        result = run_agent(opts, sandbox, "question", None, {})
        self.assertEqual(result["answer"], "done")
        self.assertEqual(sandbox.call_count, 2)
        self.assertEqual(complete.call_args.args[-1], [])
