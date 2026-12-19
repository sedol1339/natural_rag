from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from natural_rag_evals.rest_api_rag.corpus_agent.agent import run_agent
from natural_rag_evals.rest_api_rag.corpus_agent.guide import build_guide
from natural_rag_evals.rest_api_rag.corpus_agent.tools import command
from natural_rag_evals.rest_api_rag.server import APIError
from serve import AgentServer


class AgentTest(unittest.TestCase):
    @patch("serve.Sandbox")
    def test_index(self, sandbox):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = Namespace(guide_model=None, index_dir=root, sandbox_socket="", host="127.0.0.1", port=0)
            doc = dict(id="../id", title="Заголовок", metadata={"key": 7}, text="  Первая\r\nВторая  ")
            with AgentServer(opts) as server:
                result = server.build(dict(documents=[doc], params={}))
                self.assertEqual((root / "docs/000001.txt").read_bytes(), doc["text"].encode())
                self.assertEqual(json.loads((root / "catalog.jsonl").read_bytes())["id"], doc["id"])
            with AgentServer(opts) as server:
                self.assertEqual(server.health()["index_id"], result["index_id"])
            (root / "docs/000001.txt").write_text("changed")
            with AgentServer(opts) as server:
                self.assertEqual(server.health()["index_id"], result["index_id"])

    def test_restricted_tools(self):
        allowed = ["grep", "read_file"]
        with self.assertRaises(ValueError):
            command("bash", {"command": "ls"}, allowed)
        with self.assertRaises(ValueError):
            command("read_file", dict(path="../x", start=1, end=2), allowed)
        self.assertIn("--", command("grep", {"pattern": "-v"}, allowed))

    @patch("natural_rag_evals.rest_api_rag.corpus_agent.agent.complete")
    def test_guide_uses_restricted_tools(self, complete):
        opts = Namespace(tools=["grep", "read_file", "list_files"], guide_model="kimi",
                         guide_steps=2, model_timeout=120)
        call = {"id": "1", "function": {"name": "grep", "arguments": '{"pattern":"source"}'}}
        complete.side_effect = [
            {"choices": [{"message": {"tool_calls": [call]}}]},
            {"choices": [{"message": {"content": "overview"}}]},
        ]
        sandbox = Mock(side_effect=[{"ok": True}, {"exit_code": 0, "output": "source"}])
        guide, trace = build_guide(opts, sandbox, "scope")
        self.assertEqual(guide, "overview")
        self.assertEqual(trace["tools"], opts.tools)
        self.assertEqual(trace["steps"][0]["tools"][0]["function"]["name"], "grep")
        sandbox.assert_called_with({"name": "grep", "args": {"pattern": "source"}})
        _, messages, tools = complete.call_args_list[0].args
        self.assertIn("grep, read_file and list_files", messages[0]["content"])
        self.assertEqual([tool["function"]["name"] for tool in tools], opts.tools)

    @patch("natural_rag_evals.rest_api_rag.corpus_agent.agent.complete")
    def test_empty_completion_is_final(self, complete):
        opts = Namespace(tools=["bash"], max_steps=4, max_calls=1, llm_model="test")
        for content in (None, "", " \n"):
            complete.reset_mock()
            complete.return_value = {"choices": [{"message": {"content": content}, "finish_reason": "length"}]}
            result = run_agent(opts, Mock(return_value={"ok": True}), "question", None, {"debug": False})
            self.assertEqual(result, {"answer": "", "extra": {"empty_completion": "length"}})
            complete.assert_called_once()

    @patch("natural_rag_evals.rest_api_rag.corpus_agent.agent.complete")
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

    @patch("natural_rag_evals.rest_api_rag.corpus_agent.agent.complete")
    def test_required_first_tool(self, complete):
        opts = Namespace(tools=["bash"], max_steps=4, max_calls=3, llm_model="test")
        call = {"id": "1", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}
        sandbox = Mock(side_effect=[{"ok": True}, {"output": "docs"}])
        complete.side_effect = [
            {"choices": [{"message": {"tool_calls": [call]}}]},
            {"choices": [{"message": {"content": "done"}}]},
        ]
        result = run_agent(opts, sandbox, "question", None, {}, require_first_tool=True)
        self.assertEqual(result["answer"], "done")
        self.assertEqual([c.kwargs["tool_choice"] for c in complete.call_args_list],
                         ["required", "auto"])
        complete.side_effect = None
        complete.return_value = {"choices": [{"message": {"content": "done"}}]}
        with self.assertRaisesRegex(APIError, "required tool"):
            run_agent(opts, Mock(return_value={"ok": True}), "question", None, {},
                      require_first_tool=True)

    @patch("serve.Sandbox")
    @patch("natural_rag_evals.rest_api_rag.corpus_agent.agent.complete")
    def test_guide_restart(self, answer, sandbox):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = Namespace(guide_steps=8, guide_trace=root / "trace.json", guide_model="kimi", llm_model="qwen", model_timeout=120,
                             index_dir=root, sandbox_socket="", host="127.0.0.1", port=0,
                             tools=["bash"], max_steps=2, max_calls=1, require_first_tool=False)
            doc = dict(id="x", title=None, metadata={"text_path": "sub/My guide.md"}, text="source")
            sandbox.return_value.side_effect = [{"ok": True}, {"exit_code": 0, "output": "source"}, {"ok": True}]
            call = {"id": "1", "function": {"name": "bash", "arguments": '{"command":"cat docs/sub/*"}'}}
            answer.side_effect = [{"choices": [{"message": msg}]} for msg in
                                  ({"tool_calls": [call]}, {"content": "overview"}, {"content": "done"})]
            with AgentServer(opts) as server:
                result = server.build(dict(documents=[doc], params={}, agent_description="scope"))
                self.assertEqual((root / "docs/sub/My guide.md").read_text(), "source")
                model, messages, tools = answer.call_args_list[0].args
                self.assertIn("scope", messages[0]["content"])
                self.assertIn("/corpus/docs", messages[0]["content"])
                self.assertNotIn("source", json.dumps(messages[:2]))
                self.assertNotIn("My guide.md", json.dumps(messages[:2]))
                self.assertEqual(model.llm_model, "kimi")
                self.assertEqual([t["function"]["name"] for t in tools], ["bash"])
            with AgentServer(opts) as server:
                sandbox.return_value.return_value = {"ok": True}
                answer.return_value = {"choices": [{"message": {"content": "done"}}]}
                server.answer(dict(index_id=result["index_id"], question="q", params={}))
                self.assertIn("overview", answer.call_args.args[1][1]["content"])
                self.assertEqual(answer.call_args.args[0].llm_model, "qwen")
                self.assertEqual(answer.call_count, 3)
                doc["metadata"]["text_path"] = "../escape"
                with self.assertRaisesRegex(ValueError, "text_path"):
                    server.build(dict(documents=[doc], params={}))
            (root / "llms.txt").write_text("changed")
            with AgentServer(opts) as server:
                self.assertEqual(server.guide, "changed")
