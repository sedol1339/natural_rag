from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from components.agent import run_agent
from components.tools import command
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

    @patch("serve.Sandbox")
    @patch("components.agent.complete")
    @patch("serve.DenseRetriever.embed")
    def test_dense_context_before_bash_after_restart(self, embed, complete, sandbox):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = Namespace(guide_model=None, index_dir=root, sandbox_socket="", host="127.0.0.1",
                             port=0, tools=["bash"], max_steps=2, max_calls=1, llm_model="test",
                             dense_top_k=10, require_first_tool=True, embed_model="embed",
                             embed_base_url="http://localhost/v1", embed_api_key="test",
                             embed_query_prefix="", chunk_size=512, chunk_overlap=64)
            docs = [dict(id=str(i), title=None, metadata={"text_path": f"sub/{i}.md"},
                         text=f"  Document {i}  ") for i in range(12)]
            embed.side_effect = [np.array([[0, 1]] * 11 + [[1, 0]]), np.array([[1, 0]])]
            with AgentServer(opts) as server:
                index = server.build(dict(documents=docs, params={}))
            self.assertEqual((root / "docs/sub/11.md").read_text(), docs[11]["text"])
            call = {"id": "1", "function": {"name": "bash", "arguments": '{"command":"cat docs/sub/11.md"}'}}
            sandbox.return_value.side_effect = [{"ok": True}, {"output": docs[11]["text"]}]
            complete.side_effect = [{"choices": [{"message": msg}]} for msg in
                                    ({"tool_calls": [call]}, {"content": "done"})]
            with AgentServer(opts) as server:
                result = server.answer(dict(index_id=index["index_id"], question="which?", params={}))
                self.assertEqual(embed.call_count, 2)
                embed.assert_called_with(["which?"])
                context = result["extra"]["context"]
                self.assertEqual([x["doc_id"] for x in context], ["11", *map(str, range(9))])
                self.assertEqual(context[0]["file"], "docs/sub/11.md")
                first = complete.call_args_list[0]
                self.assertEqual(first.kwargs["tool_choice"], "required")
                self.assertEqual(json.loads(first.args[1][1]["content"].split("\n", 1)[1]), context)
                self.assertEqual(first.args[1][2]["content"], "which?")
                self.assertEqual(sandbox.return_value.call_count, 2)
                embed.side_effect = ValueError("invalid vector")
                with self.assertRaises(APIError):
                    server.build(dict(documents=docs, params={}))
                self.assertEqual(server.health()["state"], "empty")
            with AgentServer(opts) as server:
                self.assertEqual(server.health()["state"], "empty")

    def test_restricted_tools(self):
        allowed = ["grep", "read_file"]
        with self.assertRaises(ValueError):
            command("bash", {"command": "ls"}, allowed)
        with self.assertRaises(ValueError):
            command("read_file", dict(path="../x", start=1, end=2), allowed)
        self.assertIn("--", command("grep", {"pattern": "-v"}, allowed))

    @patch("components.agent.complete")
    def test_empty_completion_is_final(self, complete):
        opts = Namespace(tools=["bash"], max_steps=4, max_calls=1, llm_model="test")
        for content in (None, "", " \n"):
            complete.reset_mock()
            complete.return_value = {"choices": [{"message": {"content": content}, "finish_reason": "length"}]}
            result = run_agent(opts, Mock(return_value={"ok": True}), "question", None, {"debug": False})
            self.assertEqual(result, {"answer": "", "extra": {"empty_completion": "length"}})
            complete.assert_called_once()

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

    @patch("components.agent.complete")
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
    @patch("components.agent.complete")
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
