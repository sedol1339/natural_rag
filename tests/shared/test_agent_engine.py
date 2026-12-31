from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from natural_rag.agent_sandbox import Agents
from natural_rag.agent_sandbox.agent import run_agent
from components.indexing.guide import build_guide
from natural_rag.agent_sandbox.tools import command
from natural_rag.rest_api_rag.server import APIError
from components.agent import AgentServer


class AgentTest(unittest.TestCase):
    @patch("natural_rag.agent_sandbox.agent.Sandbox")
    def test_index(self, sandbox):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = Namespace(mode="plain", guide_dir=None, guide_model=None, index_dir=root, sandbox_socket="", host="127.0.0.1", port=0)
            doc = dict(id="../id", title="Заголовок", metadata={"key": 7}, text="  Первая\r\nВторая  ")
            with AgentServer(opts) as server:
                result = server.build(dict(documents=[doc], params={}))
                self.assertEqual((root / "docs/000001.txt").read_bytes(), doc["text"].encode())
                self.assertFalse((root / "passages.sqlite3").exists())
                self.assertEqual(json.loads((root / "catalog.jsonl").read_bytes())["id"], doc["id"])
            with AgentServer(opts) as server:
                self.assertEqual(server.health()["index_id"], result["index_id"])
            (root / "docs/000001.txt").write_text("changed")
            with AgentServer(opts) as server:
                self.assertEqual(server.health()["index_id"], result["index_id"])

    def test_rebuild_preserves_index_until_inputs_are_valid(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        opts = Namespace(mode="plain", guide_dir=None, guide_model=None, index_dir=root,
                         host="127.0.0.1", port=0)
        doc = dict(id="1", title=None, metadata={}, text="original")
        with AgentServer(opts) as server:
            first = server.build(dict(documents=[doc], params={}))
            invalid = dict(doc, metadata={"text_path": "../outside"})
            with self.assertRaisesRegex(ValueError, "text_path"):
                server.build(dict(documents=[invalid], params={}))
            self.assertEqual(server.health()["index_id"], first["index_id"])
            self.assertEqual((root / "docs/000001.txt").read_text(), "original")
        with AgentServer(opts) as server:
            self.assertEqual(server.health()["index_id"], first["index_id"])

    def test_failed_manifest_write_leaves_no_ready_index(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        opts = Namespace(mode="plain", guide_dir=None, guide_model=None, index_dir=root,
                         host="127.0.0.1", port=0)
        request = dict(documents=[dict(id="1", title=None, metadata={}, text="text")], params={})
        with AgentServer(opts) as server:
            first = server.build(request)
            with patch("components.indexing.agent.write_staging_json", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(APIError, "index I/O failed"):
                    server.build(request)
            self.assertEqual(server.health()["state"], "empty")
            self.assertFalse((root / ".done").exists())
        with AgentServer(opts) as server:
            self.assertEqual(server.health()["state"], "empty")
            rebuilt = server.build(request)
            self.assertNotEqual(rebuilt["index_id"], first["index_id"])
            self.assertEqual(server.health()["index_id"], rebuilt["index_id"])

    @patch.dict("os.environ", SANDBOXES="read,write")
    @patch("natural_rag.agent_sandbox.agent.Sandbox")
    @patch("natural_rag.agent_sandbox.agent.complete")
    def test_sessions(self, complete, connect):
        read, write = [Mock(return_value={"ok": True}) for _ in range(2)]
        connect.side_effect = [read, write]
        complete.return_value = {"choices": [{"message": {"content": "ok"}}]}
        agents = Agents(Namespace(llm_model="default"))
        agents.run(sandbox="write", system="build", prompt="one", model="index", max_steps=2)
        agents.run(sandbox="read", system="answer", prompt="two")
        agents.close()
        for worker in (read, write):
            worker.assert_called_once_with({"reset": True})
            worker.close.assert_called_once()
        self.assertEqual([call.args[0].llm_model for call in complete.call_args_list], ["index", "default"])
        self.assertEqual([m["content"] for m in complete.call_args.args[1]], ["answer", "two"])

    def test_restricted_tools(self):
        allowed = ["grep", "read_file"]
        with self.assertRaises(ValueError):
            command("bash", {"command": "ls"}, allowed)
        with self.assertRaises(ValueError):
            command("read_file", dict(path="../x", start=1, end=2), allowed)
        self.assertIn("--", command("grep", {"pattern": "-v"}, allowed))

    @patch("natural_rag.agent_sandbox.agent.complete")
    def test_guide_uses_restricted_tools(self, complete):
        opts = Namespace(tools=["grep", "read_file", "list_files"], guide_model="kimi",
                         guide_steps=2, model_timeout=120)
        call = {"id": "1", "function": {"name": "grep", "arguments": '{"pattern":"source"}'}}
        complete.side_effect = [
            {"choices": [{"message": {"tool_calls": [call]}}]},
            {"choices": [{"message": {"content": "overview"}}]},
        ]
        sandbox = Mock(side_effect=[{"ok": True}, {"exit_code": 0, "output": "source"}])
        with patch("natural_rag.agent_sandbox.agent.Sandbox", return_value=sandbox):
            agents = Agents(opts)
            self.addCleanup(agents.close)
            guide, trace = build_guide(opts, agents, "scope")
        self.assertEqual(guide, "overview")
        self.assertEqual(trace["tools"], opts.tools)
        self.assertEqual(trace["steps"][0]["tools"][0]["function"]["name"], "grep")
        sandbox.assert_called_with({"name": "grep", "args": {"pattern": "source"}})
        _, messages, tools = complete.call_args_list[0].args
        self.assertIn("grep, read_file and list_files", messages[0]["content"])
        self.assertEqual([tool["function"]["name"] for tool in tools], opts.tools)

    @patch("natural_rag.agent_sandbox.agent.complete")
    def test_empty_completion_is_final(self, complete):
        opts = Namespace(tools=["bash"], max_steps=4, max_calls=1, llm_model="test")
        for content in (None, "", " \n"):
            complete.reset_mock()
            complete.return_value = {"choices": [{"message": {"content": content}, "finish_reason": "length"}]}
            result = run_agent(opts, Mock(return_value={"ok": True}), [{"role": "user", "content": "question"}], debug=False)
            self.assertEqual(result, {"answer": "", "extra": {"empty_completion": "length"}})
            complete.assert_called_once()

    @patch("natural_rag.agent_sandbox.agent.complete")
    def test_budget(self, complete):
        opts = Namespace(tools=["bash"], max_steps=4, max_calls=1, llm_model="test")
        calls = [{"id": str(i), "function": {"name": "bash", "arguments": '{"command":"ls"}'}}
                 for i in range(2)]
        complete.side_effect = [
            {"choices": [{"message": {"tool_calls": calls}}]},
            {"choices": [{"message": {"content": "done"}}]},
        ]
        sandbox = Mock(side_effect=[{"ok": True}, {"output": "docs"}])
        result = run_agent(opts, sandbox, [{"role": "user", "content": "question"}])
        self.assertEqual(result["answer"], "done")
        self.assertEqual(sandbox.call_count, 2)
        self.assertEqual(complete.call_args.args[-1], [])

    @patch("natural_rag.agent_sandbox.agent.complete")
    def test_forced_final_can_keep_schemas_but_never_dispatch_tools(self, complete):
        opts = Namespace(tools=["bash", "grep"], max_steps=2, max_calls=24, llm_model="test",
                         keep_final_tool_schemas=True)
        call = {"id": "1", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}
        tool_response = {"choices": [{"message": {"tool_calls": [call]}}]}
        complete.side_effect = [tool_response, tool_response]
        sandbox = Mock(side_effect=[{"ok": True}, {"output": "docs"}])

        with self.assertRaisesRegex(APIError, "model requested tools on final step") as raised:
            run_agent(opts, sandbox, [{"role": "user", "content": "question"}])
        self.assertEqual(raised.exception.status, 502)
        self.assertEqual(sandbox.call_count, 2)
        first, final = complete.call_args_list
        self.assertEqual(first.kwargs["tool_choice"], "auto")
        self.assertEqual(final.kwargs["tool_choice"], "none")
        self.assertEqual(final.args[-1], first.args[-1])

    @patch("natural_rag.agent_sandbox.agent.complete")
    def test_tool_result_character_limit(self, complete):
        opts = Namespace(tools=["bash"], max_steps=4, max_calls=3, llm_model="test")
        calls = [{"id": str(i), "function": {"name": "bash", "arguments": '{"command":"ls"}'}}
                 for i in range(3)]
        complete.side_effect = [
            {"choices": [{"message": {"tool_calls": calls}}]},
            {"choices": [{"message": {"content": "done"}}]},
        ]
        outputs = [{"text": "я" * 15000}, {"text": "a" * 14988}, ["small"]]
        sandbox = Mock(side_effect=[{"ok": True}, *outputs])
        result = run_agent(opts, sandbox, [{"role": "user", "content": "question"}],
                           max_tool_result_chars=15000)
        messages = complete.call_args.args[1]
        contents = [m["content"] for m in messages if m["role"] == "tool"]
        serialized = [json.dumps(output, ensure_ascii=False) for output in outputs]
        expected = [serialized[0][:14996] + " ...", *serialized[1:]]
        self.assertEqual(contents, expected)
        self.assertEqual(len(contents[0]), 15000)
        self.assertEqual(len(contents[1]), 15000)
        self.assertEqual(result["extra"]["steps"][0]["tools"][0]["result"], contents[0])

    @patch("natural_rag.agent_sandbox.agent.complete")
    def test_required_first_tool(self, complete):
        opts = Namespace(tools=["bash"], max_steps=4, max_calls=3, llm_model="test")
        call = {"id": "1", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}
        sandbox = Mock(side_effect=[{"ok": True}, {"output": "docs"}])
        complete.side_effect = [
            {"choices": [{"message": {"tool_calls": [call]}}]},
            {"choices": [{"message": {"content": "done"}}]},
        ]
        result = run_agent(opts, sandbox, [{"role": "user", "content": "question"}], require_first_tool=True)
        self.assertEqual(result["answer"], "done")
        self.assertEqual([c.kwargs["tool_choice"] for c in complete.call_args_list],
                         ["required", "auto"])
        complete.side_effect = None
        complete.return_value = {"choices": [{"message": {"content": "done"}}]}
        with self.assertRaisesRegex(APIError, "required tool"):
            run_agent(opts, Mock(return_value={"ok": True}), [{"role": "user", "content": "question"}],
                      require_first_tool=True)

    @patch("natural_rag.agent_sandbox.agent.complete")
    def test_minimum_tool_calls(self, complete):
        opts = Namespace(tools=["bash"], max_steps=5, min_calls=3, max_calls=5, llm_model="test")
        calls = [{"id": str(i), "function": {"name": "bash", "arguments": '{"command":"ls"}'}}
                 for i in range(3)]
        answer = {"choices": [{"message": {"content": "done"}}]}
        prompt = {"role": "user", "content": "question"}
        for batches in ([calls[:1], calls[1:2], calls[2:]], [calls]):
            complete.reset_mock()
            complete.side_effect = [
                {"choices": [{"message": {"tool_calls": batch}}]} for batch in batches
            ] + [answer]
            sandbox = Mock(return_value={"ok": True})
            result = run_agent(opts, sandbox, [prompt])
            self.assertEqual(result["answer"], "done")
            self.assertEqual(sandbox.call_count, 4)
            self.assertEqual([c.kwargs["tool_choice"] for c in complete.call_args_list],
                             ["required"] * len(batches) + ["auto"])

        complete.reset_mock()
        complete.side_effect = [
            {"choices": [{"message": {"tool_calls": calls[:2]}}]},
            {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]},
            {"choices": [{"message": {"tool_calls": calls[2:]}}]},
            answer,
        ]
        sandbox = Mock(return_value={"ok": True})
        result = run_agent(opts, sandbox, [prompt])
        self.assertEqual(result["answer"], "done")
        self.assertEqual(sandbox.call_count, 4)
        self.assertEqual([c.kwargs["tool_choice"] for c in complete.call_args_list],
                         ["required", "required", "required", "auto"])
        reminders = [msg["content"] for msg in complete.call_args.args[1] if msg["role"] == "user"]
        self.assertEqual(sum("1 more tool call" in text for text in reminders), 2)

        complete.side_effect = [answer] * (opts.max_steps - 1)
        with self.assertRaisesRegex(APIError, "tool call minimum"):
            run_agent(opts, Mock(return_value={"ok": True}), [prompt])

        opts.max_steps = 2
        complete.side_effect = [{"choices": [{"message": {"tool_calls": calls[:1]}}]}]
        with self.assertRaisesRegex(APIError, "tool call minimum"):
            run_agent(opts, Mock(return_value={"ok": True}), [prompt])

    @patch("natural_rag.agent_sandbox.agent.Sandbox")
    @patch("natural_rag.agent_sandbox.agent.complete")
    def test_guide_restart(self, answer, sandbox):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = Namespace(mode="llms", guide_dir=None, guide_steps=8, guide_trace=root / "trace.json", guide_model="kimi", llm_model="qwen", model_timeout=120,
                             index_dir=root, sandbox_socket="", host="127.0.0.1", port=0,
                             tools=["bash"], max_steps=2, max_calls=1, require_first_tool=False)
            doc = dict(id="x", title=None, metadata={"text_path": "sub/My guide.md"}, text="source")
            sandbox.return_value.side_effect = [{"ok": True}, {"exit_code": 0, "output": "source"}, {"ok": True}]
            call = {"id": "1", "function": {"name": "bash", "arguments": '{"command":"cat docs/sub/*"}'}}
            answer.side_effect = [{"choices": [{"message": msg}]} for msg in
                                  ({"tool_calls": [call]}, {"content": "overview"}, {"content": "done"})]
            with AgentServer(opts) as server:
                result = server.build(dict(documents=[doc], params={}, agent_description="scope"))
                self.assertFalse((root / "docs").exists())
                model, messages, tools = answer.call_args_list[0].args
                self.assertIn("scope", messages[0]["content"])
                self.assertIn("/corpus/docs", messages[0]["content"])
                self.assertNotIn("source", json.dumps(messages[:2]))
                self.assertNotIn("My guide.md", json.dumps(messages[:2]))
                self.assertEqual(model.llm_model, "kimi")
                self.assertEqual([t["function"]["name"] for t in tools], ["bash"])
            opts.index_dir = root / "plain"
            opts.mode = "plain"
            opts.guide_model = None
            with AgentServer(opts) as server:
                result = server.build(dict(documents=[doc], params={}, agent_description="scope"))
            opts.guide_dir = root
            opts.mode = "agent"
            opts.roc = opts.no_description = False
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
