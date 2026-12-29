"""Exercise agent corpus prefixes with local indexes and stub model calls."""

from argparse import Namespace
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from components import agent
from natural_rag.rest_api_rag.server import APIError


class AgentPrefixTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(agent.AgentServer, "server_bind"))
        self.enterContext(patch.object(agent.AgentServer, "server_activate"))
        sandbox = self.enterContext(patch("natural_rag.agent_sandbox.agent.Sandbox"))
        self.worker = sandbox.return_value
        self.worker.return_value = {"ok": True}
        self.complete = self.enterContext(patch("natural_rag.agent_sandbox.agent.complete"))
        self.complete.return_value = {"choices": [{"message": {"content": "ok"}}]}
        self.options = Namespace(
            mode="plain", host="127.0.0.1", port=0, index_dir=root,
            guide_dir=None, guide_model=None, llm_model="test", roc=False, no_description=False,
            tools=["grep", "read_file", "list_files"], require_first_tool=False,
        )
        docs = [
            dict(id="z", title=None, text="Last page.", metadata={}),
            dict(id="a", title="Alpha", text="Paragraph.\n\n| key | value |\n\n* list item", metadata={}),
        ]
        with agent.AgentServer(self.options) as server:
            built = server.build(dict(documents=docs, params={}))
        self.options.mode = "agent"
        self.request = dict(index_id=built["index_id"], question="What does it say?", params={})

    def test_prefix_order_and_direct_answer(self):
        self.options.dense_top_k = 1
        for view in (None, "full", "prose"):
            with self.subTest(view=view), patch.object(agent, "CombinedRetrieval") as retrieval:
                if view is not None:
                    self.options.corpus_prefix = view
                retrieval.return_value.search.return_value = [{"text": "Retrieved evidence"}]
                with agent.AgentServer(self.options) as server:
                    self.assertEqual(server.answer(self.request)["answer"], "ok")
                _, messages, tools = self.complete.call_args.args
                self.assertEqual(messages[-1], {"role": "user", "content": self.request["question"]})
                self.assertIn("Retrieved evidence", messages[-2]["content"])
                self.assertEqual(self.complete.call_args.kwargs["tool_choice"], "auto")
                self.assertEqual([tool["function"]["name"] for tool in tools], self.options.tools)
                if view is None:
                    self.assertEqual(len(messages), 3)
                    self.assertEqual(messages[0]["content"], agent.SYSTEM)
                else:
                    self.assertEqual(len(messages), 4)
                    self.assertNotIn("Search before answering.", messages[0]["content"])
                    self.assertIn("Answer directly", messages[0]["content"])
                    self.assertIn("omitted tables or lists", messages[0]["content"])
                    body = "Paragraph.\n\n| key | value |\n\n* list item" if view == "full" else "Paragraph."
                    self.assertEqual(messages[1]["content"], f"Corpus:\nDocument: Alpha\n{body}\n\nDocument: z\nLast page.")

    def test_prose_mode_can_verify_an_omitted_table(self):
        self.options.corpus_prefix = "prose"
        call = {"id": "1", "function": {"name": "read_file", "arguments": '{"path":"docs/000002.txt"}'}}
        self.complete.side_effect = [
            {"choices": [{"message": {"tool_calls": [call]}}]},
            {"choices": [{"message": {"content": "ok"}}]},
        ]
        self.worker.side_effect = [{"ok": True}, {"output": "| key | value |"}]
        with agent.AgentServer(self.options) as server:
            self.assertEqual(server.answer(self.request)["answer"], "ok")
        messages = self.complete.call_args.args[1]
        self.assertNotIn("| key | value |", messages[1]["content"])
        self.assertEqual(messages[-1]["role"], "tool")
        self.assertIn("| key | value |", messages[-1]["content"])

    def test_rebuild_updates_prefix_and_rejects_stale_id(self):
        self.options.corpus_prefix = "full"
        replacement = dict(id="new", title=None, text="New text.\r\nNext line.", metadata={})
        with agent.AgentServer(self.options) as server:
            server.answer(self.request)
            self.assertIn("Paragraph.", self.complete.call_args.args[1][1]["content"])
            built = server.build(dict(documents=[replacement], params={}))
            with self.assertRaisesRegex(APIError, "mismatched index"):
                server.answer(self.request)
            request = dict(self.request, index_id=built["index_id"])
            server.answer(request)
            updated = self.complete.call_args.args[1][1]["content"]
            self.assertEqual(updated, "Corpus:\nDocument: new\nNew text.\nNext line.")
        with agent.AgentServer(self.options) as server:
            server.answer(request)
            self.assertEqual(self.complete.call_args.args[1][1]["content"], updated)

    def test_rejects_augmented_source_index(self):
        self.options.corpus_prefix = "prose"
        path = self.options.index_dir / "manifest.json"
        manifest = json.loads(path.read_bytes())
        path.write_text(json.dumps(dict(manifest, index_sources={"roc+": "generated"})))
        with self.assertRaisesRegex(ValueError, "requires a plain index"):
            agent.AgentServer(self.options)

    def test_cli_prefix_views_and_validation(self):
        common = ["--index-dir", str(self.options.index_dir), "--tools", "grep,read_file,list_files"]
        with patch.object(agent, "run_server", side_effect=lambda create: create()):
            with patch.object(agent, "AgentServer") as server:
                agent.main([*common, "--corpus-prefix", "prose"])
                self.assertEqual(server.call_args.args[0].corpus_prefix, "prose")
        for args, message in (
            (["--corpus-prefix", "unknown"], "invalid choice"),
            (["--corpus-prefix", "full", "--mode", "plain"], "requires agent mode"),
            (["--corpus-prefix", "full", "--guide-dir", "/llms"], "without --guide-dir"),
        ):
            with self.subTest(args=args), redirect_stderr(StringIO()) as stderr:
                with patch.object(agent, "run_server") as run, self.assertRaises(SystemExit) as failure:
                    agent.main([*common, *args])
                self.assertEqual(failure.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
                run.assert_not_called()
