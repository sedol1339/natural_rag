from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from components.agent import AgentServer
from components.retrieval.corpus import document_paths, read_documents, write_documents
from components.retrieval.sources import retrieval_fingerprint
from components.indexing.augment import merge_rocsub
from components.indexing.rocsub import Delegation, WorkspaceSearch, collect_outputs
from natural_rag.agent_sandbox import Agents
from natural_rag.rest_api_rag.index_manifest import create_manifest
from natural_rag.rest_api_rag.server import APIError


def completion(*calls, answer=None):
    tools = [{"id": str(i), "type": "function",
              "function": {"name": name, "arguments": json.dumps(args)}}
             for i, (name, args) in enumerate(calls)]
    return {"choices": [{"message": {"content": answer, "tool_calls": tools}}]}


class RocsubTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.work = self.root / "workspace"
        self.work.mkdir()
        self.docs = [dict(id="1", title=None, text="малахит", metadata={"text_path": "one.md"})]
        self.opts = Namespace(mode="rocsub", guide_model="kimi", llm_model="qwen", tools=["bash"],
                              guide_steps=8, model_timeout=120, roc_iterations=2, host="127.0.0.1",
                              port=0, index_dir=self.root / "index", guide_trace=self.root / "trace.json")

    def test_merge_flattens_only_generated_files_and_preserves_originals(self):
        source = self.root / "rocsub"
        source.mkdir()
        self.docs.append(dict(id="2", title=None, text="original",
                              metadata={"text_path": "autosummary_topic.md"}))
        summaries = [dict(id=str(i), title=None, text=name,
                          metadata={"generated_by": "rocsub", "text_path": name})
                     for i, name in enumerate(("a/topic.md", "b/topic.md", "autosummary_c.md"), 3)]
        write_documents(source, summaries, document_paths(summaries), mode="x")
        (source / "docs/extra.md").write_text("unlisted")
        (source / "llms.txt").write_text("guide")
        manifest = create_manifest("2", {}, self.docs)
        (source / "manifest.json").write_text(json.dumps(dict(manifest, roc_documents=3)))
        (source / ".done").touch()
        merged, guide = merge_rocsub(source, self.docs, document_paths(self.docs), manifest)
        self.assertEqual(manifest["index_sources"], {"roc+": manifest["index_id"]})
        self.assertEqual(guide, "guide")
        self.assertEqual(document_paths(merged), [
            "docs/one.md", "docs/autosummary_topic.md", "docs/autosummary_2_topic.md",
            "docs/autosummary_3_topic.md", "docs/autosummary_c.md",
        ])
        self.assertEqual(merged[2]["metadata"]["rocsub_path"], "a/topic.md")
        self.assertEqual(read_documents(source), summaries)
        with self.assertRaisesRegex(ValueError, "Different corpus"):
            merge_rocsub(source, self.docs, document_paths(self.docs), {"corpus_fingerprint": "other"})

    @patch("components.retrieval.dense.DenseRetriever.embed")
    def test_agent_opens_nested_search_indexes_after_restart(self, embed):
        import numpy as np

        source = self.root / "rocsub"
        source.mkdir()
        summary = dict(id="2", title=None, text="гранат",
                       metadata={"generated_by": "rocsub", "text_path": "topic.md"})
        write_documents(source, [summary], document_paths([summary]), mode="x")
        (source / "llms.txt").write_text("guide")
        manifest = create_manifest("2", {}, self.docs, roc_documents=1,
                                   retrieval_fingerprint=retrieval_fingerprint(self.docs))
        (source / "manifest.json").write_text(json.dumps(manifest))
        (source / ".done").touch()
        opts = Namespace(
            mode="plain", host="127.0.0.1", port=0, index_dir=self.root / "combined",
            guide_model=None, guide_dir=None, rocsub_dir=source, tools=["bash"],
            embed_base_url="http://localhost/v1", embed_api_key="test", embed_model="embed",
            embed_query_prefix="", chunk_size=512, chunk_overlap=64,
        )
        embed.side_effect = [np.eye(2), np.array([[0, 1]])]
        with AgentServer(opts) as server:
            server.build(dict(documents=self.docs, params={}))
        opts.mode = "agent"
        opts.rocsub_dir = None
        opts.guide_dir = opts.dense_dir = opts.index_dir
        opts.bm25_dir = opts.index_dir / "index"
        opts.dense_top_k = 1
        self.assertFalse((opts.bm25_dir / ".done").exists())
        with patch("natural_rag.agent_sandbox.agent.Sandbox"), AgentServer(opts) as server:
            self.assertEqual(server.guide, "guide")
            hit, = server.retrieval.search("гранат")
            self.assertEqual(hit["file"], "docs/autosummary_topic.md")
            self.assertIn("bm25_score", hit)
            self.assertIn("dense_score", hit)

    def test_refresh(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        search = WorkspaceSearch(db, self.work, self.docs, {"1": "docs/one.md"})

        def files(query):
            return {p["file"] for p in search({"query": query})["passages"]}

        path = self.work / "notes"
        path.mkdir()
        file = path / "helper.md"
        file.write_text("гранат " * 900)
        self.assertEqual(files("малахит гранат"), {"docs/one.md", "/workspace/notes/helper.md"})
        file.write_text("сапфир")
        self.assertFalse(files("гранат"))
        self.assertEqual(files("сапфир"), {"/workspace/notes/helper.md"})
        file = file.rename(self.work / "new")
        self.assertEqual(files("сапфир"), {"/workspace/new"})
        file.unlink()
        (self.root / "outside").write_text("секрет")
        file.symlink_to(self.root / "outside")
        (path / "binary").write_bytes(b"\xff")
        self.assertEqual(files("секрет сапфир малахит"), {"docs/one.md"})

    def test_errors_do_not_count(self):
        agents = Mock()
        agents.run.side_effect = [APIError(502, "failure"), {"answer": " "}]
        delegate = Delegation(agents, self.opts, None, self.root)
        for args in (None, {}, {"tasks": [""]}, {"tasks": ["x"] * 11}):
            self.assertIn("error", delegate(args))
        self.assertEqual(delegate({"tasks": ["one", "two"]})["remaining"], 20)

    @patch.dict("os.environ", SANDBOXES="read,write")
    @patch("natural_rag.agent_sandbox.agent.Sandbox")
    @patch("natural_rag.agent_sandbox.agent.complete")
    def test_below_target_continues_to_next_session(self, complete, connect):
        self.enterContext(patch.object(Agents, "workspace", self.work))
        self.opts.guide_steps = 2

        def write(request):
            if "reset" in request:
                return {"ok": True}
            (self.work / "README.md").write_text("progress")
            if request["args"]["command"] == "publish":
                (self.work / "llms.txt").write_text("guide")
                (self.work / "final/topic.md").write_text("answer")
            return {"exit_code": 0}

        connect.side_effect = [Mock(), Mock(side_effect=write)]
        complete.side_effect = [
            completion(("bash", {"command": "prepare"})), completion(answer="done"),
            completion(("bash", {"command": "publish"})), completion(answer="done"),
        ]
        with AgentServer(self.opts) as server:
            server.build(dict(params={}, documents=self.docs))
        self.assertEqual(read_documents(self.opts.index_dir)[0]["text"], "answer")
        for session in ("01", "02"):
            trace = self.root / "rocsub" / session / "session.json"
            self.assertEqual(json.loads(trace.read_text())["completed"], 0)

    @patch.dict("os.environ", SANDBOXES="read,write")
    @patch("natural_rag.agent_sandbox.agent.Sandbox")
    @patch("natural_rag.agent_sandbox.agent.complete")
    @patch("components.indexing.rocsub.complete")
    def test_missing_files_get_one_request_each(self, followup, complete, connect):
        self.enterContext(patch.object(Agents, "workspace", self.work))
        self.opts.guide_steps = 2

        def write(request):
            if "reset" in request:
                return {"ok": True}
            if request["args"]["command"] == "publish":
                self.assertEqual((self.work / "README.md").read_text(), "progress")
                self.assertFalse((self.work / "llms.txt").exists())
                (self.work / "final/topic.md").write_text("answer")
            return {"exit_code": 0}

        connect.side_effect = [Mock(), Mock(side_effect=write)]
        complete.side_effect = [
            completion(("bash", {"command": "prepare"})), completion(answer="first"),
            completion(("bash", {"command": "publish"})), completion(answer="second"),
        ]
        followup.side_effect = [completion(answer="progress"), completion(answer="")]
        with AgentServer(self.opts) as server:
            server.build(dict(params={}, documents=self.docs))
        self.assertEqual(followup.call_count, 2)
        prompt = complete.call_args_list[0].args[1][1]["content"]
        for text in (prompt, followup.call_args_list[0].args[1][-1]["content"]):
            self.assertIn("observed subagent problems in README.md", text)
        self.assertIn("no subdirectories", prompt)
        self.assertIn("docs/autosummary_topic.md", prompt)
        for text in (prompt, followup.call_args.args[1][-1]["content"]):
            self.assertIn("9000 Unicode characters including spaces", text)
        for call, name, answer in zip(followup.call_args_list, ("README.md", "llms.txt"),
                                      ("first", "second"), strict=True):
            model, messages, tools = call.args
            self.assertEqual(model.llm_model, "kimi")
            self.assertEqual(tools, [])
            self.assertEqual(messages[-2]["content"], answer)
            self.assertIn(f"/workspace/{name}", messages[-1]["content"])
        self.assertEqual((self.opts.index_dir / "llms.txt").read_text(), "")
        self.assertEqual(read_documents(self.opts.index_dir)[0]["text"], "answer")

    def test_invalid_export(self):
        final = self.work / "final"
        final.mkdir()
        (self.work / "llms.txt").write_text("guide")
        with self.assertRaises(APIError):
            collect_outputs(self.work, set())
        (final / "link").symlink_to(self.work / "llms.txt")
        with self.assertRaises(APIError):
            collect_outputs(self.work, set())

    @patch.dict("os.environ", SANDBOXES="read,write")
    @patch("natural_rag.agent_sandbox.agent.Sandbox")
    @patch("natural_rag.agent_sandbox.agent.complete")
    def test_sessions(self, complete, connect):
        self.enterContext(patch.object(Agents, "workspace", self.work))
        read = Mock(return_value={"ok": True})

        def write(request):
            if "reset" in request:
                return {"ok": True}
            readme = self.work / "README.md"
            if not readme.exists():
                self.assertFalse((self.work / "llms.txt").exists())
                readme.write_text("todo")
                (self.work / "helper.md").write_text("помощь")
            else:
                self.assertEqual(readme.read_text(), "todo")
                (self.work / "llms.txt").write_text("guide")
                (self.work / "final/topic.md").write_text("answer")
            return {"exit_code": 0}

        connect.side_effect = [read, Mock(side_effect=write)]
        batch = ("run_subagents", {"tasks": [str(i) for i in range(10)]})

        def model(opts, messages, tools, **kwargs):
            names = [tool["function"]["name"] for tool in tools]
            last = messages[-1]
            if opts.llm_model == "qwen":
                self.assertEqual(names, ["bash", "search"])
                if last["role"] == "user":
                    return completion(("search", {"query": "помощь"}))
                self.assertIn("/workspace/helper.md", last["content"])
                return completion(answer="found")
            self.assertEqual(names, ["bash", "search", "run_subagents"])
            if last["role"] == "user":
                if "10 more" in last["content"]:
                    return completion(batch)
                return completion(("bash", {"command": "prepare"}), ("search", {"query": "малахит"}))
            if "docs/one.md" in last["content"]:
                return completion(batch)
            return completion(answer="done")

        def with_usage(*args, **kwargs):
            return dict(model(*args, **kwargs), usage={"prompt_tokens": 10, "completion_tokens": 2})

        from inotify_simple import flags

        watcher = self.enterContext(patch("inotify_simple.INotify")).return_value.__enter__.return_value
        watcher.add_watch.return_value = 1
        watcher.read.return_value = [Namespace(wd=1, name=name, mask=flags.OPEN)
                                     for name in ("one.md", "one.md", "unrelated.md")]
        complete.side_effect = with_usage
        log = StringIO()
        with redirect_stdout(log), AgentServer(self.opts) as server:
            server.build(dict(params={}, documents=self.docs))
        lines = [line for line in log.getvalue().splitlines() if "finished" in line]
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertIn("kimi_tokens_in/out=50/10", line)
            self.assertIn("qwen_tokens_in/out=400/80", line)
            self.assertIn("opened_docs=1/1", line)
            self.assertIn("bm25_queries=21 bm25_docs=1/1", line)
            self.assertIn("subagents=20 completed=20 success=100.0%", line)
            self.assertIn("subagent_wait=", line)
        self.assertIn("final created=0", lines[0])
        self.assertIn("final created=1", lines[1])
        self.assertEqual(read.call_count, 40)
        self.assertEqual((self.opts.index_dir / "llms.txt").read_text(), "guide")
        self.assertEqual([d["text"] for d in read_documents(self.opts.index_dir)], ["answer"])
        for session in ("01", "02"):
            trace = self.root / "rocsub" / session
            self.assertEqual(json.loads((trace / "session.json").read_text())["completed"], 20)
            self.assertEqual(len(list(trace.glob("task-*.json"))), 20)
