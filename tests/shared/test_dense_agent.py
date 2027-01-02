from argparse import ArgumentParser, Namespace
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

import numpy as np

from components.bm25 import BM25Server
from components.retrieval.arguments import add_dense_arguments, validate_dense_arguments
from components.retrieval.bm25 import ordered_passages
from components.retrieval.combined import CombinedRetrieval
from components.retrieval.dense import DenseRetriever
from components.dense import DenseServer
from components.agent import AgentServer, SYSTEM, THOROUGH_SEARCH


class DenseAgentTest(unittest.TestCase):
    def test_jina_prefixes_only_the_embedding_requests(self):
        parser = ArgumentParser()
        add_dense_arguments(parser)
        options = parser.parse_args([
            "--embed-model", "jina-embeddings-v5-text-nano-retrieval",
            "--embed-api-key", "test",
        ])
        options.embed_query_prefix = None
        validate_dense_arguments(parser, options)
        documents = [{"id": "1", "title": "Заголовок", "text": "Исходный текст"}]
        chunks = [{"doc_id": "1", "title": "Заголовок", "text": "Исходный текст"}]

        with TemporaryDirectory() as tmp, ExitStack() as resources:
            retriever = DenseRetriever(resources, options)
            with patch.object(retriever.embedder.embeddings, "create") as embed:
                embed.return_value = Namespace(data=[Namespace(index=0, embedding=[0, 1])])
                index = retriever.build(documents, {})
                hits = retriever.search(index, "Где ответ?", 1)
                self.assertEqual(embed.call_args_list, [
                    call(model=options.embed_model, input=["Document: Заголовок\n\nИсходный текст"],
                         encoding_format="float"),
                    call(model=options.embed_model, input=["Query: Где ответ?"], encoding_format="float"),
                ])
                self.assertEqual(hits, [{**chunks[0], "score": 1.0}])

            path = Path(tmp)
            index.save(path, build_bm25=True)
            manifest = json.loads((path / "manifest.json").read_text())
            self.assertEqual(manifest["build_settings"]["embed_document_prefix"], "Document: ")
            self.assertEqual(retriever.load(path, manifest).chunks, chunks)
            self.assertEqual(list(ordered_passages(path / "passages.sqlite3")), chunks)
            del manifest["build_settings"]["embed_document_prefix"]
            with self.assertRaisesRegex(ValueError, "Incompatible dense settings"):
                retriever.load(path, manifest)

    @patch("natural_rag.agent_sandbox.agent.Sandbox")
    @patch("natural_rag.agent_sandbox.agent.complete")
    @patch("components.retrieval.dense.DenseRetriever.embed")
    def test_dense_context_before_bash_after_restart(self, embed, complete, sandbox):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = Namespace(guide_model=None, guide_dir=None, mode="plain", roc=False, no_description=False, index_dir=root / "plain", sandbox_socket="", host="127.0.0.1",
                             port=0, tools=["bash"], max_steps=2, max_calls=1, llm_model="test",
                             dense_top_k=None, dense_dir=root / "dense", bm25_dir=None,
                             openai_api_key="test", openai_base_url="http://localhost/v1", require_first_tool=True, embed_model="embed",
                             embed_base_url="http://localhost/v1", embed_api_key="test",
                             embed_query_prefix="", chunk_size=512, chunk_overlap=64)
            docs = [dict(id=str(i), title=None, metadata={"text_path": f"sub/{i}.md"},
                         text=f"  Document {i}  ") for i in range(12)]
            embed.side_effect = [np.array([[0, 1]] * 11 + [[1, 0]]), np.array([[1, 0]])]
            with AgentServer(opts) as server:
                index = server.build(dict(documents=docs, params={}))
            with DenseServer(("127.0.0.1", 0), opts.dense_dir, opts) as server:
                server.build(dict(documents=[dict(doc, metadata={}) for doc in docs], params={}))
            opts.dense_top_k = 10
            opts.mode = "agent"
            self.assertEqual((opts.index_dir / "docs/sub/11.md").read_text(), docs[11]["text"])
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
            # The lexical match enters the candidate pool and wins after reranking.
            opts.bm25_dir = root / "bm25"
            opts.rerank_model = "reranker"
            with BM25Server(Namespace(**{**vars(opts), "index_dir": opts.bm25_dir})) as server:
                server.build(dict(documents=[dict(doc, metadata={}) for doc in docs], params={}))
            embed.side_effect = [np.array([[1, 0]])]
            with AgentServer(opts) as server, patch.object(server.agents, "run", return_value={}) as run:
                with patch("openai.OpenAI.post") as post:
                    post.side_effect = lambda path, **kw: {"results": [
                        {"index": i, "relevance_score": float(text.endswith("10"))}
                        for i, text in enumerate(kw["body"]["documents"])
                    ]}
                    result = server.answer(dict(index_id=index["index_id"], question="9 10", params={}))
                    self.assertEqual(sum(len(c.kwargs["body"]["documents"]) for c in post.call_args_list), 12)
                    # Graph engines must see the same ranked passages and source paths.
                    graph_options = Namespace(**vars(opts), plain_dir=opts.index_dir)
                    embed.side_effect = [np.array([[1, 0]])]
                    with ExitStack() as resources:
                        graph = CombinedRetrieval(resources, graph_options, server.manifest)
                        self.assertEqual(graph.search("9 10"), result["extra"]["context"])
                context = result["extra"]["context"]
                self.assertEqual(post.call_args_list[0].kwargs["body"]["documents"][0], "Document 9")
                self.assertEqual(len(context), 10)
                self.assertEqual(context[0]["file"], "docs/sub/10.md")
                self.assertIn("bm25_score", context[0])
                self.assertIn("dense_score", context[0])
                self.assertEqual(context[0]["rerank_score"], 1)
                self.assertEqual(json.loads(run.call_args.kwargs["background"][0].split("\n", 1)[1]), context)
                self.assertTrue(run.call_args.kwargs["require_first_tool"])
                self.assertEqual(run.call_args.kwargs["system"], SYSTEM)
                self.assertFalse(run.call_args.kwargs["server_tools"])
                self.assertEqual(len(server.retrieval.search_tool({"query": "Document"})["passages"]), 5)
                for args in (None, {}, {"query": " "}, {"query": "x", "top_k": True},
                             {"query": "x", "top_k": 0}, {"query": "x", "top_k": 11}):
                    self.assertIn("error", server.retrieval.search_tool(args))

            opts.thorough_search = True
            opts.require_first_tool = False
            opts.bm25_search = True
            opts.max_steps, opts.max_calls = 4, 3
            embed.side_effect = [np.array([[1, 0]])]
            sandbox.return_value.reset_mock()
            sandbox.return_value.side_effect = [{"ok": True}, {"output": docs[11]["text"]}]
            searches = [{"id": str(i), "function": {"name": "search", "arguments": json.dumps(args)}}
                        for i, args in enumerate([{"query": "absent"}, {"query": "11", "top_k": 1}], 2)]
            complete.side_effect = [{"choices": [{"message": {"tool_calls": [tool]}}]}
                                    for tool in [*searches, call]] + [{"choices": [{"message": {"content": "ok"}}]}]
            with AgentServer(opts) as server, patch.object(server.retrieval, "rerank", side_effect=lambda q, m, k: m[:k]):
                result = server.answer(dict(index_id=index["index_id"], question="9 10", params={}))
                first = complete.call_args_list[-4]
                self.assertEqual(first.args[1][0]["content"], SYSTEM + "\n" + THOROUGH_SEARCH)
                self.assertEqual(first.kwargs["tool_choice"], "auto")
                trace = result["extra"]
                self.assertEqual(trace["tools"], ["bash", "search"])
                self.assertEqual(trace["steps"][0]["tools"][0]["result"]["passages"], [])
                hit, = trace["steps"][1]["tools"][0]["result"]["passages"]
                self.assertEqual(hit["file"], "docs/sub/11.md")
                self.assertIn("bm25_score", hit)
                self.assertEqual(sandbox.return_value.call_count, 2)
                server.retrieval.rerank.assert_called_once()
                self.assertEqual(opts.tools, ["bash"])
            manifest = opts.dense_dir / "index/manifest.json"
            data = json.loads(manifest.read_text())
            data["corpus_fingerprint"] = "other"
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Different corpus"):
                AgentServer(opts)
