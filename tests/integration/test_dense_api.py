"""Check the real dense server against local OpenAI-compatible test endpoints."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import tempfile
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from natural_rag.rest_api_rag.client import EngineClient, EngineHTTPError


@contextmanager
def serve(server):
    with server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


class ModelHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, request, self.headers["Authorization"]))
        if self.path == "/embeddings/v1/embeddings":
            # Return rows in reverse order to exercise the API's input indices.
            data = [
                {"index": row, "embedding": [3.0, 0.0] if "obsidian" in text else [0.0, 2.0]}
                for row, text in reversed(list(enumerate(request["input"])))
            ]
            response = {"data": data}
        elif self.path == "/chat/v1/chat/completions":
            response = {"metrics": {"first_token_at": "2026-01-01T00:00:00+00:00"},
                        "choices": [{"message": {"content": "Obsidian."}}]}
        elif self.path == "/chat/v1/rerank":
            response = {"results": [
                {"index": row, "relevance_score": int(text.rsplit(" ", 1)[-1]) / 100}
                for row, text in reversed(list(enumerate(request["documents"])))
            ]}
        else:
            self.send_error(404)
            return
        body = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class DenseAPITest(unittest.TestCase):
    def test_optional_neighbor_expansion_preserves_dense_prompt_format(self):
        import numpy as np

        from components.dense import DenseServer
        from components.retrieval.dense import DenseIndex

        rank = [0, 5, 7, 9, 24, 4, 12, 13, 14, 15, 2, 3, 11, 16, 17, 18, 19, 20, 21, 22,
                1, 6, 8, 10, 23]
        expanded = rank[:10] + [1, 6, 8, 10, 23, 2, 3, 11, 16, 17]
        chunks = [
            {"doc_id": doc_id, "title": doc_id, "text": str(row)}
            for row, doc_id in enumerate(["first"] * 6 + ["middle"] * 6 + ["last"] * 13)
        ]
        scores = np.linspace(1, 0, len(rank), endpoint=False, dtype=np.float32)
        vectors = np.empty((len(rank), 2), dtype=np.float32)
        vectors[rank, 0] = scores
        vectors[rank, 1] = np.sqrt(1 - scores ** 2)
        index = DenseIndex({"index_id": "test"}, chunks, vectors)
        models = HTTPServer(("127.0.0.1", 0), ModelHandler)
        models.requests = []

        with serve(models) as model_url, tempfile.TemporaryDirectory() as temp_dir:
            settings = SimpleNamespace(
                bm25_dir=None, guide_dir=None, no_description=False, rerank_model=None, top_k=20,
                embed_base_url=f"{model_url}/embeddings/v1", embed_api_key="embed-token",
                embed_model="embedder", embed_query_prefix="",
                openai_base_url=f"{model_url}/chat/v1", openai_api_key="chat-token",
                answer_model="generator", chunk_size=128, chunk_overlap=64,
            )
            for enabled, expected in ((False, rank[:20]), (True, expanded)):
                with self.subTest(expand_neighbors=enabled):
                    if enabled:
                        settings.expand_neighbors = True
                    models.requests.clear()
                    server = DenseServer(("127.0.0.1", 0), Path(temp_dir), settings)
                    server.index = index
                    with serve(server) as url:
                        result = EngineClient(url).answer("test", "obsidian", {})
                    self.assertEqual(result["extra"]["context"], [
                        {**chunks[row], "score": float(vectors[row, 0])} for row in expected
                    ])
                    embeddings, completion = models.requests
                    self.assertEqual(embeddings[1]["input"], ["obsidian"])
                    prompt = json.loads(completion[1]["messages"][1]["content"])
                    self.assertEqual(prompt, {"question": "obsidian", "passages": [chunks[row] for row in expected]})

    def test_overlap_merging_changes_only_the_prompt_passages(self):
        from components.dense import DenseServer
        from components.retrieval.corpus import document_paths, write_documents
        from components.retrieval.models import passage_prompt_token_count
        from natural_rag.rest_api_rag.index_manifest import INDEX_DONE, create_manifest

        models = HTTPServer(("127.0.0.1", 0), ModelHandler)
        models.requests = []
        docs = [{"id": "1", "title": "Original title", "text": " 🙂abc🙂abc🙂abc ", "metadata": {}}]
        with serve(models) as model_url, tempfile.TemporaryDirectory() as temp_dir:
            address = ("127.0.0.1", 0)
            index_dir = Path(temp_dir) / "dense"
            plain = Path(temp_dir) / "plain"
            plain.mkdir()
            write_documents(plain, docs, document_paths(docs), mode="x")
            (plain / "manifest.json").write_text(json.dumps(create_manifest("test", {}, docs)), encoding="utf-8")
            (plain / INDEX_DONE).touch()
            settings = SimpleNamespace(
                bm25_dir=None, guide_dir=None, no_description=False, rerank_model=None, top_k=20,
                embed_base_url=f"{model_url}/embeddings/v1", embed_api_key="embed-token",
                embed_model="embedder", embed_query_prefix="",
                openai_base_url=f"{model_url}/chat/v1", openai_api_key="chat-token",
                answer_model="generator", chunk_size=4, chunk_overlap=1,
            )
            with serve(DenseServer(address, index_dir, settings)) as url:
                client = EngineClient(url)
                index_id = client.build(docs, {}, agent_description="scope")["index_id"]
                original = client.answer(index_id, "question", {"top_k": 2})
                original_messages = models.requests[-1][1]["messages"]
            settings.merge_overlap_from = plain
            with serve(DenseServer(address, index_dir, settings)) as url:
                client = EngineClient(url)
                actual = client.answer(index_id, "question", {"top_k": 2})
                with self.assertRaises(EngineHTTPError):
                    client.build(docs, {})
            self.assertEqual(actual["extra"]["context"], original["extra"]["context"])
            self.assertEqual(len(actual["extra"]["context"]), 2)
            messages = models.requests[-1][1]["messages"]
            prompt = json.loads(original_messages[1]["content"])
            self.assertEqual([passage["text"] for passage in prompt["passages"]], ["🙂abc", "🙂abc"])
            prompt["passages"] = [{"doc_id": "1", "title": "Original title", "text": "🙂abc🙂abc"}]
            self.assertEqual(messages[0], original_messages[0])
            self.assertEqual(json.loads(messages[1]["content"]), prompt)

            settings.merge_markdown_blocks = True
            with serve(DenseServer(address, index_dir, settings)) as url:
                completed = EngineClient(url).answer(index_id, "question", {"top_k": 2})
            completed_prompt = json.loads(models.requests[-1][1]["messages"][1]["content"])
            self.assertEqual(completed["extra"]["context"], original["extra"]["context"])
            self.assertEqual(completed_prompt["passages"], [{
                "doc_id": "1", "title": "Original title", "text": " 🙂abc🙂abc🙂abc ",
            }])

            settings.merge_markdown_blocks = False
            settings.merge_fill_candidates = 12
            models.requests.clear()
            with serve(DenseServer(address, index_dir, settings)) as url:
                filled = EngineClient(url).answer(index_id, "question", {"top_k": 2})
            self.assertEqual([path for path, _, _ in models.requests],
                             ["/embeddings/v1/embeddings", "/chat/v1/chat/completions"])
            self.assertEqual(filled["extra"]["context"][:2], original["extra"]["context"])
            self.assertEqual(filled["extra"]["context"][2], original["extra"]["context"][1])
            filled_prompt = json.loads(models.requests[-1][1]["messages"][1]["content"])
            self.assertEqual(filled_prompt["passages"], [{
                "doc_id": "1", "title": "Original title", "text": "🙂abc🙂abc🙂abc",
            }])
            self.assertLessEqual(passage_prompt_token_count("question", filled_prompt["passages"]),
                                 passage_prompt_token_count("question", original["extra"]["context"]))

            settings.merge_fill_candidates = 0
            settings.merge_doc_max_tokens = 6500
            models.requests.clear()
            with serve(DenseServer(address, index_dir, settings)) as url:
                with_docs = EngineClient(url).answer(index_id, "question", {"top_k": 2})
            self.assertEqual([path for path, _, _ in models.requests],
                             ["/embeddings/v1/embeddings", "/chat/v1/chat/completions"])
            self.assertEqual(with_docs["extra"]["context"], original["extra"]["context"])
            document_prompt = json.loads(models.requests[-1][1]["messages"][1]["content"])
            self.assertEqual(document_prompt["passages"], [{
                "doc_id": "1", "title": "Original title", "text": docs[0]["text"],
            }])

    @patch("natural_rag.agent_sandbox.agent.Sandbox")
    @patch("natural_rag.agent_sandbox.agent.complete")
    def test_guide_before_reranked_passages_after_restart(self, complete, sandbox):
        from components.agent import AgentServer
        from components.dense import DenseServer

        models = HTTPServer(("127.0.0.1", 0), ModelHandler)
        models.requests = []
        docs = [{"id": "1", "title": "", "text": "obsidian 1",
                 "metadata": {"text_path": "sub/source.txt"}}]
        call = {"id": "1", "function": {"name": "bash", "arguments": '{"command":"cat docs/sub/source.txt"}'}}
        complete.side_effect = [
            {"choices": [{"message": {"tool_calls": [call]}}]},
            {"choices": [{"message": {"content": "Corpus overview"}}]},
        ]
        sandbox.return_value.side_effect = [{"ok": True}, {"exit_code": 0, "output": "obsidian 1"}]
        with serve(models) as model_url, tempfile.TemporaryDirectory() as temp_dir:
            index_dir = Path(temp_dir) / "index"
            settings = SimpleNamespace(
                build_bm25=True,
                no_description=False, bm25_dir=None, guide_dir=None,
                embed_base_url=f"{model_url}/embeddings/v1", embed_api_key="embed-token",
                embed_model="embedder", embed_query_prefix="",
                openai_base_url=f"{model_url}/chat/v1", openai_api_key="chat-token",
                answer_model="generator", rerank_model="reranker", chunk_size=512, chunk_overlap=64,
                mode="llms", host="127.0.0.1", port=0, sandbox_socket="",
                index_dir=Path(temp_dir) / "guide",
                guide_model="moonshotai/kimi-k3", guide_steps=2, tools=["bash"],
                model_timeout=120, guide_trace=Path(temp_dir) / "llms.debug.json",
            )
            with serve(AgentServer(settings)) as url:
                client = EngineClient(url)
                self.assertTrue(client.health()["accepts_text_path"])
                client.build(docs, {}, agent_description="scope")
                self.assertEqual((settings.index_dir / "llms.txt").read_text(), "Corpus overview")
                self.assertEqual(complete.call_args_list[0].args[0].llm_model, settings.guide_model)
                self.assertIn("scope", complete.call_args_list[0].args[1][0]["content"])

            with serve(DenseServer(("127.0.0.1", 0), index_dir, settings)) as url:
                build = EngineClient(url).build([dict(docs[0], metadata={})], {}, agent_description="scope")
            settings.guide_dir = settings.index_dir
            with serve(DenseServer(("127.0.0.1", 0), index_dir, settings)) as url:
                client = EngineClient(url)
                result = client.answer(build["index_id"], "obsidian", {})
                self.assertEqual(result["extra"]["context"][0]["doc_id"], "1")
                request = models.requests[-1][1]
                self.assertEqual(request["model"], "generator")
                prompt = json.loads(request["messages"][1]["content"])
                self.assertEqual(list(prompt), ["question", "llms.txt", "passages"])
                self.assertEqual(prompt["llms.txt"], "Corpus overview")
                self.assertEqual(prompt["passages"][0]["text"], "obsidian 1")
                self.assertEqual(complete.call_count, 2)

    def test_bm25_rrf_fuses_rankings_before_reranking(self):
        from components.dense import DenseServer

        model_server = HTTPServer(("127.0.0.1", 0), ModelHandler)
        model_server.requests = []
        docs = [
            {"id": str(i), "title": "", "text": f"Candidate {i}", "metadata": {}}
            for i in range(35)
        ]
        docs[29]["text"] = "obsidian 29"
        docs[34]["text"] = "lexical lexical 34"
        question = "obsidian lexical"
        with serve(model_server) as model_url, tempfile.TemporaryDirectory() as temp_dir:
            settings = SimpleNamespace(
                build_bm25=True,
                no_description=False, bm25_dir=None, guide_dir=None,
                embed_base_url=f"{model_url}/embeddings/v1", embed_api_key="embed-token",
                embed_model="embedder", embed_query_prefix="",
                openai_base_url=f"{model_url}/chat/v1", openai_api_key="chat-token",
                answer_model="generator", rerank_model="reranker", chunk_size=512, chunk_overlap=64,
            )
            address, index_dir = ("127.0.0.1", 0), Path(temp_dir)
            with serve(DenseServer(address, index_dir, settings)) as url:
                build = EngineClient(url).build(docs, {})

            model_server.requests.clear()
            with serve(DenseServer(address, index_dir, settings)) as url:
                client = EngineClient(url)
                result = client.answer(build["index_id"], question, {"top_k": 2})
                embeds = [request["input"] for path, request, _ in model_server.requests
                          if path == "/embeddings/v1/embeddings"]
                self.assertEqual(embeds, [[question]])
                reranked = [
                    doc for path, request, _ in model_server.requests if path == "/chat/v1/rerank"
                    for doc in request["documents"]
                ]
                self.assertEqual(len(reranked), 30)
                self.assertEqual(len(set(reranked)), 30)
                self.assertEqual(reranked[0], "obsidian 29")
                self.assertIn("lexical lexical 34", reranked)
                lexical, overlap = result["extra"]["context"]
                self.assertEqual((lexical["doc_id"], overlap["doc_id"]), ("34", "29"))
                self.assertNotIn("dense_score", lexical)
                self.assertGreater(lexical["bm25_score"], 0)
                self.assertEqual(overlap["dense_score"], 1.0)
                self.assertAlmostEqual(overlap["score"], 1 / 61 + 1 / 62)

                rebuilt = client.build(docs, {})
                self.assertEqual(
                    client.answer(rebuilt["index_id"], question, {"top_k": 2})["extra"],
                    result["extra"],
                )

    def test_hybrid_reranks_100_and_sends_top_30_to_generator(self):
        from components.dense import DenseServer

        models = HTTPServer(("127.0.0.1", 0), ModelHandler)
        models.requests = []
        docs = [{"id": str(i), "title": "", "text": f"Candidate {i}", "metadata": {}}
                for i in range(101)]
        with serve(models) as model_url, tempfile.TemporaryDirectory() as temp_dir:
            settings = SimpleNamespace(
                build_bm25=True,
                no_description=False, bm25_dir=None, guide_dir=None,
                embed_base_url=f"{model_url}/embeddings/v1", embed_api_key="embed-token",
                embed_model="embedder", embed_query_prefix="",
                openai_base_url=f"{model_url}/chat/v1", openai_api_key="chat-token",
                answer_model="generator", rerank_model="reranker", chunk_size=512, chunk_overlap=64,
                rerank_candidates=100, top_k=30,
            )
            with serve(DenseServer(("127.0.0.1", 0), Path(temp_dir), settings)) as url:
                client = EngineClient(url)
                index_id = client.build(docs, {})["index_id"]
                result = client.answer(index_id, "Candidate", {})
                batches = [req["documents"] for path, req, _ in models.requests if path == "/chat/v1/rerank"]
                self.assertEqual([len(batch) for batch in batches], [4] * 25)
                prompt = json.loads(models.requests[-1][1]["messages"][1]["content"])
                expected = [str(i) for i in range(99, 69, -1)]
                self.assertEqual([item["doc_id"] for item in prompt["passages"]], expected)
                self.assertTrue(all("bm25_score" in item and "dense_score" in item
                                    for item in result["extra"]["context"]))
                override = client.answer(index_id, "Candidate", {"top_k": 2})
                self.assertEqual(override["extra"]["context"], result["extra"]["context"][:2])

    def test_rerank_merges_microbatches_before_selecting_context(self):
        from components.dense import DenseServer

        model_server = HTTPServer(("127.0.0.1", 0), ModelHandler)
        model_server.requests = []
        docs = [
            {"id": str(i), "title": "", "text": f"Candidate {i}", "metadata": {}}
            for i in range(35)
        ]
        with serve(model_server) as model_url, tempfile.TemporaryDirectory() as temp_dir:
            settings = SimpleNamespace(
                no_description=False, bm25_dir=None, guide_dir=None,
                embed_base_url=f"{model_url}/embeddings/v1", embed_api_key="embed-token",
                embed_model="embedder", embed_query_prefix="",
                openai_base_url=f"{model_url}/chat/v1", openai_api_key="chat-token",
                answer_model="generator", rerank_model="reranker", chunk_size=512, chunk_overlap=64,
            )
            server = DenseServer(("127.0.0.1", 0), Path(temp_dir), settings)
            with serve(server) as url:
                client = EngineClient(url)
                build = client.build(docs, {})
                model_server.requests.clear()
                result = client.answer(build["index_id"], "Rank the candidates", {})

        batches = [request["documents"] for path, request, key in model_server.requests
                   if path == "/chat/v1/rerank" and key == "Bearer chat-token"]
        self.assertEqual([len(batch) for batch in batches], [4] * 7 + [2])
        self.assertEqual([doc for batch in batches for doc in batch], [f"Candidate {i}" for i in range(30)])
        expected = [str(i) for i in range(29, 19, -1)]
        context = result["extra"]["context"]
        self.assertEqual([match["doc_id"] for match in context], expected)
        self.assertEqual([match["rerank_score"] for match in context], [int(i) / 100 for i in expected])
        prompt = json.loads(model_server.requests[-1][1]["messages"][1]["content"])
        self.assertEqual([passage["doc_id"] for passage in prompt["passages"]], expected)

    def test_build_retrieve_and_restart_without_reembedding(self):
        from components.dense import DenseServer
        from components.retrieval.arguments import QWEN_QUERY_PREFIX

        models = HTTPServer(("127.0.0.1", 0), ModelHandler)
        models.requests = []
        docs = [
            {"id": "irrelevant", "title": "Garden", "text": "Flowers grow here.", "metadata": {}},
            {"id": "relevant", "title": "Observatory", "text": "The floor is obsidian.", "metadata": {}},
        ]
        question = "Which floor is made of obsidian?"
        description = "You answer questions about the observatory."
        with serve(models) as model_url, tempfile.TemporaryDirectory() as temp_dir:
            settings = SimpleNamespace(
                no_description=False, bm25_dir=None, guide_dir=None,
                embed_base_url=f"{model_url}/embeddings/v1",
                embed_api_key="embed-token",
                embed_model="Qwen/Qwen3-Embedding-0.6B",
                embed_query_prefix=QWEN_QUERY_PREFIX,
                openai_base_url=f"{model_url}/chat/v1",
                openai_api_key="chat-token",
                answer_model="gpt-4o-mini",
                rerank_model=None,
                chunk_size=512,
                chunk_overlap=64,
            )
            index_dir = Path(temp_dir)
            with serve(DenseServer(("127.0.0.1", 0), index_dir, settings)) as url:
                client = EngineClient(url)
                self.assertEqual(client.health()["state"], "empty")
                with self.assertRaisesRegex(EngineHTTPError, "HTTP 400: agent_description"):
                    client.build(docs, {}, agent_description=" ")
                build = client.build(docs, {}, agent_description=description)
                self.assertEqual(build["count"], 2)
                manifest = json.loads((index_dir / "index" / "manifest.json").read_bytes())
                self.assertEqual(manifest["agent_description"], description)
                self.assertEqual(models.requests, [(
                    "/embeddings/v1/embeddings",
                    {"model": settings.embed_model, "input": [
                        "Garden\n\nFlowers grow here.", "Observatory\n\nThe floor is obsidian.",
                    ], "encoding_format": "float"},
                    "Bearer embed-token",
                )])
                first = client.answer(build["index_id"], question, {"top_k": 1})
                self.assertFalse(models.requests[2][1].get("stream"))
                self.assertNotIn("first_token_at", first)
                first.pop("answer_ready_at")
                self.assertEqual(first["answer"], "Obsidian.")
                self.assertEqual(first["extra"]["context"], [{
                    "doc_id": "relevant", "title": "Observatory",
                    "text": "The floor is obsidian.", "score": 1.0,
                }])
                self.assertEqual(models.requests[1][1]["input"], [QWEN_QUERY_PREFIX + question])
                self.assertEqual(models.requests[2][2], "Bearer chat-token")
                messages = models.requests[2][1]["messages"]
                self.assertEqual(messages[0]["role"], "system")
                self.assertTrue(messages[0]["content"].startswith(
                    description + "\n\nAnswer the question using the provided passages."
                ))
                prompt = json.loads(messages[1]["content"])
                self.assertEqual([passage["doc_id"] for passage in prompt["passages"]], ["relevant"])

            with serve(DenseServer(("127.0.0.1", 0), index_dir, settings)) as url:
                client = EngineClient(url)
                self.assertEqual(client.health()["index_id"], build["index_id"])
                self.assertEqual(len(models.requests), 3)
                with self.assertRaises(EngineHTTPError) as error:
                    client.answer("wrong-index", question, {})
                self.assertEqual(error.exception.status, 409)
                second = client.answer(build["index_id"], question, {"top_k": 1})
                second.pop("answer_ready_at")
                self.assertEqual(second, first)
                self.assertEqual(len(models.requests), 5)
                self.assertEqual(models.requests[4][1]["messages"], messages)

            settings.embed_model = "another-model"
            with self.assertRaisesRegex(ValueError, "Incompatible dense settings"):
                DenseServer(("127.0.0.1", 0), index_dir, settings)
