import asyncio
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ENGINE = Path(__file__).resolve().parents[2] / "engines/fast_graphrag"


class FastGraphRAGRuntimeTest(unittest.TestCase):
    def test_empty_embedding_batch_does_not_call_provider(self):
        with patch.object(sys, "path", [str(ENGINE), *sys.path]):
            module = runpy.run_path(str(ENGINE / "components/fast_graphrag_runtime.py"))
        service = module["AiohttpEmbeddingService"]("http://unused/v1", "key", "model", 768)

        self.assertEqual(asyncio.run(service.encode([])), [])

    def test_indexing_progress_covers_all_documents(self):
        module = runpy.run_path(str(ENGINE / "components/fast_graphrag_pipelines.py"))
        pipeline = module["FastGraphRAGPipeline"].__new__(module["FastGraphRAGPipeline"])
        pipeline._query_open = False
        pipeline._grag = SimpleNamespace(inserted=[])
        pipeline._run = asyncio.run

        async def insert(text):
            pipeline._grag.inserted.append(text)

        pipeline._grag.async_insert = insert
        documents = [SimpleNamespace(text="first"), SimpleNamespace(text=""), SimpleNamespace(text="third")]
        with self.assertLogs(module["LOG"], level="INFO") as logs:
            pipeline.build_index(iter(documents))

        self.assertEqual(pipeline._grag.inserted, ["first", "third"])
        self.assertIn("0/3 documents (0.0%)", logs.output[0])
        self.assertIn("1/3 documents (33.3%)", logs.output[1])
        self.assertIn("2/3 documents (66.7%)", logs.output[2])
        self.assertIn("3/3 documents (100.0%)", logs.output[3])

    def test_tanswer_function_response_is_normalized(self):
        with patch.object(sys, "path", [str(ENGINE), *sys.path]):
            module = runpy.run_path(str(ENGINE / "components/fast_graphrag_runtime.py"))

        class TAnswer:
            def __init__(self, answer):
                self.answer = answer

            def model_dump_json(self):
                return json.dumps({"answer": self.answer})

        completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"name": "TAnswer", "value": "normalized"}),
        ))])
        exception = SimpleNamespace(last_completion=completion)
        result = module["_normalize_tanswer_retry"](
            exception, TAnswer, "question", "system", [{"role": "user", "content": "earlier"}],
        )

        self.assertIsNotNone(result)
        response, messages = result
        self.assertEqual(response.answer, "normalized")
        self.assertEqual(messages, [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "earlier"},
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": '{"answer": "normalized"}'},
        ])

        completion.choices[0].message.content = json.dumps({"name": "TOther", "value": "other"})
        self.assertIsNone(module["_normalize_tanswer_retry"](exception, TAnswer, "question"))


if __name__ == "__main__":
    unittest.main()
