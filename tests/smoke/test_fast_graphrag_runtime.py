import asyncio
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch


ENGINE = Path(__file__).resolve().parents[2] / "engines/fast_graphrag"


class FastGraphRAGRuntimeTest(unittest.TestCase):
    def test_empty_embedding_batch_does_not_call_provider(self):
        with patch.object(sys, "path", [str(ENGINE), *sys.path]):
            module = runpy.run_path(str(ENGINE / "components/fast_graphrag_runtime.py"))
        service = module["AiohttpEmbeddingService"]("http://unused/v1", "key", "model", 768)

        self.assertEqual(asyncio.run(service.encode([])), [])


if __name__ == "__main__":
    unittest.main()
