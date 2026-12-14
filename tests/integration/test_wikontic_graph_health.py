import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import httpx


ENGINE = Path(__file__).resolve().parents[2] / "engines/wikontic"


class WikonticGraphHealthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(ENGINE), *sys.path]):
            from components import graph_health

        cls.graph_health = graph_health

    def setUp(self):
        self.collections = {
            "triplets": [[{
                "subject": "Ada", "relation": "studied", "object": "Mathematics",
                "sample_id": "aligned", "source_text_id": "full_text",
            }]],
            "initial_triplets": [
                [{"sample_id": "sample-only", "source_text_id": "0"}],
                [{"sample_id": "refined-away", "source_text_id": "full_text"}],
            ],
            "entity_aliases": [[{"label": "Ada"}, {"label": "Mathematics"}]],
            "property_aliases": [[{"label": "studied"}]],
            "filtered_triplets": [[]],
        }

        def qdrant(request):
            self.assertEqual(request.headers.get("api-key"), self.api_key)
            self.assertEqual(request.method, "POST")
            prefix = "/collections/model_1__"
            self.assertTrue(request.url.path.startswith(prefix))
            name, _, operation = request.url.path.removeprefix(prefix).partition("/")
            self.assertEqual(operation, "points/scroll")
            if name not in self.collections:
                return httpx.Response(404)
            pages = self.collections[name]
            request_body = json.loads(request.content)
            self.assertFalse(request_body["with_vector"])
            page_number = request_body.get("offset", 0)
            return httpx.Response(200, json={"result": {
                "points": [{"payload": row} for row in pages[page_number]],
                "next_page_offset": page_number + 1 if page_number + 1 < len(pages) else None,
            }})

        self.api_key = "test-key"
        real_client = httpx.Client
        mock_client = patch.object(
            httpx, "Client",
            side_effect=lambda **kwargs: real_client(transport=httpx.MockTransport(qdrant), **kwargs),
        )
        self.enterContext(mock_client)

    def test_preflight_checks_corpus_document_ids_across_scroll_pages(self):
        health = self.graph_health.collect(
            "http://qdrant.test", "model.1", api_key=self.api_key,
            expected_document_ids=["aligned", "refined-away", "missing", "sample-only"],
        )

        self.assertEqual(health.initial_triplets, 2)
        self.assertEqual(health.missing_documents, ["missing", "sample-only"])
        self.assertEqual(len(health.problems()), 1)
        self.assertIn("'missing', 'sample-only'", health.problems()[0])

    def test_legacy_validation_without_corpus_ids_and_api_key(self):
        self.api_key = None
        health = self.graph_health.collect("http://qdrant.test", "model.1")
        self.assertEqual(health.problems(), [])

        del self.collections["entity_aliases"]
        health = self.graph_health.collect("http://qdrant.test", "model.1")
        self.assertEqual(health.missing_collections, ["entity_aliases"])
        self.assertEqual(health.entity_coverage, 0)
        self.assertTrue(health.problems())
