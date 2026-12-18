from contextlib import nullcontext
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, Mock, patch

import httpx

from natural_rag_evals.rest_api_rag.client import EngineClient, EngineHTTPError


ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "engines/wikontic"
DOCUMENTS = [
    {"id": "a", "title": None, "text": "Ada studied mathematics.", "metadata": {}},
    {"id": "b", "title": None, "text": "Alan studied mathematics.", "metadata": {}},
]


class WikonticAPITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(ENGINE), *sys.path]):
            module = runpy.run_path(str(ENGINE / "serve.py"), run_name="wikontic_serve_test")
        cls.server_class = module["WikonticServer"]

    def setUp(self):
        self.enterContext(patch.object(sys, "path", [str(ENGINE), *sys.path]))
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.index_dir = directory / "index"
        model_dir = directory / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        (model_dir / "model.safetensors").write_bytes(b"mock weights")
        self.settings = SimpleNamespace(
            llm_model="extraction-model", hf_model_path=model_dir, qdrant_url="http://qdrant.test",
            qdrant_api_key="local-test-key", qdrant_timeout=1,
        )
        self.collections = {}
        self.vector_sizes = {}
        self.events = []
        self.incomplete = False
        self.manifest = None
        real_client = httpx.Client
        self.enterContext(patch.object(
            httpx, "Client",
            side_effect=lambda **kwargs: real_client(transport=httpx.MockTransport(self.qdrant), **kwargs),
        ))

    def qdrant(self, request):
        self.assertEqual(request.headers.get("api-key"), self.settings.qdrant_api_key)
        path = request.url.path.strip("/").split("/")
        self.assertEqual(path[0], "collections")
        if len(path) == 1:
            self.assertEqual(request.method, "GET")
            return httpx.Response(200, json={"result": {"collections": [
                {"name": name} for name in self.collections
            ]}})
        name = path[1]
        if name not in self.collections:
            return httpx.Response(404)
        points = self.collections[name]
        if len(path) == 2:
            self.assertEqual(request.method, "GET")
            vector_name = name.rsplit("__", 1)[-1]
            return httpx.Response(200, json={"result": {
                "points_count": len(points),
                "config": {"params": {"vectors": {
                    vector_name: {"size": self.vector_sizes.get(name, 768)},
                }}},
            }})
        self.assertEqual(path[2:], ["points", "scroll"])
        self.assertEqual(request.method, "POST")
        return httpx.Response(200, json={"result": {
            "points": [{"payload": point} for point in points], "next_page_offset": None,
        }})

    def pipeline_factory(self, settings, manifest, *, building):
        self.events.append(("open", building))
        self.manifest = manifest
        pipeline = SimpleNamespace(
            close=lambda: self.events.append(("close", building)),
        )

        def build_index(documents, timer=None, resume=False):
            prefix = manifest["collection_prefix"] + "__"
            rows = list(self.collections.get(prefix + "initial_triplets", [])) if resume else []
            seen = {row["sample_id"] for row in rows}
            documents = [doc for doc in documents if doc.id not in seen]
            self.events.append(("build", [doc.id for doc in documents]))
            for doc in documents:
                measure = timer.measure(doc.id, len(doc.text)) if timer else nullcontext()
                with measure:
                    rows.append({
                        "sample_id": doc.id, "source_text_id": "full_text",
                        "subject": "Ada", "relation": "studied", "object": "Mathematics",
                    })
            if self.incomplete:
                rows.pop()
            self.collections.update({
                prefix + "triplets": rows,
                prefix + "initial_triplets": rows,
                prefix + "entity_aliases": [
                    {"label": label} for row in rows for label in (row["subject"], row["object"])
                ],
                prefix + "filtered_triplets": [],
            })
            if manifest["params"]["mode"] == "dynamic":
                self.collections[prefix + "property_aliases"] = [
                    {"label": relation} for relation in {row["relation"] for row in rows}
                ]
            else:
                self.collections[prefix + "ontology_filtered_triplets"] = []

        def generate_answer(question, sample_id=None):
            self.events.append(("answer", question, sample_id, pipeline.hop_depth))
            return "Mathematics", ["Ada — studied — Mathematics"]

        pipeline.build_index = build_index
        pipeline.generate_answer = generate_answer
        pipeline.format_supporting = lambda context: context
        return pipeline

    def create_server(self):
        return self.server_class(
            ("127.0.0.1", 0), self.index_dir, self.settings, pipeline_factory=self.pipeline_factory,
        )

    def start_server(self):
        server = self.create_server()
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        return server, thread, EngineClient(f"http://127.0.0.1:{server.server_port}")

    def stop_server(self, server, thread):
        server.shutdown()
        thread.join()
        server.server_close()

    def test_build_reopen_and_answer(self):
        server, thread, client = self.start_server()
        try:
            self.assertEqual(client.health()["state"], "empty")
            built = client.build(DOCUMENTS, {}, agent_description="Answer questions about Ada.")
            self.assertEqual(client.health()["index_id"], built["index_id"])
            self.assertEqual(built["count"], 2)
            self.assertGreater(built["index_seconds"], 0)
            self.assertNotIn("document_timings", built)
        finally:
            self.stop_server(server, thread)

        self.assertEqual(self.events, [("open", True), ("build", ["a", "b"]), ("close", True)])
        manifest = json.loads((self.index_dir / "manifest.json").read_bytes())
        self.assertEqual(manifest["document_ids"], ["a", "b"])
        self.assertEqual(manifest["collection_prefix"], f"wikontic_{built['index_id']}")
        self.assertEqual(manifest["scope"], "corpus")
        self.assertEqual(manifest["agent_description"], "Answer questions about Ada.")

        server, thread, client = self.start_server()
        try:
            self.assertEqual(client.health()["index_id"], built["index_id"])
            with self.assertRaisesRegex(EngineHTTPError, "index_id does not match"):
                client.answer("wrong", "What?", {})
            with self.assertRaisesRegex(EngineHTTPError, "unknown parameter: sample_id"):
                client.answer(built["index_id"], "What?", {"sample_id": "a"})
            with self.assertRaisesRegex(EngineHTTPError, "requires index_id, question and params"):
                client._request("POST", "/v1/answer", 1, {
                    "index_id": built["index_id"], "question": "What?", "params": {}, "gold": ["answer"],
                })
            self.assertEqual(self.events[3:], [("open", False)])
            answer = client.answer(built["index_id"], "What?", {"hop_depth": 2})
            self.assertEqual(answer, {"answer": "Mathematics", "answer_ready_at": ANY, "extra": {"context": ["Ada — studied — Mathematics"]}})
        finally:
            self.stop_server(server, thread)
        self.assertEqual(self.events[3:], [("open", False), ("answer", "What?", None, 2), ("close", False)])

        self.vector_sizes[manifest["collection_prefix"] + "__entity_aliases"] = 1
        with self.assertRaisesRegex(ValueError, "lacks the entity_aliases Contriever vector"):
            with self.create_server():
                pass

    def test_build_can_return_document_timings(self):
        server, thread, client = self.start_server()
        try:
            with self.assertRaisesRegex(EngineHTTPError, "400.*document_timings"):
                client.build(DOCUMENTS, {"document_timings": "true"})
            built = client.build(DOCUMENTS, {"document_timings": True})
            self.assertNotIn("document_timings", client.health()["params"])
        finally:
            self.stop_server(server, thread)

        timings = built["document_timings"]
        self.assertEqual([row["doc_id"] for row in timings], ["a", "b"])
        for row, doc in zip(timings, DOCUMENTS, strict=True):
            self.assertEqual(row["chars"], len(doc["text"]))
            self.assertTrue(row["ok"])
            self.assertGreaterEqual(row["seconds"], 0)
        self.assertGreaterEqual(built["index_seconds"], sum(row["seconds"] for row in timings))

    def test_rebuild_preserves_qdrant_storage(self):
        storage = self.index_dir / "qdrant_storage"
        storage.mkdir(parents=True)
        database_file = storage / "collection-data"
        database_file.write_bytes(b"persistent data")
        server, thread, client = self.start_server()
        try:
            old = client.build(DOCUMENTS, {})
            obsolete = self.index_dir / "obsolete"
            obsolete.touch()
            new = client.build(DOCUMENTS, {})
            self.assertNotEqual(new["index_id"], old["index_id"])
            self.assertFalse(obsolete.exists())
            self.assertEqual(database_file.read_bytes(), b"persistent data")
        finally:
            self.stop_server(server, thread)

    def test_incomplete_build_can_resume_with_the_same_documents(self):
        self.incomplete = True
        documents = DOCUMENTS + [{
            "id": "redirect", "title": None,
            "text": "This page has no content since it contains redirects only.", "metadata": {},
        }]
        server, thread, client = self.start_server()
        try:
            with self.assertLogs(level="ERROR"):
                with self.assertRaisesRegex(EngineHTTPError, "документы без триплетов.*'b'"):
                    client.build(documents, {})
            self.assertEqual(client.health()["state"], "empty")
            with self.assertRaisesRegex(EngineHTTPError, "already contains data"):
                client.build(documents, {})
        finally:
            self.stop_server(server, thread)
        self.assertFalse((self.index_dir / "manifest.json").exists())
        staging_path = self.index_dir / "manifest.json.tmp"
        pending = json.loads(staging_path.read_bytes())
        self.assertEqual(pending.pop("redirect_only_document_ids"), ["redirect"])
        # A staging manifest written by an older server has no redirect metadata.
        staging_path.write_text(json.dumps(pending))
        self.incomplete = False
        server, thread, client = self.start_server()
        try:
            with self.assertRaisesRegex(EngineHTTPError, "different documents or settings"):
                client.build(DOCUMENTS, {"resume": True})
            built = client.build(documents, {"resume": True})
            self.assertEqual(built["index_id"], pending["index_id"])
            self.assertEqual(built["count"], 3)
            self.assertEqual(client.health()["state"], "ready")
            self.assertEqual(self.events[-2], ("build", ["b"]))
            self.assertFalse(staging_path.exists())
        finally:
            self.stop_server(server, thread)
        with self.create_server() as server:
            self.assertEqual(server.health()["state"], "ready")

    def test_malformed_extraction_retries_in_fragments(self):
        from components.wikontic_pipeline import WikonticPipeline

        pipeline = object.__new__(WikonticPipeline)
        pipeline.extractor = SimpleNamespace(reset_error_state=Mock())
        pipeline.triplet_shape_fixes = 0
        text = "first " * 150 + "second " * 150
        triplets = [
            {"subject": label, "relation": "is", "object": "present"}
            for label in ("first", "second")
        ]
        malformed = '{"triplets": [{"subject": "first"'
        extract = Mock(side_effect=[malformed, {"triplets": [triplets[0]]}, {"triplets": [triplets[1]]}, []])
        normalized = pipeline._wrap_triplet_method(extract, retry_by_chunk=True)
        with self.assertLogs("components.wikontic_pipeline", level="WARNING"):
            result = normalized(text=text)
        self.assertEqual(result["triplets"], triplets)
        pipeline.extractor.reset_error_state.assert_called()
        self.assertTrue(all(len(call.args[0]) < len(text) for call in extract.call_args_list[1:]))

    def test_structured_build_checks_unprefixed_ontology_before_pipeline(self):
        server, thread, client = self.start_server()
        try:
            with self.assertLogs(level="ERROR"):
                with self.assertRaisesRegex(EngineHTTPError, "ontology|entity_types is missing"):
                    client.build(DOCUMENTS, {"mode": "structured"})
            self.assertEqual(self.events, [])
            self.assertEqual(client.health()["state"], "empty")

            for name in ("entity_types", "entity_type_aliases", "properties", "property_aliases"):
                self.collections[name] = [{"ontology": True}]
            client.build(DOCUMENTS, {"mode": "structured"})
            self.assertEqual(client.health()["params"]["mode"], "structured")
            self.assertNotIn(self.manifest["collection_prefix"] + "__property_aliases", self.collections)
        finally:
            self.stop_server(server, thread)
