import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from natural_rag_evals.engine_api import EngineClient, EngineHTTPError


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
            sample_units=[],
        )
        if not building and manifest["scope"] == "per_sample":
            texts = {doc["id"]: doc["text"] for doc in DOCUMENTS}
            pipeline.sample_units = [
                SimpleNamespace(
                    sample_id=sample["sample_id"], source_text_id=str(index),
                    text=texts[doc_id], doc_id=f"{sample['sample_id']}/{doc_id}",
                )
                for sample in manifest["params"]["samples"]
                for index, doc_id in enumerate(sample["document_ids"])
            ]

        def build_index(documents=None, units=None):
            if units is not None:
                pipeline.sample_units = units
                self.events.append(("build_units", [(unit.sample_id, unit.doc_id) for unit in units]))
                rows = [{"sample_id": unit.sample_id, "source_text_id": unit.source_text_id,
                         "subject": unit.text, "relation": "contains", "object": unit.doc_id}
                        for unit in units]
            else:
                self.events.append(("build", [doc.id for doc in documents]))
                rows = [{"sample_id": doc.id, "source_text_id": "full_text",
                         "subject": "Ada", "relation": "studied", "object": "Mathematics"}
                        for doc in documents]
            if self.incomplete:
                rows.pop()
            prefix = manifest["collection_prefix"] + "__"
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

        def generate_answer(question, sample_id):
            if pipeline.sample_units:
                visible = [unit for unit in pipeline.sample_units if unit.sample_id == sample_id]
                self.events.append(("answer", question, sample_id, [unit.doc_id for unit in visible]))
                unit = next(unit for unit in visible if question.removesuffix("?") in unit.text)
                return unit.text, [{
                    "sample_id": unit.sample_id, "source_text_id": unit.source_text_id,
                    "subject": unit.text, "relation": "contains", "object": unit.doc_id,
                }]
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
            built = client.build(DOCUMENTS, {})
            self.assertEqual(client.health()["index_id"], built["index_id"])
            self.assertEqual(built["count"], 2)
        finally:
            self.stop_server(server, thread)

        self.assertEqual(self.events, [("open", True), ("build", ["a", "b"]), ("close", True)])
        manifest = json.loads((self.index_dir / "manifest.json").read_bytes())
        self.assertEqual(manifest["document_ids"], ["a", "b"])
        self.assertEqual(manifest["collection_prefix"], f"wikontic_{built['index_id']}")
        self.assertEqual(manifest["scope"], "corpus")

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
            self.assertEqual(answer, {"answer": "Mathematics", "context": ["Ada — studied — Mathematics"]})
        finally:
            self.stop_server(server, thread)
        self.assertEqual(self.events[3:], [("open", False), ("answer", "What?", None, 2), ("close", False)])

        self.vector_sizes[manifest["collection_prefix"] + "__entity_aliases"] = 1
        with self.assertRaisesRegex(ValueError, "lacks the entity_aliases Contriever vector"):
            with self.create_server():
                pass

    def test_per_sample_build_reopen_and_scoped_answer(self):
        samples = [
            {"sample_id": "first", "document_ids": ["a"]},
            {"sample_id": "second", "document_ids": ["b"]},
        ]
        server, thread, client = self.start_server()
        try:
            with self.assertRaisesRegex(EngineHTTPError, "sample_id|samples"):
                client.build(DOCUMENTS, {"scope": "per_sample", "samples": []})
            built = client.build(DOCUMENTS, {"scope": "per_sample", "samples": samples})
        finally:
            self.stop_server(server, thread)
        self.assertEqual(self.events[:2], [
            ("open", True), ("build_units", [("first", "first/a"), ("second", "second/b")]),
        ])

        server, thread, client = self.start_server()
        try:
            self.assertEqual(client.health()["index_id"], built["index_id"])
            with self.assertRaisesRegex(EngineHTTPError, "sample_id"):
                client.answer(built["index_id"], "Ada?", {})
            with self.assertRaisesRegex(EngineHTTPError, "sample_id"):
                client.answer(built["index_id"], "Ada?", {"sample_id": "unknown"})
            response = client.answer(built["index_id"], "Ada?", {"sample_id": "first", "debug": True})
            self.assertEqual(response["answer"], DOCUMENTS[0]["text"])
            self.assertEqual(response["debug"]["document_ids"], ["a"])
            with self.assertRaisesRegex(EngineHTTPError, "requires index_id, question and params"):
                client._request("POST", "/v1/answer", 1, {
                    "index_id": built["index_id"], "question": "Ada?",
                    "params": {"sample_id": "first"}, "reference_answers": [DOCUMENTS[0]["text"]],
                })
        finally:
            self.stop_server(server, thread)
        self.assertIn(("answer", "Ada?", "first", ["first/a"]), self.events)
        self.assertNotIn(("answer", "Ada?", "first", ["second/b"]), self.events)

    def test_prepare_per_sample_preserves_seeded_distractors(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "params"
            command = [
                sys.executable, str(ENGINE / "prepare_per_sample.py"),
                "--dataset-path", str(ROOT / "tests/fixtures/demo"),
                "--output-dir", str(output), "--per-sample-docs", "2",
            ]
            env = dict(os.environ, PYTHONPATH=str(ROOT))
            subprocess.run(command, cwd=ROOT, env=env, check=True, capture_output=True, text=True)
            index_params = json.loads((output / "index_params.json").read_text(encoding="utf-8"))
            question_params = json.loads((output / "question_params.json").read_text(encoding="utf-8"))
            self.assertEqual(index_params["scope"], "per_sample")
            self.assertEqual([sample["document_ids"] for sample in index_params["samples"]], [
                ["observatory", "garden"], ["garden", "observatory"],
            ])
            self.assertEqual(question_params, {"0": {"sample_id": "0"}, "1": {"sample_id": "1"}})
            first = (output / "index_params.json").read_bytes()
            subprocess.run(command, cwd=ROOT, env=env, check=True, capture_output=True, text=True)
            self.assertEqual((output / "index_params.json").read_bytes(), first)

    def test_incomplete_build_cannot_publish_or_overwrite(self):
        self.incomplete = True
        server, thread, client = self.start_server()
        try:
            with self.assertLogs(level="ERROR"):
                with self.assertRaisesRegex(EngineHTTPError, "документы без триплетов.*'b'"):
                    client.build(DOCUMENTS, {})
            with self.assertRaisesRegex(EngineHTTPError, "incomplete"):
                client.health()
            with self.assertRaisesRegex(EngineHTTPError, "already contains data"):
                client.build(DOCUMENTS, {})
        finally:
            self.stop_server(server, thread)
        self.assertFalse((self.index_dir / "manifest.json").exists())
        self.assertTrue((self.index_dir / "manifest.json.tmp").exists())
        with self.assertRaisesRegex(ValueError, "incomplete or unmanaged"):
            with self.create_server():
                pass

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
