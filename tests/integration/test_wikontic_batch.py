"""Run with engines/wikontic/.venv/bin/python -m unittest tests.integration.test_wikontic_batch."""

from importlib.util import find_spec
from pathlib import Path
import sys
from threading import Barrier, current_thread
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("wikontic"), "requires Wikontic engine dependencies")
class WikonticBatchTest(unittest.TestCase):
    def setUp(self):
        engine = Path(__file__).resolve().parents[2] / "engines/wikontic"
        with patch.object(sys, "path", [str(engine), *sys.path]):
            from components.batched_inference import BatchedInferenceWithDB
            from wikontic.utils.openai_utils import LLMTripletExtractor

        self.extractor = LLMTripletExtractor(api_key="mock")
        self.addCleanup(self.extractor.client.close)
        self.aligner = Mock()
        self.pipeline = BatchedInferenceWithDB(
            batch_size=2, extractor=self.extractor, triplets_db=Mock(), aligner=self.aligner,
        )
        self.rows = [dict(subject=name, object="exact", relation="r") for name in "abc"]
        self.extractor.extract_triplets_from_text = lambda text: {"triplets": self.rows}
        self.aligner.retrieve_similar_entity_names.return_value = ["exact"]
        self.aligner.retrieve_similar_properties.return_value = ["r"]

    def test_parallel_calls_with_ordered_writes_and_isolated_state(self):
        barrier = Barrier(2, timeout=5)
        owner = current_thread()
        events = []

        def write(entity_name, **kwargs):
            self.assertIs(current_thread(), owner)
            events.append(entity_name)

        def lookup(name, sample_id):
            self.assertIs(current_thread(), owner)
            if name == "c":
                self.assertEqual(events, ["A", "exact", "B", "exact"])
            return ["exact"]

        def refine(extractor, *, triplet, **kwargs):
            self.assertIsNot(extractor, self.extractor)
            extractor.messages.append(triplet["subject"])
            if triplet["subject"] != "c":
                barrier.wait()
            self.assertEqual(extractor.messages, [triplet["subject"]])
            return triplet["subject"].upper()

        def relation(extractor, *, triplet, **kwargs):
            self.assertTrue(triplet["subject"].isupper())
            self.assertIn(triplet["subject"], events)
            return "canonical"

        self.aligner.add_entity.side_effect = write
        self.aligner.retrieve_similar_entity_names.side_effect = lookup
        self.aligner.retrieve_similar_properties.return_value = ["canonical"]
        with patch.object(type(self.extractor), "refine_entity", refine), patch.object(
            type(self.extractor), "refine_relation_wo_entity_types", relation
        ):
            initial, final, filtered = self.pipeline.extract_triplets_and_add_to_db("doc", "src", "id")
        self.assertEqual(filtered, [])
        self.assertEqual([r["subject"] for r in initial], list("abc"))
        self.assertEqual([r["subject"] for r in final], list("ABC"))
        self.assertEqual([r["relation"] for r in final], ["canonical"] * 3)
        self.assertEqual(events, ["A", "exact", "B", "exact", "C", "exact"])
        self.assertEqual(self.extractor.messages, [])

    def test_failed_refinement_filters_only_one_row(self):
        def refine(*, triplet, **kwargs):
            if triplet["subject"] == "b":
                raise ValueError("bad reply")
            return "None"

        self.extractor.refine_entity = refine
        initial, final, filtered = self.pipeline.extract_triplets("doc", "id", "src")
        self.assertEqual([r["subject"] for r in final], ["a", "c"])
        self.assertEqual([r["exception_text"] for r in filtered], ["bad reply"])
        self.assertNotIn("exception_text", initial[1])
        self.assertEqual(self.aligner.add_property.call_count, 2)
