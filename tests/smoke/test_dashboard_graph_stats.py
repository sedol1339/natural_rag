import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from natural_rag.data import RAGAnswerAndEvalsWithTrimmedAnswer
from natural_rag.dataset import RAGDataset
from natural_rag_evals.dashboard.api import run_summary
from natural_rag_evals.dashboard.discovery import load_run


class GraphStatsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name).resolve() / "config"
        self.index = self.run / "index"
        (self.index / "storage").mkdir(parents=True)
        (self.index / ".done").touch()
        self.dataset = RAGDataset(eval_class_name=RAGAnswerAndEvalsWithTrimmedAnswer.__name__, questions=[])

    def stats(self, run=None):
        return run_summary(load_run(run or self.run, self.dataset))["index"]["graph"]

    def test_graphml_cache(self):
        path = self.index / "graph_chunk_entity_relation.graphml"
        path.write_text('<graphml xmlns="http://graphml.graphdrawing.org/xmlns"><graph>'
                        '<node id="a"/><node id="b"/><edge source="a" target="b"/>'
                        '<edge source="a" target="b"/></graph></graphml>')
        expected = {"nodes": 2, "edges": 2}
        self.assertEqual(self.stats(), expected)
        cache = self.run / "graph_stats.json"
        self.assertEqual(json.loads(cache.read_text())["edges"], 2)
        with patch("natural_rag_evals.dashboard.graph_stats._count", side_effect=AssertionError):
            self.assertEqual(self.stats(), expected)
        cache.write_text("{")
        self.assertEqual(self.stats(), expected)
        path.write_text("<graphml><graph/></graphml>")
        self.assertEqual(self.stats(), {"nodes": 0, "edges": 0})
        (self.index / ".done").unlink()
        self.assertIsNone(self.stats())

    def test_shared_gml(self):
        self.assertIsNone(self.stats())
        shared = self.run.parent / "shared"
        shared.mkdir()
        (shared / "index").symlink_to("../config/index")
        path = self.index / "storage/knowledge_graph.gml"
        path.write_text("graph [\n  node [\n    id 0\n  ]\n  edge [\n    source 0\n    target 0\n  ]\n]\n")
        self.assertEqual(self.stats(shared), {"nodes": 1, "edges": 1})
        self.assertTrue((shared / "graph_stats.json").is_file())
        path.write_text("graph [\n")
        self.assertIsNone(self.stats())

    def test_igraph_parallel_edges(self):
        # Protocol 5, igraph.Graph(3, [(0, 1), (0, 1)], False).
        data = (b"\x80\x05\x8c\x06igraph\x8c\x05Graph\x93(K\x03]("
                b"K\x00K\x01\x86K\x00K\x01\x86e\x89tR.")
        path = self.index / "storage/graph.pickle"
        path.write_bytes(data)
        self.assertEqual(self.stats(), {"nodes": 3, "edges": 2})
        path.unlink()
        (self.index / "storage/graph_igraph_data.pklz").write_bytes(gzip.compress(data))
        self.assertEqual(self.stats(), {"nodes": 3, "edges": 2})
