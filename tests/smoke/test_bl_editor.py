import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

try:
    from prepare_dataset.bl_editor import create_app
except ModuleNotFoundError as exc:
    if exc.name != "flask":
        raise
    create_app = None


@unittest.skipIf(create_app is None, "Install the runner extra for the BL editor")
class EditorTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.file = root / "questions.yaml"
        self.sample = (
            "- relevant:\n  - doc_id: Page\n    loc:\n    - Quote # keep\n"
            "  - doc_id: Page\n  text: Question?\n"
        )
        self.file.write_bytes((self.sample + "- text: Other?\n").replace("\n", "\r\n").encode())
        (root / "corpus_info.yaml").write_text("- id: Page\n- id: More\n")
        (root / "docs").mkdir()
        (root / "docs/Page.md").write_text("## Section\n**Quote** here. Second: example")
        (root / "docs/More.md").write_text("Other")
        (root / "answers").mkdir()
        (root / "answers/0.json").write_text(json.dumps({
            "edited_relevant": [
                {"file": "Page.md", "loc": ["Quote", "Second: example"]},
                {"file": "More.md", "loc": ["Other"]},
            ],
            "problem": "Missing alternative",
        }))
        self.client = create_app(root, root).test_client()
        self.url = "/api/questions/0"

    def test_edit_preserves_other_blocks_and_rejected_suggestions(self):
        view = self.client.get(self.url).get_json()
        self.assertEqual(view["problem"], "Missing alternative")
        self.assertEqual(view["original"], self.sample)
        self.assertIn("Quote # keep", view["proposed"])
        sources = yaml.safe_load(view["proposed"])[0]["relevant"]
        self.assertEqual(sources[1]["loc"], ["Second: example"])
        self.assertEqual(sources[2]["doc_id"], "More")
        edit = self.sample.replace("Question?", "Edited?")
        body = {"text": edit, "revision": view["revision"]}
        self.assertEqual(self.client.post(self.url, json=body).status_code, 200)
        self.assertEqual(self.file.read_bytes(), (edit + "- text: Other?\n").replace("\n", "\r\n").encode())
        self.assertEqual(self.client.post(self.url, json=body).status_code, 409)
        updated = self.client.get(self.url).get_json()
        self.assertTrue(updated["saved"])
        self.assertEqual(updated["original"], self.sample)
        self.assertEqual(updated["current"], edit)

    def test_invalid_changes_leave_yaml_intact(self):
        original = self.file.read_bytes()
        revision = self.client.get(self.url).get_json()["revision"]
        for text in ["- text: [", "- text: A\n- text: B", "- text: A\n  text: B",
                     "- text: A\n  relevant: [{doc_id: Missing}]"]:
            response = self.client.post(self.url, json={"text": text, "revision": revision})
            self.assertEqual(response.status_code, 400)
            self.assertEqual(self.file.read_bytes(), original)

    def test_missing_locator_is_visible_and_blocks_save(self):
        self.file.write_text(self.sample.replace("Quote", "Missing"))
        view = self.client.get(self.url).get_json()
        self.assertIn("Page.md", view["missing"][0])
        self.assertIn("Missing", view["missing"][0])
        body = {"text": view["proposed"], "revision": view["revision"]}
        self.assertEqual(self.client.post(self.url, json=body).status_code, 400)
        body["text"] = body["text"].replace("Missing", "'<Section>'")
        self.assertEqual(self.client.post(self.url, json=body).status_code, 200)
