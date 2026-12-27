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

    def test_range_preview_and_converted_save(self):
        root = self.file.parent
        spans = root / "spans"
        spans.mkdir()
        (spans / "original.yaml").write_text(self.sample)
        draft = self.sample.replace("Quote", "Quote <...> example")
        (spans / "astra.yaml").write_text(draft)
        (spans / "questions.yaml").write_text(draft)
        client = create_app(root, root, spans).test_client()
        view = client.get(self.url).get_json()
        self.assertEqual(view["original"], self.sample)
        self.assertEqual(view["proposed"], draft)
        preview = client.post("/api/preview", json={"text": draft}).get_json()
        self.assertEqual(preview[0]["matches"], [{"line": 2, "text": "Quote** here. Second: example"}])
        for bad in ["Quote <...> missing", "Quote <...> ", "Quote<...>example",
                    "Quote <...> here <...> example", "Quote <...>\n      example",
                    r"Quote\n <...> example", '"Quote\\n <...> example"']:
            edited = self.sample.replace("Quote", bad)
            body = {"text": edited, "revision": view["revision"]}
            self.assertEqual(client.post(self.url, json=body).status_code, 400, bad)
        edited = draft.replace("Question?", "Edited?")
        body = {"text": edited, "revision": view["revision"]}
        self.assertEqual(client.post(self.url, json=body).status_code, 200)
        self.assertEqual((spans / "questions.yaml").read_text(), edited)
        self.assertTrue(self.file.read_text().startswith(self.sample))
        self.assertEqual(client.get(self.url).get_json()["proposed"], draft)

    def test_span_yaml_layout(self):
        from prepare_dataset.bl_editor import validate
        from prepare_dataset.bl_spans import format_questions

        loc = "long quote " * 7 + "<...> " + "more words " * 6 + "end"
        source = ("- metadata: {}\n  eval_rules: {}\n  relevant:\n  - doc_id: Page\n"
                  f'    loc:\n    - "{loc}"\n  reference_answers: []\n  text: Question?\n')
        output = format_questions(source)
        self.assertLessEqual(max(map(len, output.splitlines())), 100)
        self.assertEqual(list(yaml.safe_load(output)[0]),
                         ["text", "reference_answers", "relevant", "eval_rules", "metadata"])
        self.assertEqual(validate(output, {"Page"}, True).relevant[0].loc, [loc])
        self.assertEqual(format_questions(output), output)

    def test_span_conversion(self):
        from prepare_dataset.bl_spans import bounds, encode_parts
        from natural_rag.dashboard.api import _matches
        doc = "Title\n-----\n\nBody.\n\n### Child\nMore.\n\nNext\n----\nText."
        span = bounds(doc, 0, 5)
        self.assertEqual(doc[slice(*span)], doc.split("\n\nNext")[0])
        self.assertEqual(list(encode_parts(doc, *span)), ["Title <...> More."])
        self.assertEqual(list(_matches(doc, "Title <...> More.")), [span])
        self.assertEqual(list(_matches(doc, "More. <...> Title")), [])
        self.assertEqual(bounds("A 0.5 test. Two.", 0, 3), (0, 11))
        self.assertEqual(bounds("| A | B |", 2, 3), (0, 9))
        repeated = "List\n* end\n\nOther\n* end"
        self.assertEqual(list(encode_parts(repeated, 0, len(repeated))),
                         ["List <...> * end", "Other <...> * end"])

    def test_two_adjacent_list_items_remain_readable(self):
        from prepare_dataset.bl_spans import encode, wrap_location
        first = "* Added config to let players start in The Betweenlands"
        second = "* Added config to let players always respawn in The Betweenlands instead of The Overworld"
        text = first + "\n" + second
        loc = encode(text, 0, len(text))
        self.assertEqual(loc, first + " <...> " + second)
        self.assertEqual(list(wrap_location(f'    - "{loc}"')),
                         [f'    - "{first} <...>', f'      {second}"'])

    def test_merge_gap_inclusive_and_transitive(self):
        from prepare_dataset.bl_spans import merge_spans

        spans = [(520, 530), (0, 20), (10, 12), (18, 19), (1030, 1040), (1541, 1542)]
        self.assertEqual(merge_spans(spans, 500), [(0, 1040), (1541, 1542)])
        self.assertEqual(merge_spans([(5, 6), (0, 5), (5, 7)], 0), [(0, 7)])

    def test_merge_across_duplicate_sources_only_within_question(self):
        from unittest.mock import patch
        from prepare_dataset.bl_spans import merge_questions

        original = ("- text: One\n  relevant:\n  - doc_id: Page\n    loc:\n    - Last\n"
                    "  - doc_id: Page\n    loc:\n    - First\n  - doc_id: Other\n"
                    "- text: Two\n  relevant:\n  - doc_id: Page\n    loc:\n    - First\n")
        with patch("prepare_dataset.bl_spans.document", return_value="First\n\nLast"):
            output, review, extensions = merge_questions(original, 2)
        first, second = yaml.safe_load(output)
        self.assertEqual(first["relevant"], [{"doc_id": "Page", "loc": ["First <...> Last"]},
                                             {"doc_id": "Other"}])
        self.assertEqual(second["relevant"][0]["loc"], ["First"])
        self.assertFalse(review or extensions)

    def test_repeated_last_line_does_not_truncate_merged_range(self):
        from prepare_dataset.bl_spans import encode_merged
        text = "Title\nEnd\nMiddle\nEnd\nNext row\n"
        self.assertEqual(list(encode_merged(text, [(0, 20)])), [("Title <...> Next row", (0, 29))])

    def test_alignment_unions_chains_without_transferring_unrelated_spans(self):
        from prepare_dataset.bl_spans import aligned_spans

        old = [(0, 10), (15, 20), (35, 40)]
        new = [(5, 17), (18, 30), (30, 35)]
        self.assertEqual(aligned_spans(old, new),
                         ([(0, 30), (35, 40)], [(0, 30), (30, 35)]))
        self.assertEqual(aligned_spans([(2, 5), (8, 10)], [(1, 15)]),
                         ([(1, 15)], [(1, 15)]))

    def test_alignment_orders_repeated_quotes_by_document_position(self):
        from unittest.mock import patch
        from prepare_dataset.bl_spans import span_index

        source = "- relevant: [{doc_id: Page, loc: [A, B]}]"
        with patch("prepare_dataset.bl_spans.document", return_value="A B A"):
            self.assertEqual(span_index(source)[0, "Page"], [(0, 1), (2, 3), (4, 5)])
