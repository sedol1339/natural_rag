from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from natural_rag.datasets.dataset import RAGDataset


class DatasetRevisionsTest(unittest.TestCase):
    def test_selects_one_revision_for_text_and_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'corpus_info.yaml').write_text(
                '- id: nested/history\n'
                '  source_ext: .html\n'
                '- id: static\n'
                '  source_ext: .html\n'
            )
            (root / 'questions.yaml').write_text('[]')
            files = {
                'docs/nested/history # 2019-03-31T23-59-59Z_9.md': 'older',
                'docs/nested/history # 2019-03-31T23-59-59Z_10.txt': 'end of day',
                'sources/nested/history # 2019-03-31T23-59-59Z_10.html': 'matching source',
                'docs/nested/history # 2019-04-01T00-00-00Z_11.md': 'latest',
                'docs/static.md': 'static',
                'docs/static.txt': 'fallback',
                'sources/static.html': 'static source',
            }
            for name, content in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)

            snapshot = RAGDataset.load_from_dir(
                root, load_sources=True, snapshot_date='2019-03-31',
            )
            self.assertEqual(snapshot.documents['nested/history'].text, 'end of day')
            self.assertEqual(snapshot.documents['nested/history'].source, b'matching source')

            latest = RAGDataset.load_from_dir(root, load_sources=True)
            self.assertEqual(latest.documents['nested/history'].text, 'latest')
            self.assertIsNone(latest.documents['nested/history'].source)

            early = RAGDataset.load_from_dir(
                root, load_sources=True, snapshot_date=date(2019, 3, 30),
            )
            self.assertEqual(list(early.documents), ['static'])
            self.assertEqual(early.documents['static'].text, 'static')
            self.assertEqual(early.documents['static'].source, b'static source')

            metadata = RAGDataset.load_from_dir(root, load_texts=False, load_sources=True)
            self.assertEqual(metadata.documents['nested/history'].text_path,
                             'nested/history # 2019-04-01T00-00-00Z_11.md')
            self.assertIsNone(metadata.documents['nested/history'].text)
            self.assertIsNone(metadata.documents['nested/history'].source)
