"""Pruebas de invariantes: fugas, semillas, identidad y recuperación de checkpoint."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from protocol import split_meta, read_predictions, classification_metrics


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.meta = pd.DataFrame([dict(file=f'{c}_{i}', label=c, split='test' if i >= 30 else 'train')
                                  for c in range(2) for i in range(35)])
        self.hashes = pd.DataFrame(dict(file=self.meta.file, pixel_sha256=self.meta.file))
        self.hashes.loc[0, 'pixel_sha256'] = self.hashes.loc[30, 'pixel_sha256']
        self.hashes.loc[2, 'pixel_sha256'] = self.hashes.loc[1, 'pixel_sha256']

    def test_deduplication_and_paired_splits(self):
        a = split_meta(self.meta, self.hashes, 42)
        b = split_meta(self.meta, self.hashes, 43)
        self.assertEqual(a.loc[0, 'part'], 'excluded')
        self.assertEqual(a.loc[2, 'part'], 'excluded')
        self.assertEqual(a[a.part.eq('test')].file.tolist(), b[b.part.eq('test')].file.tolist())
        self.assertFalse(a.part.equals(b.part))
        self.assertTrue(a.equals(split_meta(self.meta, self.hashes, 42)))

    def test_identity_alignment_and_missing(self):
        expected = self.meta[self.meta.split.eq('test')]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'pred.csv'
            frame = pd.DataFrame(dict(file=expected.file, y_true=expected.label, y_pred=expected.label))
            frame.iloc[::-1].to_csv(p, index=False)
            aligned = read_predictions(p, expected)
            self.assertEqual(aligned.file.tolist(), expected.file.tolist())
            frame.iloc[:-1].to_csv(p, index=False)
            with self.assertRaises(ValueError):
                read_predictions(p, expected)

    def test_conflicting_labels_are_not_resolved_arbitrarily(self):
        self.hashes.loc[40, 'pixel_sha256'] = self.hashes.loc[5, 'pixel_sha256']
        result = split_meta(self.meta, self.hashes, 42)
        self.assertTrue(result.loc[[5, 40], 'part'].eq('excluded').all())
        self.assertTrue(result.loc[[5, 40], 'exclusion_reason'].eq('conflicting_train_labels').all())


if __name__ == '__main__':
    unittest.main()
