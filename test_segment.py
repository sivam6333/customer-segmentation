import unittest
import numpy as np
from segment import analyze, sample


class SegmentationTests(unittest.TestCase):
    def test_known_groups(self):
        labels, centers, metrics = analyze(sample())
        self.assertEqual(len(centers), 4)
        self.assertEqual(len(labels), 360)
        self.assertGreater(metrics[:, 2].max(), .55)
        self.assertTrue(np.all(np.diff(metrics[:, 1]) <= 0))

    def test_invalid(self):
        for bad in [np.zeros((10, 2)), np.ones((5, 2)), np.full((11, 2), np.nan),
                    np.ones((11, 3)), np.full((10, 2), 105)]:
            with self.assertRaises(ValueError):
                analyze(bad)
