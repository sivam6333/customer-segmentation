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

    def test_large_sample(self):
        data = np.tile(sample(), (6, 1))
        labels, centers, metrics = analyze(data)
        self.assertEqual(len(centers), 4)
        self.assertTrue(np.isfinite(metrics).all())

    def test_file_roundtrip(self):
        import tempfile
        from pathlib import Path
        import xml.etree.ElementTree as xml
        from segment import load_csv, report
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input.csv"
            np.savetxt(path, sample(), delimiter=",", header="income,score", comments="")
            data = load_csv(path)
            report(data, root)
            xml.parse(root / "segments.svg")
            profiles = np.loadtxt(root / "profiles.csv", delimiter=",", skiprows=1)
            self.assertEqual(profiles[:, 1].sum(), len(data))
            with self.assertRaises(FileExistsError):
                report(data, root)
            for bad in ["id,name\n1,2", "income,score\n1,2,3", "income,score\nNA,2"]:
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    load_csv(path)

    def test_stability(self):
        from segment import stability
        data = sample()
        labels, _, _ = analyze(data)
        self.assertGreater(stability(data, labels), .9)

    def test_limits(self):
        for bad in [np.ones((10001, 2)), np.full((10, 2), -1), np.full((10, 2), np.inf)]:
            with self.assertRaises(ValueError):
                analyze(bad)
