import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend.app.probability_io import (
    agreement_statistics,
    coverage_statistics,
    effective_response_map,
    load_response_map,
    save_response_map,
)


class ProbabilityIoTests(unittest.TestCase):
    def test_unreadable_response_map_is_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probability.png"
            path.write_bytes(b"not an image")
            self.assertIsNone(load_response_map(path))

    def test_uint8_png_roundtrip_and_roi_exclusion(self):
        values = np.linspace(0, 1, 100, dtype=np.float32).reshape(10, 10)
        roi = np.zeros((10, 10), np.uint8)
        roi[:, :7] = 255
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probability.png"
            save_response_map(path, values, roi)
            loaded = load_response_map(path)

        self.assertEqual(loaded.dtype, np.float32)
        self.assertLess(float(np.max(np.abs(loaded[:, :7] - values[:, :7]))), 1 / 255 + 1e-6)
        self.assertTrue(np.all(loaded[:, 7:] == 0))

    def test_manual_additions_and_removals_adjust_effective_evidence(self):
        probability = np.full((8, 8), 0.2, np.float32)
        raw = np.zeros((8, 8), np.uint8)
        raw[2, 2] = 255
        current = np.zeros_like(raw)
        current[5, 5] = 255

        effective = effective_response_map(probability, raw, current)

        self.assertEqual(float(effective[2, 2]), 0.0)
        self.assertAlmostEqual(float(effective[5, 5]), 0.78, places=6)

    def test_agreement_and_coverage_are_measurable(self):
        probability = np.zeros((6, 6), np.float32)
        probability[2:4, :] = 0.9
        agreement = np.zeros_like(probability)
        agreement[2:4, :] = 2 / 3
        stats = agreement_statistics(agreement, probability, threshold=0.5, group_count=3)
        masks = [np.full((6, 6), 255, np.uint8) for _ in range(7)]
        masks[-1][:, :2] = 0
        coverage = coverage_statistics(masks, probability.shape)

        self.assertTrue(stats["available"])
        self.assertAlmostEqual(stats["mean_support_pct"], 66.667, places=2)
        self.assertEqual(coverage["coverage_min_frames"], 6)
        self.assertEqual(coverage["coverage_mean_frames"], 6.667)
        self.assertAlmostEqual(coverage["coverage_at_least_7_ratio"], 2 / 3, places=5)


if __name__ == "__main__":
    unittest.main()
