import unittest

import cv2
import numpy as np

from backend.app.grain_metrics import calculate_grain_regions
from backend.app.one_click_pipeline import build_one_click_grain_map


class OneClickPipelineTests(unittest.TestCase):
    def setUp(self):
        self.roi = np.zeros((128, 128), np.uint8)
        cv2.rectangle(self.roi, (5, 5), (122, 122), 255, -1)
        eroded = cv2.erode(self.roi, np.ones((3, 3), np.uint8), iterations=1)
        self.perimeter = np.where((self.roi > 0) & (eroded == 0), 255, 0).astype(np.uint8)

    def test_one_click_closes_supported_gap_and_removes_dangling_branch(self):
        probability = np.zeros(self.roi.shape, np.float32)
        cv2.rectangle(probability, (35, 35), (92, 92), 0.92, 3)
        probability[33:39, 60:68] = 0.0
        cv2.line(probability, (60, 36), (67, 36), 0.46, 3)
        cv2.line(probability, (35, 64), (16, 64), 0.90, 3)

        result, stats = build_one_click_grain_map(
            probability,
            self.roi,
            self.perimeter,
            microns_per_pixel=1.0,
            min_grain_size_um=0.0,
        )
        grains, _labels, _grain_map, summary = calculate_grain_regions(
            result,
            1.0,
            0.0,
            roi_mask=self.roi,
        )

        self.assertEqual(stats["method"], "one_click_strong_ecpn_closed_cycles")
        self.assertEqual(stats["output_line_width_px"], 3)
        self.assertEqual(stats["endpoints"], 0)
        self.assertEqual(int(result[64, 17]), 0)
        self.assertGreaterEqual(len(grains), 1)
        self.assertGreaterEqual(summary["grains"], 1)

    def test_weak_component_without_strong_seed_is_removed(self):
        probability = np.zeros(self.roi.shape, np.float32)
        cv2.line(probability, (25, 64), (102, 64), 0.45, 3)

        result, stats = build_one_click_grain_map(
            probability,
            self.roi,
            self.perimeter,
            microns_per_pixel=1.0,
            min_grain_size_um=0.0,
        )

        self.assertEqual(stats["strong_pixels"], 0)
        self.assertGreater(stats["discarded_weak_pixels"], 0)
        self.assertEqual(int(result[64, 64]), 0)
        self.assertEqual(stats["endpoints"], 0)

    def test_saved_open_perimeter_is_repaired_from_roi(self):
        probability = np.zeros(self.roi.shape, np.float32)
        broken_perimeter = self.perimeter.copy()
        broken_perimeter[5, 40:55] = 0

        result, stats = build_one_click_grain_map(
            probability,
            self.roi,
            broken_perimeter,
            microns_per_pixel=1.0,
            min_grain_size_um=0.0,
        )

        self.assertTrue(np.all(result[5, 40:55] > 0))
        self.assertEqual(stats["endpoints"], 0)


if __name__ == "__main__":
    unittest.main()
