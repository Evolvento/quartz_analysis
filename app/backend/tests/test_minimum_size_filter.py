import unittest

import cv2
import numpy as np

from backend.app.minimum_size_filter import merge_regions_below_diameter


class MinimumSizeFilterTests(unittest.TestCase):
    def _fixture(self):
        mask = np.zeros((140, 180), np.uint8)
        roi = np.full(mask.shape, 255, np.uint8)
        cv2.rectangle(mask, (0, 0), (179, 139), 255, 2)
        cv2.circle(mask, (55, 70), 6, 255, 2)
        cv2.circle(mask, (125, 70), 24, 255, 2)
        probability = np.zeros(mask.shape, np.float32)
        probability[mask > 0] = 0.8
        probability[62:79, 47:64] = 0.15
        return mask, roi, probability

    def test_small_closed_face_is_merged_but_large_face_is_preserved(self):
        mask, roi, probability = self._fixture()

        filtered, stats, removed = merge_regions_below_diameter(
            mask,
            microns_per_pixel=1.0,
            min_diameter_um=20.0,
            roi_mask=roi,
            probability_map=probability,
            boundary_thickness_px=2,
        )

        self.assertEqual(int(np.count_nonzero(filtered[61:80, 46:65])), 0)
        self.assertGreater(int(np.count_nonzero(filtered[43:98, 98:153])), 100)
        self.assertGreater(int(np.count_nonzero(filtered[[0, -1], :])), 100)
        self.assertGreaterEqual(stats["merged_small_grains"], 1)
        self.assertGreater(int(np.count_nonzero(removed)), 0)
        self.assertEqual(int(np.count_nonzero(filtered & ~mask)), 0)

    def test_zero_minimum_keeps_mask_exactly(self):
        mask, roi, probability = self._fixture()

        filtered, stats, removed = merge_regions_below_diameter(
            mask,
            microns_per_pixel=1.0,
            min_diameter_um=0.0,
            roi_mask=roi,
            probability_map=probability,
        )

        np.testing.assert_array_equal(filtered, mask)
        self.assertEqual(stats["merged_small_grains"], 0)
        self.assertEqual(int(np.count_nonzero(removed)), 0)


if __name__ == "__main__":
    unittest.main()
