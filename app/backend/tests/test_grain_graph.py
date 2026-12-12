import unittest

import cv2
import numpy as np

from backend.app.grain_graph import build_probability_rag_boundaries


class ProbabilityGrainGraphTests(unittest.TestCase):
    def setUp(self):
        self.roi = np.zeros((140, 180), np.uint8)
        cv2.rectangle(self.roi, (10, 10), (169, 129), 255, -1)

    def test_strong_separator_is_preserved_as_closed_partition(self):
        probability = np.full(self.roi.shape, 0.05, np.float32)
        probability[10:130, 89:92] = 0.95

        boundary, labels, stats = build_probability_rag_boundaries(
            probability,
            self.roi,
            boundary_threshold=0.5,
            merge_threshold=0.48,
            seed_spacing_px=20,
            boundary_thickness_px=1,
        )

        self.assertGreaterEqual(stats["final_regions"], 2)
        self.assertNotEqual(int(labels[60, 50]), int(labels[60, 130]))
        self.assertGreater(int(np.count_nonzero(boundary[15:125, 87:94])), 80)
        self.assertEqual(int(np.count_nonzero(boundary[self.roi == 0])), 0)

    def test_weak_separator_is_removed_by_rag_merge(self):
        probability = np.full(self.roi.shape, 0.05, np.float32)
        probability[10:130, 89:92] = 0.30

        boundary, labels, stats = build_probability_rag_boundaries(
            probability,
            self.roi,
            boundary_threshold=0.25,
            merge_threshold=0.48,
            seed_spacing_px=20,
            boundary_thickness_px=1,
        )

        self.assertEqual(int(labels[60, 50]), int(labels[60, 130]))
        self.assertLess(int(np.count_nonzero(boundary[20:120, 87:94])), 20)
        self.assertGreater(stats["merged_edges"], 0)

    def test_roi_perimeter_is_kept_and_outside_is_excluded(self):
        probability = np.zeros(self.roi.shape, np.float32)
        boundary, labels, stats = build_probability_rag_boundaries(
            probability,
            self.roi,
            seed_spacing_px=32,
            boundary_thickness_px=1,
        )

        self.assertEqual(int(np.count_nonzero(boundary[self.roi == 0])), 0)
        self.assertGreater(int(np.count_nonzero(boundary[10, 10:170])), 100)
        self.assertEqual(int(labels[70, 90]) > 0, 1)
        self.assertEqual(stats["roi_pixels"], int(np.count_nonzero(self.roi)))


if __name__ == "__main__":
    unittest.main()
