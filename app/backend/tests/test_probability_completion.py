import unittest

import cv2
import numpy as np

from backend.app.postprocess import complete_boundary_lines_probability


def _response_for_mask(mask: np.ndarray, value: float = 0.98) -> np.ndarray:
    response = np.zeros(mask.shape, dtype=np.float32)
    response[mask > 0] = value
    return response


class ProbabilityCompletionTests(unittest.TestCase):
    def test_weak_curved_response_restores_a_broken_boundary(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.line(mask, (8, 50), (24, 50), 255, 1)
        cv2.line(mask, (66, 50), (82, 50), 255, 1)
        original = mask.copy()
        response = _response_for_mask(mask)
        curve = []
        for x in range(24, 67):
            ratio = (x - 24) / 42.0
            curve.append((x, int(round(50 + 10 * np.sin(np.pi * ratio)))))
        curve_points = np.asarray(curve, dtype=np.int32).reshape((-1, 1, 2))
        weak_curve = np.zeros_like(mask)
        cv2.polylines(weak_curve, [curve_points], False, 255, 3, cv2.LINE_8)
        response[weak_curve > 0] = 0.62
        response[mask > 0] = 0.98

        completed, stats = complete_boundary_lines_probability(
            mask,
            response,
            thickness_px=1,
            strong_threshold=0.90,
            weak_threshold=0.75,
            max_path_distance=55,
            min_path_mean_probability=0.35,
            allow_endpoint_to_segment=False,
        )

        self.assertTrue(np.array_equal(mask, original))
        self.assertTrue(np.all(completed[original > 0] == 255))
        self.assertGreater(int(np.count_nonzero(completed[57:63, 42:49])), 0)
        self.assertEqual(stats["hysteresis_added_pixels"], 0)
        self.assertGreaterEqual(stats["endpoint_endpoint_paths"], 1)
        self.assertEqual(stats["changed_existing_pixels"], 0)

    def test_endpoint_to_segment_creates_a_real_junction(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.line(mask, (8, 50), (32, 50), 255, 1)
        cv2.line(mask, (65, 20), (65, 80), 255, 1)
        response = _response_for_mask(mask)
        response[50, 32:66] = 0.78
        response[mask > 0] = 0.98

        completed, stats = complete_boundary_lines_probability(
            mask,
            response,
            thickness_px=1,
            strong_threshold=0.90,
            weak_threshold=0.85,
            max_path_distance=40,
            min_path_mean_probability=0.50,
            allow_endpoint_to_segment=True,
        )

        self.assertTrue(np.all(completed[50, 32:66] == 255))
        self.assertGreaterEqual(stats["endpoint_segment_paths"], 1)
        self.assertEqual(stats["endpoint_endpoint_paths"], 0)

    def test_low_response_gap_is_not_invented_and_input_is_unchanged(self):
        mask = np.zeros((80, 100), dtype=np.uint8)
        cv2.line(mask, (10, 40), (30, 40), 255, 1)
        cv2.line(mask, (60, 40), (80, 40), 255, 1)
        original = mask.copy()
        response = _response_for_mask(mask)
        response[40, 31:60] = 0.02

        completed, stats = complete_boundary_lines_probability(
            mask,
            response,
            thickness_px=1,
            strong_threshold=0.90,
            weak_threshold=0.80,
            max_path_distance=40,
            min_path_mean_probability=0.25,
            allow_endpoint_to_segment=False,
        )

        self.assertTrue(np.array_equal(mask, original))
        self.assertTrue(np.array_equal(completed, original))
        self.assertEqual(stats["paths_added"], 0)
        self.assertGreaterEqual(stats["rejected_low_probability"], 1)

    def test_new_geodesic_paths_are_not_allowed_to_cross(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.line(mask, (5, 50), (30, 50), 255, 1)
        cv2.line(mask, (70, 50), (95, 50), 255, 1)
        cv2.line(mask, (50, 5), (50, 30), 255, 1)
        cv2.line(mask, (50, 70), (50, 95), 255, 1)
        response = _response_for_mask(mask)
        response[50, 30:71] = 0.82
        response[30:71, 50] = 0.82
        response[mask > 0] = 0.98

        completed, stats = complete_boundary_lines_probability(
            mask,
            response,
            thickness_px=1,
            strong_threshold=0.95,
            weak_threshold=0.90,
            max_path_distance=45,
            min_endpoint_alignment=0.90,
            min_path_mean_probability=0.60,
            allow_endpoint_to_segment=False,
        )

        horizontal_complete = bool(np.all(completed[50, 30:71] > 0))
        vertical_complete = bool(np.all(completed[30:71, 50] > 0))
        self.assertNotEqual(horizontal_complete, vertical_complete)
        self.assertEqual(stats["paths_added"], 1)
        self.assertGreaterEqual(stats["rejected_crossing"], 1)

    def test_hysteresis_is_only_a_guide_and_does_not_restore_pruned_noise(self):
        mask = np.zeros((70, 100), dtype=np.uint8)
        cv2.line(mask, (10, 25), (25, 25), 255, 1)
        response = _response_for_mask(mask)
        response[25, 26:50] = 0.45
        response[50, 60:85] = 0.45

        completed, stats = complete_boundary_lines_probability(
            mask,
            response,
            thickness_px=1,
            strong_threshold=0.80,
            weak_threshold=0.40,
            max_path_distance=0,
        )

        self.assertEqual(int(np.count_nonzero(completed[25, 26:50])), 0)
        self.assertEqual(int(np.count_nonzero(completed[50, 60:85])), 0)
        self.assertEqual(stats["hysteresis_added_pixels"], 0)
        self.assertEqual(stats["hysteresis_guide_pixels"], 24)


if __name__ == "__main__":
    unittest.main()
