import unittest

import cv2
import numpy as np

from backend.app.quality_control import build_quality_control


class OneClickQualityControlTests(unittest.TestCase):
    def _roi_and_perimeter(self):
        roi = np.zeros((140, 140), np.uint8)
        cv2.rectangle(roi, (8, 8), (131, 131), 255, -1)
        eroded = cv2.erode(roi, np.ones((3, 3), np.uint8), iterations=3)
        perimeter = cv2.subtract(roi, eroded)
        return roi, perimeter

    def test_technical_roi_outline_is_not_counted_as_weak_ecpn_boundary(self):
        roi, perimeter = self._roi_and_perimeter()
        mask = perimeter.copy()
        cv2.rectangle(mask, (42, 42), (98, 98), 255, 3)
        probability = np.zeros(mask.shape, np.float32)
        probability[mask > 0] = 0.95
        probability[perimeter > 0] = 0.0

        result = build_quality_control(
            mask,
            probability=probability,
            roi_mask=roi,
            threshold=0.5,
            operation="one_click",
            operation_stats={"method": "one_click_strong_ecpn_closed_cycles"},
        )

        self.assertLess(result["ecpn"]["weak_boundary_pct"], 1.0)
        self.assertNotIn("weak_ecpn_boundaries", {item["code"] for item in result["issues"]})

    def test_expected_rebuild_and_partial_coverage_are_not_warnings(self):
        roi, perimeter = self._roi_and_perimeter()
        mask = perimeter.copy()
        cv2.rectangle(mask, (42, 42), (98, 98), 255, 3)
        previous = np.full(mask.shape, 255, np.uint8)
        probability = np.full(mask.shape, 0.9, np.float32)

        result = build_quality_control(
            mask,
            probability=probability,
            roi_mask=roi,
            threshold=0.5,
            previous_mask=previous,
            operation="one_click",
            operation_stats={"method": "one_click_strong_ecpn_closed_cycles"},
            grain_summary={
                "grains": 32,
                "grains_before_filter": 38,
                "rejected_small_grains": 6,
                "excluded_incomplete_edge_grains": 52,
                "min_grain_size_um": 50.0,
            },
            alignment={"analysis_roi_ratio": 0.639},
        )

        issues = {item["code"]: item for item in result["issues"]}
        self.assertNotIn("large_step_change", issues)
        self.assertEqual(issues["limited_roi_coverage"]["level"], "info")
        self.assertIn("52", issues["limited_roi_coverage"]["message"])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["geometry"]["closed_regions"], 38)
        self.assertEqual(result["geometry"]["accepted_grains"], 32)
        self.assertEqual(result["geometry"]["rejected_small_grains"], 6)


if __name__ == "__main__":
    unittest.main()
