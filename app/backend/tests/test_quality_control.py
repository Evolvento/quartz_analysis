import unittest

import cv2
import numpy as np

from backend.app.quality_control import build_quality_control, unavailable_quality_control


class QualityControlTests(unittest.TestCase):
    def test_reports_measured_geometry_and_probability_without_score(self):
        mask = np.zeros((100, 100), np.uint8)
        cv2.rectangle(mask, (20, 20), (80, 80), 255, 1)
        probability = np.full(mask.shape, 0.1, np.float32)
        probability[mask > 0] = 0.9
        roi = np.full(mask.shape, 255, np.uint8)

        result = build_quality_control(
            mask,
            probability=probability,
            roi_mask=roi,
            threshold=0.5,
            microns_per_pixel=0.25,
        )

        self.assertNotIn("score", result)
        self.assertEqual(result["geometry"]["open_endpoints"], 0)
        self.assertGreaterEqual(result["geometry"]["closed_regions"], 1)
        self.assertGreater(result["ecpn"]["mean_boundary_strength"], 0.85)
        self.assertEqual(result["ecpn"]["weak_boundary_pct"], 0.0)
        self.assertEqual(result["roi"]["area_um2"], 625.0)

    def test_open_line_and_missing_probability_create_clear_issues(self):
        mask = np.zeros((80, 80), np.uint8)
        cv2.line(mask, (10, 40), (70, 40), 255, 1)

        result = build_quality_control(mask)

        codes = {item["code"] for item in result["issues"]}
        self.assertIn("open_endpoints", codes)
        self.assertIn("no_closed_regions", codes)
        self.assertIn("probability_unavailable", codes)
        self.assertEqual(result["status"], "critical")

    def test_roi_perimeter_alone_is_not_counted_as_a_closed_grain(self):
        roi = np.zeros((60, 60), np.uint8)
        cv2.rectangle(roi, (8, 8), (51, 51), 255, -1)
        mask = np.zeros_like(roi)
        cv2.rectangle(mask, (8, 8), (51, 51), 255, 1)

        result = build_quality_control(mask, roi_mask=roi)

        self.assertEqual(result["geometry"]["closed_regions"], 0)
        self.assertEqual(result["roi"]["excluded_edge_grains"], 1)
        self.assertIn("no_closed_regions", {item["code"] for item in result["issues"]})

    def test_three_pixel_roi_outline_is_not_counted_as_a_closed_grain(self):
        roi = np.zeros((80, 80), np.uint8)
        cv2.rectangle(roi, (8, 8), (71, 71), 255, -1)
        eroded = cv2.erode(roi, np.ones((3, 3), np.uint8), iterations=3)
        mask = cv2.subtract(roi, eroded)

        result = build_quality_control(mask, roi_mask=roi)

        self.assertEqual(result["geometry"]["closed_regions"], 0)
        self.assertEqual(result["roi"]["excluded_edge_grains"], 1)
        self.assertIn("no_closed_regions", {item["code"] for item in result["issues"]})

    def test_closed_regions_are_not_replaced_by_size_filtered_count(self):
        mask = np.zeros((120, 160), np.uint8)
        cv2.rectangle(mask, (15, 20), (65, 80), 255, 1)
        cv2.rectangle(mask, (90, 25), (145, 90), 255, 1)

        result = build_quality_control(
            mask,
            operation="calculate",
            grain_summary={
                "grains": 1,
                "grains_before_filter": 2,
                "rejected_small_grains": 1,
                "min_grain_size_um": 150.0,
            },
        )

        self.assertEqual(result["geometry"]["closed_regions"], 2)
        self.assertEqual(result["geometry"]["accepted_grains"], 1)
        self.assertEqual(result["geometry"]["rejected_small_grains"], 1)
        self.assertEqual(result["geometry"]["min_grain_size_um"], 150.0)

    def test_closed_topology_operations_do_not_report_skeleton_artifact_endpoints(self):
        mask = np.zeros((100, 100), np.uint8)
        cv2.rectangle(mask, (15, 15), (84, 84), 255, 3)
        cv2.line(mask, (15, 50), (84, 50), 255, 3)

        result = build_quality_control(
            mask,
            operation="grain_map",
            operation_stats={"method": "probability_rag_union_find"},
        )

        self.assertEqual(result["geometry"]["open_endpoints"], 0)
        self.assertNotIn("open_endpoints", {item["code"] for item in result["issues"]})

    def test_unavailable_contract_has_all_sections_and_no_fake_percent(self):
        result = unavailable_quality_control()

        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(set(result), {"version", "status", "issues", "ecpn", "geometry", "roi", "manual"})
        self.assertNotIn("score", result)


if __name__ == "__main__":
    unittest.main()
