import unittest
from unittest.mock import patch

import cv2
import numpy as np

from backend.app import ecpn
from backend.app.grain_metrics import calculate_grain_regions
from backend.app.main import _apply_manual_mask_strokes, _reliable_analysis_roi


class GrainMapBuilderTests(unittest.TestCase):
    def test_reliable_roi_requires_seven_frame_coverage(self):
        masks = [np.full((40, 50), 255, np.uint8) for _ in range(7)]
        masks[-1][:, :20] = 0
        roi = _reliable_analysis_roi(masks, (40, 50))
        self.assertEqual(int(roi[20, 5]), 0)
        self.assertEqual(int(roi[20, 35]), 255)

    def test_more_than_seven_frames_are_processed_in_seven_frame_batches(self):
        segmenter = ecpn.ECPNSegmenter()
        images = [np.zeros((32, 32, 3), np.uint8) for _ in range(8)]
        masks = [np.full((32, 32), 255, np.uint8) for _ in range(8)]
        with patch.object(
            segmenter,
            "predict_probability_multi_image",
            return_value=np.full((32, 32), 0.8, np.float32),
        ) as predict:
            result = segmenter.segment_images_detailed(images, strategy="auto", valid_masks=masks)
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(result.group_count, 2)
        self.assertIn("batches_of_7", result.source)


    def test_roi_background_is_not_rendered_as_boundary_or_grain(self):
        mask = np.zeros((100, 100), np.uint8)
        cv2.rectangle(mask, (35, 35), (65, 65), 255, 2)
        roi = np.zeros((100, 100), np.uint8)
        cv2.rectangle(roi, (10, 10), (90, 90), 255, -1)
        grains, _labels, color_map, summary = calculate_grain_regions(mask, 1.0, roi_mask=roi)
        self.assertTrue(np.all(color_map[roi == 0] == 0))
        self.assertEqual(len(grains), 2)
        self.assertEqual(summary["grains"], 2)
        self.assertEqual(summary["excluded_incomplete_edge_grains"], 0)
        self.assertEqual(summary["included_edge_grains"], 1)
        self.assertEqual(sum(bool(grain["touches_roi_edge"]) for grain in grains), 1)

    def test_manual_strokes_apply_draw_and_erase_in_order(self):
        mask = np.zeros((50, 50), np.uint8)
        cv2.line(mask, (5, 25), (45, 25), 255, 3)
        edited, stats = _apply_manual_mask_strokes(mask, [
            {"tool": "draw", "widthPx": 2, "points": [[10, 10], [40, 10]]},
            {"tool": "erase", "widthPx": 5, "points": [[25, 5], [25, 30]]},
        ])
        self.assertEqual(int(edited[10, 15]), 255)
        self.assertEqual(int(edited[10, 25]), 0)
        self.assertEqual(int(edited[25, 25]), 0)
        self.assertGreater(stats["added_pixels"], 0)
        self.assertGreater(stats["removed_pixels"], 0)


if __name__ == "__main__":
    unittest.main()
