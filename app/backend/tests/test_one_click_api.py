import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from backend.app import main
from backend.app.image_io import imwrite_unicode
from backend.app.probability_io import save_response_map


class OneClickApiTests(unittest.TestCase):
    def test_one_click_prepares_closed_mask_then_calculate_counts_edge_grains(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_root = Path(temporary)
            run_id = "one-click-api"
            run_dir = output_root / run_id
            run_dir.mkdir()
            image = np.full((128, 128, 3), 120, np.uint8)
            roi = np.zeros((128, 128), np.uint8)
            cv2.rectangle(roi, (5, 5), (122, 122), 255, -1)
            perimeter = np.zeros_like(roi)
            cv2.rectangle(perimeter, (5, 5), (122, 122), 255, 1)
            probability = np.full(roi.shape, 0.03, np.float32)
            cv2.rectangle(probability, (34, 34), (93, 93), 0.92, 3)
            probability[32:39, 61:68] = 0.0
            cv2.line(probability, (61, 36), (68, 36), 0.45, 3)
            raw = np.where(probability >= 0.3, 255, 0).astype(np.uint8)
            raw[perimeter > 0] = 255

            imwrite_unicode(run_dir / "analysis_image.png", image)
            imwrite_unicode(run_dir / "raw_mask.png", raw)
            imwrite_unicode(run_dir / "current.png", raw)
            imwrite_unicode(run_dir / "analysis_roi_mask.png", roi)
            imwrite_unicode(run_dir / "analysis_roi_perimeter.png", perimeter)
            save_response_map(run_dir / "ecpn_probability.png", probability, roi)
            settings = {
                "id": run_id,
                "operation": "one_click",
                "currentMaskUrl": f"/outputs/{run_id}/current.png",
                "micronsPerPixel": 1.0,
                "minGrainSizeUm": 0.0,
            }

            with patch.object(main, "OUTPUT_DIR", output_root), patch.object(
                main, "_save_analysis_step", return_value=[]
            ):
                prepared = main.pipeline_step(settings)
                calculated = main.pipeline_step({
                    **settings,
                    "operation": "calculate",
                    "currentMaskUrl": prepared["mask_url"],
                })

            self.assertFalse(prepared["calculated"])
            self.assertEqual(prepared["operation"], "one_click")
            self.assertEqual(prepared["step_stats"]["method"], "one_click_strong_ecpn_closed_cycles")
            self.assertEqual(prepared["step_stats"]["endpoints"], 0)
            self.assertIsNone(prepared["grain_map_url"])
            self.assertTrue((output_root / prepared["mask_url"].removeprefix("/outputs/")).is_file())
            self.assertEqual(prepared["applied_settings"]["one_click_options"]["output_line_width_px"], 3)

            self.assertTrue(calculated["calculated"])
            self.assertEqual(calculated["operation"], "calculate")
            self.assertGreaterEqual(calculated["grain_summary"]["grains"], 2)
            self.assertGreaterEqual(calculated["grain_summary"]["included_edge_grains"], 1)
            self.assertEqual(calculated["grain_summary"]["excluded_incomplete_edge_grains"], 0)
            self.assertTrue((output_root / calculated["grain_map_url"].removeprefix("/outputs/")).is_file())


if __name__ == "__main__":
    unittest.main()
