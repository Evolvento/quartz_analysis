import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from backend.app import main
from backend.app.image_io import imwrite_unicode
from backend.app.probability_io import save_response_map


class SavedQualityRefreshTests(unittest.TestCase):
    def test_saved_one_click_quality_is_recomputed_from_current_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_root = Path(temporary)
            run_id = "saved-one-click"
            run_dir = output_root / run_id
            run_dir.mkdir()
            roi = np.zeros((100, 100), np.uint8)
            cv2.rectangle(roi, (5, 5), (94, 94), 255, -1)
            eroded = cv2.erode(roi, np.ones((3, 3), np.uint8), iterations=3)
            perimeter = cv2.subtract(roi, eroded)
            mask = perimeter.copy()
            cv2.rectangle(mask, (30, 30), (70, 70), 255, 3)
            probability = np.zeros(mask.shape, np.float32)
            probability[mask > 0] = 0.95
            probability[perimeter > 0] = 0.0

            imwrite_unicode(run_dir / "mask.png", mask)
            imwrite_unicode(run_dir / "input.png", np.full(mask.shape, 255, np.uint8))
            imwrite_unicode(run_dir / "analysis_roi_mask.png", roi)
            save_response_map(run_dir / "ecpn_probability.png", probability, roi)
            stale = {
                "status": "warning",
                "issues": [{"code": "weak_ecpn_boundaries", "level": "warning", "message": "stale"}],
                "manual": {"added_pixels": 0},
            }
            item = SimpleNamespace(
                run_id=run_id,
                current_mask_url=f"/outputs/{run_id}/mask.png",
                artifact_urls={"probability_url": f"/outputs/{run_id}/ecpn_probability.png"},
                postprocess_settings={
                    "ecpn_threshold": 0.5,
                    "alignment": {"analysis_roi_ratio": 0.639},
                    "steps": [{
                        "operation": "one_click",
                        "input_mask_url": f"/outputs/{run_id}/input.png",
                        "stats": {"method": "one_click_strong_ecpn_closed_cycles"},
                        "quality_control": stale,
                    }],
                },
                grain_summary={
                    "grains": 1,
                    "grains_before_filter": 1,
                    "rejected_small_grains": 0,
                    "excluded_incomplete_edge_grains": 1,
                },
                calibration={"segmentation_threshold": 0.5},
                microns_per_pixel=1.0,
            )

            with patch.object(main, "OUTPUT_DIR", output_root):
                refreshed = main._refreshed_saved_quality_control(item)

            self.assertEqual(refreshed["status"], "ok")
            self.assertLess(refreshed["ecpn"]["weak_boundary_pct"], 1.0)
            self.assertEqual(refreshed["geometry"]["closed_regions"], 1)
            self.assertNotIn("weak_ecpn_boundaries", {issue["code"] for issue in refreshed["issues"]})


if __name__ == "__main__":
    unittest.main()
