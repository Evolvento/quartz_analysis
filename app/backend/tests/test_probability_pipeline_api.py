import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import HTTPException

from backend.app import main
from backend.app.image_io import imwrite_unicode
from backend.app.probability_io import save_response_map


class ProbabilityPipelineApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output_root = Path(self.temp.name)
        self.run_id = "probability-test"
        self.run_dir = self.output_root / self.run_id
        self.run_dir.mkdir(parents=True)

        self.image = np.full((120, 140, 3), 110, np.uint8)
        self.raw = np.zeros((120, 140), np.uint8)
        cv2.rectangle(self.raw, (20, 20), (119, 99), 255, 1)
        self.roi = np.zeros_like(self.raw)
        cv2.rectangle(self.roi, (10, 10), (129, 109), 255, -1)
        self.perimeter = np.zeros_like(self.raw)
        cv2.rectangle(self.perimeter, (10, 10), (129, 109), 255, 1)
        self.probability = np.full(self.raw.shape, 0.05, np.float32)
        self.probability[self.raw > 0] = 0.92

        imwrite_unicode(self.run_dir / "analysis_image.png", self.image)
        imwrite_unicode(self.run_dir / "raw_mask.png", self.raw)
        imwrite_unicode(self.run_dir / "current.png", self.raw)
        imwrite_unicode(self.run_dir / "analysis_roi_mask.png", self.roi)
        imwrite_unicode(self.run_dir / "analysis_roi_perimeter.png", self.perimeter)
        save_response_map(self.run_dir / "ecpn_probability.png", self.probability, self.roi)

    def tearDown(self):
        self.temp.cleanup()

    def _settings(self, operation: str) -> dict:
        return {
            "id": self.run_id,
            "operation": operation,
            "currentMaskUrl": f"/outputs/{self.run_id}/current.png",
            "micronsPerPixel": 0.5,
            "minGrainSizeUm": 0,
            "probabilityThreshold": 0.5,
        }

    def test_threshold_step_returns_probability_and_real_quality_control(self):
        with patch.object(main, "OUTPUT_DIR", self.output_root), patch.object(
            main, "_save_analysis_step"
        ):
            result = main.pipeline_step(self._settings("threshold_ecpn"))

        self.assertTrue(result["probability_url"].endswith("ecpn_probability.png"))
        self.assertEqual(result["ecpn_threshold"], 0.5)
        self.assertIn("geometry", result["quality_control"])
        self.assertNotIn("score", result["quality_control"])
        self.assertEqual(result["confidence"], {})

    def test_unreadable_current_mask_returns_not_found(self):
        (self.run_dir / "current.png").write_bytes(b"")
        with patch.object(main, "OUTPUT_DIR", self.output_root):
            with self.assertRaises(HTTPException) as raised:
                main.pipeline_step(self._settings("calculate"))

        self.assertEqual(raised.exception.status_code, 404)

    def test_high_sensitivity_keeps_more_boundaries_and_maps_to_low_threshold(self):
        high_sensitivity = self._settings("threshold_ecpn")
        high_sensitivity.pop("probabilityThreshold")
        high_sensitivity["probabilitySensitivity"] = 0.95
        strict_threshold = self._settings("threshold_ecpn")
        strict_threshold["probabilityThreshold"] = 0.95

        with patch.object(main, "OUTPUT_DIR", self.output_root), patch.object(
            main, "_save_analysis_step"
        ):
            sensitive = main.pipeline_step(high_sensitivity)
            strict = main.pipeline_step(strict_threshold)

        self.assertEqual(sensitive["ecpn_threshold"], 0.05)
        self.assertEqual(strict["ecpn_threshold"], 0.95)
        sensitive_mask = cv2.imread(str(self.output_root / sensitive["mask_url"].removeprefix("/outputs/")), 0)
        strict_mask = cv2.imread(str(self.output_root / strict["mask_url"].removeprefix("/outputs/")), 0)
        self.assertGreater(np.count_nonzero(sensitive_mask), np.count_nonzero(strict_mask))

    def test_probability_grain_map_produces_closed_calculated_result(self):
        settings = self._settings("grain_map")
        settings["grainGraphOptions"] = {"mergeThreshold": 0.48, "seedSpacingPx": 18}
        with patch.object(main, "OUTPUT_DIR", self.output_root), patch.object(
            main, "_save_analysis_step"
        ):
            result = main.pipeline_step(settings)

        self.assertTrue(result["calculated"])
        self.assertEqual(result["step_stats"]["method"], "probability_rag_union_find")
        self.assertGreaterEqual(result["step_stats"]["final_regions"], 1)
        self.assertTrue(Path(self.output_root / result["mask_url"].removeprefix("/outputs/")).exists())

    def test_pipeline_operations_remain_available_after_calculation(self):
        current_url = self._settings("calculate")["currentMaskUrl"]
        operations = ("calculate", "threshold_ecpn", "prune", "complete", "fill_small")
        results = []

        with patch.object(main, "OUTPUT_DIR", self.output_root), patch.object(
            main, "_save_analysis_step"
        ):
            for operation in operations:
                settings = self._settings(operation)
                settings["currentMaskUrl"] = current_url
                settings["pruneOptions"] = {"maxBranchLength": 10000, "thicknessPx": 1}
                settings["completionOptions"] = {
                    "thicknessPx": 1,
                    "directionalLength": 12,
                    "endpointBridgeDistance": 24,
                    "softCloseMaxSize": 12,
                }
                result = main.pipeline_step(settings)
                results.append(result)
                current_url = result["mask_url"]

        self.assertTrue(results[0]["calculated"])
        self.assertFalse(results[1]["calculated"])
        self.assertEqual([item["operation"] for item in results], list(operations))
        for result in results:
            self.assertTrue(Path(self.output_root / result["mask_url"].removeprefix("/outputs/")).is_file())

    def test_pipeline_rejects_mask_owned_by_another_analysis(self):
        foreign_dir = self.output_root / "foreign-run"
        foreign_dir.mkdir()
        imwrite_unicode(foreign_dir / "mask.png", self.raw)
        settings = self._settings("threshold_ecpn")
        settings["currentMaskUrl"] = "/outputs/foreign-run/mask.png"

        with patch.object(main, "OUTPUT_DIR", self.output_root):
            with self.assertRaises(main.HTTPException) as raised:
                main.pipeline_step(settings)

        self.assertEqual(raised.exception.status_code, 400)

    def test_manual_merge_rejects_mask_owned_by_another_analysis(self):
        foreign_dir = self.output_root / "foreign-run"
        foreign_dir.mkdir()
        imwrite_unicode(foreign_dir / "mask.png", self.raw)
        settings = {
            "id": self.run_id,
            "grainIds": [1, 2],
            "currentMaskUrl": "/outputs/foreign-run/mask.png",
            "micronsPerPixel": 0.5,
            "minGrainSizeUm": 0,
        }

        with patch.object(main, "OUTPUT_DIR", self.output_root):
            with self.assertRaises(main.HTTPException) as raised:
                main.manual_merge(settings)

        self.assertEqual(raised.exception.status_code, 400)

    def test_manual_merge_reuses_labels_saved_for_current_mask(self):
        mask_path = self.run_dir / "stable_mask.png"
        labels_path = self.run_dir / "stable_grain_labels.png"
        imwrite_unicode(mask_path, self.raw)
        labels = np.zeros((*self.raw.shape, 3), np.uint8)
        labels[30:60, 30:60, 2] = 1
        labels[60:90, 60:90, 2] = 2
        imwrite_unicode(labels_path, labels)
        settings = {
            "id": self.run_id,
            "grainIds": [1, 2],
            "currentMaskUrl": f"/outputs/{self.run_id}/stable_mask.png",
            "micronsPerPixel": 0.5,
            "minGrainSizeUm": 0,
        }
        step_result = {"operation": "manual_merge", "mask_url": "/outputs/result.png", "calculated": True}

        with patch.object(main, "OUTPUT_DIR", self.output_root), patch.object(
            main, "calculate_grain_regions", side_effect=AssertionError("saved labels must be reused")
        ), patch.object(
            main, "_merge_adjacent_grains", return_value=(self.raw.copy(), {"merged_pairs": 1})
        ) as merge, patch.object(
            main, "_write_step_result", return_value=step_result
        ), patch.object(main, "_save_analysis_step"):
            main.manual_merge(settings)

        np.testing.assert_array_equal(merge.call_args.args[1], labels)


if __name__ == "__main__":
    unittest.main()
