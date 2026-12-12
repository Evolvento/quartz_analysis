import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import HTTPException

from backend.app import config, main
from backend.app.image_io import imread_unicode


class StubSegmenter:
    def __init__(self):
        self.threshold = None

    def segment(self, _path, threshold=0.5):
        self.threshold = threshold
        return np.zeros((24, 32), dtype=np.uint8), "ecpn_single_input:test"


class SampleEndpointTests(unittest.TestCase):
    def test_packaged_sample_files_are_readable(self):
        image = imread_unicode(config.SAMPLE_IMAGE, cv2.IMREAD_COLOR)
        mask = imread_unicode(config.SAMPLE_MASK, cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(image)
        self.assertIsNotNone(mask)
        self.assertEqual(image.shape[:2], mask.shape[:2])

    def test_missing_sample_returns_service_unavailable(self):
        missing = Path("missing-sample-file")
        with patch.object(main, "SAMPLE_IMAGE", missing), patch.object(main, "SAMPLE_MASK", missing):
            with self.assertRaises(HTTPException) as raised:
                main.process_sample({})
        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(raised.exception.detail["code"], "sample_data_unavailable")

    def test_sample_passes_neural_network_threshold(self):
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        segmenter = StubSegmenter()
        calibration = {
            "line": {"x1": 0, "y1": 0, "x2": 10, "y2": 0},
            "microns": 100,
            "segmentationThreshold": 0.65,
        }
        with tempfile.TemporaryDirectory() as directory, patch.object(
            main, "try_imread_unicode", return_value=image
        ), patch.object(main, "imwrite_unicode"), patch.object(
            main, "get_segmenter", return_value=segmenter
        ), patch.object(
            main, "_run_output_dir", return_value=Path(directory)
        ), patch.object(
            main,
            "_process_mask_variants",
            return_value=[{"variant_id": "test", "variant_label": "test"}],
        ), patch.object(main, "_top_level_variant_fields", return_value={}):
            result = main.process_sample(calibration)

        self.assertEqual(segmenter.threshold, 0.65)
        self.assertEqual(result["alignment"]["prepared_size"], {"width": 32, "height": 24})


if __name__ == "__main__":
    unittest.main()
