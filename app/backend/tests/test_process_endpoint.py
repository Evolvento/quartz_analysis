import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException, UploadFile

from backend.app import main
from backend.app.ecpn import ECPNInferenceError


class ProcessEndpointTests(unittest.TestCase):
    def setUp(self):
        self.calibration = {
            "mode": "single",
            "depositName": "Test",
            "line": {"x1": 0, "x2": 10, "y1": 0, "y2": 0},
            "microns": 100,
        }

    def submit(self, body: bytes):
        with BytesIO(body) as source:
            upload = UploadFile(source, filename="sample.jpg")
            return main.process_image(json.dumps(self.calibration), image=upload, images=None, video=None)

    def test_non_finite_scale_is_rejected_before_upload(self):
        self.calibration["microns"] = "Infinity"
        with patch.object(main, "_prepare_uploaded_data") as prepare:
            with self.assertRaises(HTTPException) as raised:
                self.submit(b"not an image")

        self.assertEqual(raised.exception.status_code, 400)
        prepare.assert_not_called()

    def test_unreadable_upload_leaves_no_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            with patch.object(main, "OUTPUT_DIR", output_root):
                with self.assertRaises(HTTPException) as raised:
                    self.submit(b"not an image")

            self.assertEqual(raised.exception.status_code, 400)
            self.assertEqual(list(output_root.iterdir()), [])

    def test_inference_failure_leaves_no_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            with patch.object(main, "OUTPUT_DIR", output_root), patch.object(
                main, "_segment_prepared_images", side_effect=ECPNInferenceError("invalid model")
            ):
                with self.assertRaises(HTTPException) as raised:
                    self.submit(main.SAMPLE_IMAGE.read_bytes())

            self.assertEqual(raised.exception.status_code, 503)
            self.assertEqual(list(output_root.iterdir()), [])
