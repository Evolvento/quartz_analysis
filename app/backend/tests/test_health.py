import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app import main


class StubSegmenter:
    def model_diagnostics(self):
        return {
            "model_ready": False,
            "device": "cpu",
            "runtime_kind": "torch",
            "last_error": "weights missing",
        }


class HealthTests(unittest.TestCase):
    def test_health_reports_sample_and_model_state(self):
        with tempfile.TemporaryDirectory() as directory:
            sample_image = Path(directory) / "sample.jpg"
            sample_mask = Path(directory) / "mask.png"
            sample_image.write_bytes(b"image")
            sample_mask.write_bytes(b"mask")
            with patch.object(main, "SAMPLE_IMAGE", sample_image), patch.object(
                main, "SAMPLE_MASK", sample_mask
            ), patch.object(main, "get_segmenter", return_value=StubSegmenter()):
                result = main.health()
        self.assertEqual(
            result,
            {
                "ok": True,
                "sample_image": True,
                "sample_mask": True,
                "sample_ready": True,
                "model_ready": False,
                "ecpn_device": "cpu",
                "ecpn_runtime": "torch",
                "last_model_error": "weights missing",
            },
        )


if __name__ == "__main__":
    unittest.main()
