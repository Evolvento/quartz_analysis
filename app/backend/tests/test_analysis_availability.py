import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.app import main


class AnalysisAvailabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output_root = Path(self.temp.name)
        self.run_id = "availability-test"
        self.run_dir = self.output_root / self.run_id
        self.run_dir.mkdir()
        for name in ("prepared.png", "raw.png", "current.png"):
            (self.run_dir / name).write_bytes(b"test")
        self.analysis = SimpleNamespace(
            run_id=self.run_id,
            prepared_image_url=f"/outputs/{self.run_id}/prepared.png",
            raw_mask_url=f"/outputs/{self.run_id}/raw.png",
            current_mask_url=f"/outputs/{self.run_id}/current.png",
            grain_map_url=None,
            grain_labels_url=None,
            artifact_urls={},
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_existing_analysis_artifacts_are_available(self):
        with patch.object(main, "OUTPUT_DIR", self.output_root):
            self.assertEqual(main._analysis_missing_artifacts(self.analysis), [])

    def test_missing_analysis_artifacts_are_reported(self):
        (self.run_dir / "current.png").unlink()
        with patch.object(main, "OUTPUT_DIR", self.output_root):
            missing = main._analysis_missing_artifacts(self.analysis)
        self.assertEqual(missing, ["текущая маска"])

    def test_opening_analysis_without_files_returns_gone(self):
        (self.run_dir / "current.png").unlink()
        session = MagicMock()
        session.scalar.return_value = self.analysis
        context = MagicMock()
        context.__enter__.return_value = session
        context.__exit__.return_value = False

        with patch.object(main, "OUTPUT_DIR", self.output_root), patch.object(
            main, "SessionLocal", return_value=context
        ):
            with self.assertRaises(main.HTTPException) as raised:
                main.get_analysis(self.run_id)

        self.assertEqual(raised.exception.status_code, 410)
        self.assertIn("отсутствуют", raised.exception.detail)


if __name__ == "__main__":
    unittest.main()
