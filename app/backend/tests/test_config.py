import os
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app import config


class ConfigTests(unittest.TestCase):
    def test_default_sample_files_live_inside_backend(self):
        self.assertEqual(config.SAMPLE_IMAGE.parent, config.BACKEND_DIR / "samples")
        self.assertEqual(config.SAMPLE_MASK.parent, config.BACKEND_DIR / "samples")

    def test_relative_path_setting_is_resolved_from_app(self):
        with patch.dict(os.environ, {"CODEX_TEST_PATH": "runtime/example"}):
            result = config._path_setting("CODEX_TEST_PATH", Path("unused"))
        self.assertEqual(result, (config.APP_DIR / "runtime/example").resolve())


if __name__ == "__main__":
    unittest.main()
