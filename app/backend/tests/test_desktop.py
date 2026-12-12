import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import desktop


class DesktopEnvironmentTests(unittest.TestCase):
    def test_custom_storage_dir_keeps_database_and_files_together(self):
        with tempfile.TemporaryDirectory() as temp:
            storage = Path(temp) / "portable-storage"
            with patch.dict(os.environ, {"STORAGE_DIR": str(storage)}, clear=False):
                os.environ.pop("DATABASE_URL", None)
                configured = desktop._configure_environment()

                self.assertEqual(configured, storage.resolve())
                self.assertEqual(Path(os.environ["STORAGE_DIR"]), storage.resolve())
                self.assertEqual(
                    os.environ["DATABASE_URL"],
                    f"sqlite:///{(storage.resolve() / 'grain_analysis.sqlite3').as_posix()}",
                )
                self.assertTrue(storage.is_dir())


if __name__ == "__main__":
    unittest.main()
