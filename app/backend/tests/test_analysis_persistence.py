import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from backend.app import main
from backend.app.database import Base, Deposit, get_or_create_deposit


class AnalysisPersistenceTests(unittest.TestCase):
    def test_deposit_insertion_tolerates_stale_lookup(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        with Session(engine) as session:
            original_id = get_or_create_deposit(session, "Example deposit").id
            session.commit()

        with Session(engine) as session, patch.object(session, "scalar", return_value=None):
            repeated = get_or_create_deposit(session, "Example deposit")
            self.assertEqual(repeated.id, original_id)
            session.commit()

        with Session(engine) as session:
            self.assertEqual(len(session.scalars(select(Deposit)).all()), 1)

    def _analysis(self):
        return SimpleNamespace(
            current_mask_url="/outputs/run/old_mask.png",
            grain_map_url="/outputs/run/old_grain_map.png",
            grain_labels_url="/outputs/run/old_grain_labels.png",
            raw_mask_url="/outputs/run/raw_mask.png",
            artifact_urls={},
            postprocess_settings={"alignment": {"ecpn_group_count": 3}},
            calibration={"segmentation_threshold": 0.5},
            metrics={"mean_um": 1.0},
            grain_summary={"grains": 2},
            classification=[],
            status="grain_map",
        )

    def _session_context(self, analysis):
        session = MagicMock()
        session.scalar.return_value = analysis
        context = MagicMock()
        context.__enter__.return_value = session
        context.__exit__.return_value = False
        return session, context

    def test_calculated_empty_result_replaces_stale_grains(self):
        analysis = self._analysis()
        analysis.classification = [{"legacy": True}]
        session, context = self._session_context(analysis)
        result = {
            "operation": "grain_map",
            "operation_label": "Карта зёрен",
            "step_id": "empty-step",
            "calculated": True,
            "mask_url": "/outputs/run/new_mask.png",
            "grain_map_url": "/outputs/run/new_grain_map.png",
            "grain_labels_url": "/outputs/run/new_grain_labels.png",
            "raw_mask_url": "/outputs/run/raw_mask.png",
            "metrics": {},
            "grain_summary": {},
            "classification": [],
            "grains": [],
            "ecpn_threshold": 0.63,
            "input_mask_url": "/outputs/run/old_mask.png",
            "applied_settings": {"min_grain_size_um": 500.0},
        }

        with patch.object(main, "SessionLocal", return_value=context), patch.object(
            main, "replace_grains"
        ) as replace:
            steps = main._save_analysis_step("run", result, "grain_map")

        replace.assert_called_once_with(session, analysis, [])
        self.assertEqual(analysis.postprocess_settings["ecpn_threshold"], 0.63)
        self.assertEqual(analysis.metrics, {})
        self.assertEqual(analysis.grain_summary, {})
        self.assertEqual(analysis.classification, [])
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["sequence"], 1)
        self.assertEqual(steps[0]["step_id"], "empty-step")
        self.assertIsNone(steps[0]["parent_step_id"])
        self.assertEqual(steps[0]["input_mask_url"], "/outputs/run/old_mask.png")
        self.assertEqual(steps[0]["output_mask_url"], "/outputs/run/new_mask.png")
        self.assertEqual(steps[0]["min_grain_size_um"], 500.0)
        self.assertTrue(steps[0]["recorded_at"].endswith("+00:00"))
        self.assertEqual(analysis.min_grain_size_um, 500.0)

    def test_saved_probability_context_prefers_latest_step_threshold(self):
        analysis = self._analysis()
        analysis.postprocess_settings["ecpn_threshold"] = 0.67
        _session, context = self._session_context(analysis)

        with patch.object(main, "SessionLocal", return_value=context):
            alignment, threshold = main._saved_probability_context("run")

        self.assertEqual(alignment, {"ecpn_group_count": 3})
        self.assertEqual(threshold, 0.67)
        self.assertEqual(main._analysis_ecpn_threshold(analysis), 0.67)


if __name__ == "__main__":
    unittest.main()
