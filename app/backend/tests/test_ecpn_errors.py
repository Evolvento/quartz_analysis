import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend.app import ecpn


class ECPNErrorTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((32, 32, 3), 127, dtype=np.uint8)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.image_path = Path(self.temp_dir.name) / "sample.jpg"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_single_image_failure_is_explicit(self):
        segmenter = ecpn.ECPNSegmenter()
        with patch.object(ecpn, "imread_unicode", return_value=self.image.copy()), patch.object(
            segmenter, "segment_image", side_effect=RuntimeError("model unavailable")
        ):
            with self.assertRaisesRegex(ecpn.ECPNInferenceError, "model unavailable"):
                segmenter.segment(self.image_path)
        self.assertIn("model unavailable", segmenter._last_error)

    def test_empty_valid_mask_tiles_are_not_sent_to_model(self):
        segmenter = ecpn.ECPNSegmenter()
        image = np.zeros((1200, 1200, 3), dtype=np.uint8)
        valid_mask = np.zeros((1200, 1200), dtype=np.uint8)
        valid_mask[560:640, 560:640] = 255
        pad_top, pad_bottom, pad_left, pad_right = segmenter._padding_for_tiling(1200, 1200)
        total_tiles = len(segmenter._tile_positions(1200 + pad_top + pad_bottom)) * len(
            segmenter._tile_positions(1200 + pad_left + pad_right)
        )

        with patch.object(
            segmenter,
            "_predict_single_tile",
            return_value=np.zeros((segmenter.tile_size, segmenter.tile_size), dtype=np.float32),
        ) as predict:
            probability = segmenter.predict_probability_image(image, valid_mask=valid_mask)

        self.assertEqual(probability.shape, valid_mask.shape)
        self.assertGreater(predict.call_count, 0)
        self.assertLess(predict.call_count, total_tiles)

    def test_multi_image_failure_is_explicit(self):
        segmenter = ecpn.ECPNSegmenter()
        with patch.object(
            segmenter, "_predict_probability_by_strategy", side_effect=RuntimeError("invalid model")
        ):
            with self.assertRaisesRegex(ecpn.ECPNInferenceError, "invalid model"):
                segmenter.segment_images([self.image])
        self.assertIn("invalid model", segmenter._last_error)


    def test_edge_aware_merge_removes_frame_border_but_keeps_real_boundary(self):
        shape = (100, 140)
        first_mask = np.zeros(shape, dtype=np.uint8)
        first_mask[10:90, 10:90] = 255
        second_mask = np.zeros(shape, dtype=np.uint8)
        second_mask[10:90, 50:130] = 255

        first_probability = np.zeros(shape, dtype=np.float32)
        first_probability[10:90, 89] = 1.0  # false right edge of the first frame
        first_probability[30:70, 70] = 1.0  # real boundary, well inside both frames
        second_probability = np.zeros(shape, dtype=np.float32)
        second_probability[30:70, 70] = 0.8

        merged = ecpn._merge_probabilities_edge_aware(
            [first_probability, second_probability],
            [first_mask, second_mask],
        )

        self.assertLess(float(merged[50, 89]), 0.1)
        self.assertGreater(float(merged[50, 70]), 0.75)

    def test_edge_aware_merge_preserves_plain_merge_without_frame_masks(self):
        first = np.array([[0.1, 0.9]], dtype=np.float32)
        second = np.array([[0.8, 0.2]], dtype=np.float32)

        merged = ecpn._merge_probabilities_edge_aware([first, second], None)

        np.testing.assert_allclose(merged, np.array([[0.8, 0.9]], dtype=np.float32))


    def test_multi_input_groups_cover_every_image_with_seven_channel_batches(self):
        self.assertEqual(ecpn._multi_input_index_groups(7), [list(range(7))])
        self.assertEqual(
            ecpn._multi_input_index_groups(17),
            [list(range(0, 7)), list(range(7, 14)), list(range(10, 17))],
        )
        covered = set().union(*map(set, ecpn._multi_input_index_groups(360)))
        self.assertEqual(covered, set(range(360)))
        self.assertTrue(all(len(group) == 7 for group in ecpn._multi_input_index_groups(360)))

    def test_auto_strategy_uses_multi_model_from_seven_images(self):
        self.assertEqual(ecpn._auto_segmentation_strategy(6), "max_merge")
        self.assertEqual(ecpn._auto_segmentation_strategy(7), "ensemble_of_7")
        self.assertEqual(ecpn._auto_segmentation_strategy(17), "ensemble_of_7")


    def test_input_feather_removes_hard_frame_transition_and_keeps_interior(self):
        shape = (120, 180)
        first = np.zeros((*shape, 3), dtype=np.uint8)
        first[10:110, 10:110] = 240
        second = np.full((*shape, 3), 40, dtype=np.uint8)
        first_mask = np.zeros(shape, dtype=np.uint8)
        first_mask[10:110, 10:110] = 255
        second_mask = np.full(shape, 255, dtype=np.uint8)

        filled = ecpn._fill_invalid_pixels([first, second], [first_mask, second_mask])

        self.assertTrue(np.all(filled[0][60, 60] == 240))
        self.assertLess(int(filled[0][60, 109, 0]), 100)
        self.assertEqual(int(filled[0][60, 130, 0]), 40)


    def test_multi_output_suppression_removes_unsupported_contour(self):
        shape = (100, 140)
        first_mask = np.zeros(shape, dtype=np.uint8)
        first_mask[10:90, 10:90] = 255
        second_mask = np.zeros(shape, dtype=np.uint8)
        second_mask[10:90, 20:70] = 255

        confidence = ecpn._technical_frame_edge_suppression([first_mask, second_mask], shape)

        self.assertLess(float(confidence[50, 89]), 0.05)
        self.assertGreater(float(confidence[50, 50]), 0.95)

    def test_multi_output_suppression_preserves_contour_with_clean_support(self):
        shape = (100, 140)
        first_mask = np.zeros(shape, dtype=np.uint8)
        first_mask[10:90, 10:90] = 255
        second_mask = np.zeros(shape, dtype=np.uint8)
        second_mask[10:90, 50:130] = 255

        confidence = ecpn._technical_frame_edge_suppression([first_mask, second_mask], shape)
        combined = ecpn._multi_frame_supported_edge_confidence([first_mask, second_mask], shape)

        self.assertGreater(float(confidence[50, 89]), 0.95)
        self.assertGreater(float(combined[50, 89]), 0.95)
        self.assertLess(float(confidence[50, 10]), 0.05)
        self.assertLess(float(confidence[50, 129]), 0.05)


if __name__ == "__main__":
    unittest.main()
