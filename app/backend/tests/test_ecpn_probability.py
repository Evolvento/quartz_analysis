import unittest
from unittest.mock import patch

import numpy as np

from backend.app import ecpn


class ECPNProbabilityTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((32, 32, 3), 127, dtype=np.uint8)

    def test_detailed_result_keeps_float_probability_and_binary_mask(self):
        segmenter = ecpn.ECPNSegmenter()
        probability = np.full((32, 32), 0.25, dtype=np.float32)
        probability[8:24, 8:24] = 0.75

        with patch.object(segmenter, "predict_probability_image", return_value=probability):
            result = segmenter.segment_images_detailed(
                [self.image], threshold=0.5, strategy="single"
            )

        self.assertEqual(result.binary.shape, probability.shape)
        self.assertEqual(result.binary.dtype, np.uint8)
        self.assertEqual(result.probability.dtype, np.float32)
        np.testing.assert_allclose(result.probability, probability)
        self.assertEqual(int(result.binary[0, 0]), 0)
        self.assertEqual(int(result.binary[12, 12]), 255)
        self.assertIs(result.mask, result.binary)
        self.assertIsNone(result.agreement)
        self.assertIsNone(result.support_count)
        self.assertEqual(result.group_count, 1)

    def test_detailed_ensemble_streams_seven_frame_groups_and_agreement(self):
        segmenter = ecpn.ECPNSegmenter()
        images = [np.full((32, 32, 3), index, dtype=np.uint8) for index in range(17)]
        group_values = [-0.2, 0.6, 1.2]
        seen_groups = []

        def predict(group_images, valid_mask=None):
            del valid_mask
            seen_groups.append([int(image[0, 0, 0]) for image in group_images])
            value = group_values[len(seen_groups) - 1]
            return np.full((32, 32), value, dtype=np.float32)

        with patch.object(segmenter, "predict_probability_multi_image", side_effect=predict):
            result = segmenter.segment_images_detailed(
                images, threshold=0.5, strategy="ensemble_of_7"
            )

        self.assertEqual(
            seen_groups,
            [list(range(0, 7)), list(range(7, 14)), list(range(10, 17))],
        )
        self.assertEqual(result.group_count, 3)
        self.assertEqual(result.probability.dtype, np.float32)
        self.assertGreaterEqual(float(result.probability.min()), 0.0)
        self.assertLessEqual(float(result.probability.max()), 1.0)
        np.testing.assert_allclose(result.probability, 1.0)
        self.assertEqual(result.support_count.dtype, np.uint16)
        self.assertTrue(np.all(result.support_count == 2))
        self.assertEqual(result.agreement.dtype, np.float32)
        np.testing.assert_allclose(result.agreement, 2.0 / 3.0, rtol=1e-6)
        self.assertTrue(np.all(result.binary == 255))

    def test_detailed_multi_preserves_only_frame_contours_with_clean_support(self):
        segmenter = ecpn.ECPNSegmenter()
        shape = (80, 120)
        images = [np.full((*shape, 3), 100 + index, np.uint8) for index in range(7)]
        first = np.zeros(shape, np.uint8)
        first[8:72, 8:70] = 255
        supporting = np.zeros(shape, np.uint8)
        supporting[8:72, 35:112] = 255
        masks = [first, supporting] + [np.zeros(shape, np.uint8) for _ in range(5)]

        with patch.object(
            segmenter,
            "predict_probability_multi_image",
            return_value=np.ones(shape, np.float32),
        ):
            result = segmenter.segment_images_detailed(
                images,
                threshold=0.5,
                strategy="ensemble_of_7",
                valid_masks=masks,
            )

        # The right edge of the first frame is deep inside the second frame.
        self.assertGreater(float(result.probability[40, 69]), 0.95)
        self.assertEqual(int(result.binary[40, 69]), 255)
        # The left edge has no clean observation from another input frame.
        self.assertLess(float(result.probability[40, 8]), 0.05)
        self.assertEqual(int(result.binary[40, 8]), 0)
        self.assertIn("frame-contours-support-aware", result.source)

    def test_detailed_ensemble_zeros_probability_and_agreement_outside_roi(self):
        segmenter = ecpn.ECPNSegmenter()
        images = [np.full((32, 32, 3), 100, dtype=np.uint8) for _ in range(17)]
        valid = np.zeros((32, 32), dtype=np.uint8)
        valid[:, :16] = 255
        masks = [valid.copy() for _ in images]

        with patch.object(
            segmenter,
            "predict_probability_multi_image",
            return_value=np.full((32, 32), 0.9, dtype=np.float32),
        ):
            result = segmenter.segment_images_detailed(
                images,
                threshold=0.5,
                strategy="ensemble_of_7",
                valid_masks=masks,
            )

        self.assertEqual(result.group_count, 3)
        self.assertGreater(float(result.probability[16, 4]), 0.5)
        self.assertEqual(float(result.probability[16, 20]), 0.0)
        self.assertGreater(float(result.agreement[16, 4]), 0.99)
        self.assertEqual(float(result.agreement[16, 20]), 0.0)
        self.assertEqual(int(result.support_count[16, 20]), 0)


if __name__ == "__main__":
    unittest.main()
