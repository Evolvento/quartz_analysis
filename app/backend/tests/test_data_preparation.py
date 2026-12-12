import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend.app.data_preparation import (
    _affine_rotation_deg,
    _composite_valid_pixels,
    _estimate_video_optical_flow_step,
    prepare_images,
    prepare_video,
)


def textured_image(size=256):
    image = np.zeros((size, size, 3), dtype=np.uint8)
    rng = np.random.default_rng(42)
    for _ in range(100):
        x, y = rng.integers(18, size - 18, size=2)
        color = tuple(int(value) for value in rng.integers(70, 255, size=3))
        cv2.circle(image, (int(x), int(y)), int(rng.integers(2, 7)), color, -1)
    cv2.putText(image, "ECPN", (24, size // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    return image


class DataPreparationTests(unittest.TestCase):
    def test_multi_images_are_aligned_without_rotation_checkbox(self):
        reference = textured_image()
        shifted = cv2.warpAffine(
            reference,
            np.array([[1, 0, 13], [0, 1, -9]], dtype=np.float32),
            (256, 256),
        )

        prepared = prepare_images(
            [reference, shifted],
            has_sample_rotation=False,
            alignment_strategy="union_tiles_with_valid_masks",
        )

        self.assertTrue(prepared.stats["automatic_alignment"])
        self.assertEqual(prepared.stats["registration"]["feature_registered_frames"], 1)
        matrix = prepared.stats["registration"]["frames"][1]["matrix"]
        self.assertAlmostEqual(matrix[0][2], -13, delta=2)
        self.assertAlmostEqual(matrix[1][2], 9, delta=2)
        self.assertIsNotNone(prepared.valid_masks)

    def test_none_strategy_keeps_frames_unchanged(self):
        first = np.zeros((32, 40, 3), dtype=np.uint8)
        second = np.full_like(first, 100)
        prepared = prepare_images([first, second], alignment_strategy="none")
        self.assertFalse(prepared.stats["automatic_alignment"])
        self.assertTrue(np.array_equal(prepared.images[1], second))

    def test_composite_prefers_sharper_pixels_in_overlap(self):
        sharp = np.zeros((64, 64, 3), dtype=np.uint8)
        sharp[:, 32:] = 255
        blurred = cv2.GaussianBlur(sharp, (21, 21), 8)
        masks = [np.full((64, 64), 255, dtype=np.uint8) for _ in range(2)]
        composite = _composite_valid_pixels([blurred, sharp], masks)
        sharpness = cv2.Laplacian(cv2.cvtColor(composite, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        blurred_sharpness = cv2.Laplacian(cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        self.assertGreater(sharpness, blurred_sharpness)

    def test_optical_flow_recovers_small_rotation(self):
        previous = cv2.cvtColor(textured_image(192), cv2.COLOR_BGR2GRAY)
        current = cv2.warpAffine(
            previous,
            cv2.getRotationMatrix2D((95.5, 95.5), 4.0, 1.0),
            (192, 192),
        )
        matrix, stats = _estimate_video_optical_flow_step(previous, current)
        self.assertIsNotNone(matrix)
        self.assertGreater(stats["inliers"], 20)
        self.assertAlmostEqual(abs(_affine_rotation_deg(matrix)), 4.0, delta=0.8)

    def test_video_tracking_handles_large_nonuniform_rotation(self):
        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "rotation.avi"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                30.0,
                (256, 256),
            )
            if not writer.isOpened():
                self.skipTest("MJPG video writer is unavailable")
            base = textured_image()
            for index in range(61):
                angle = 180.0 * (index / 60.0) ** 1.25
                frame = cv2.warpAffine(
                    base,
                    cv2.getRotationMatrix2D((127.5, 127.5), angle, 1.0),
                    (256, 256),
                )
                writer.write(frame)
            writer.release()

            prepared = prepare_video(video_path, 5, "union_tiles_with_valid_masks")

        tracking = prepared.stats["video_tracking"]
        self.assertEqual(len(prepared.images), 5)
        self.assertEqual(tracking["selection_method"], "uniform_rotation_with_sharpness")
        self.assertGreater(tracking["tracked_angle_span_deg"], 150.0)
        self.assertGreaterEqual(tracking["minimum_inliers"], 15)
        self.assertEqual(tracking["selected_frame_indices"], sorted(tracking["selected_frame_indices"]))

    def test_video_without_alignment_keeps_requested_frame_count_and_source_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "frames.avi"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (128, 128))
            if not writer.isOpened():
                self.skipTest("MJPG video writer is unavailable")
            for index in range(17):
                writer.write(np.full((128, 128, 3), index * 10, dtype=np.uint8))
            writer.release()

            prepared = prepare_video(video_path, 9, "none")
            short_video = prepare_video(video_path, 30, "none")

        indices = list(range(0, 17, 2))
        self.assertEqual(len(prepared.images), len(indices))
        self.assertEqual(prepared.stats["selected_frame_indices"], indices)
        self.assertEqual(short_video.stats["selected_frame_indices"], list(range(17)))


if __name__ == "__main__":
    unittest.main()
