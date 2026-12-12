import unittest

import cv2
import numpy as np

from backend.app.image_ops import rotate_same_size, skeletonize


class ImageOpsTests(unittest.TestCase):
    def test_rotate_keeps_shape_and_binary_threshold_is_possible(self):
        image = np.zeros((31, 41), dtype=np.uint8)
        image[12:19, 8:33] = 255
        rotated = rotate_same_size(image, 45)
        self.assertEqual(rotated.shape, image.shape)
        self.assertGreater(np.count_nonzero(rotated), 0)

    def test_skeletonize_produces_connected_one_pixel_line(self):
        image = np.zeros((25, 25), dtype=np.uint8)
        cv2.line(image, (3, 12), (21, 12), 255, 5)
        result = skeletonize(image)
        self.assertEqual(result.dtype, np.bool_)
        self.assertGreater(np.count_nonzero(result), 10)
        self.assertLess(np.count_nonzero(result), np.count_nonzero(image))
        components, _ = cv2.connectedComponents(result.astype(np.uint8), 8)
        self.assertEqual(components, 2)


    def test_all_skeletonization_methods_reduce_thick_connected_line(self):
        image = np.zeros((41, 41), dtype=np.uint8)
        cv2.line(image, (4, 35), (35, 4), 255, 7)
        for method in ("zhang_suen", "guo_hall", "morphological"):
            with self.subTest(method=method):
                result = skeletonize(image, method=method)
                self.assertEqual(result.dtype, np.bool_)
                self.assertGreater(np.count_nonzero(result), 10)
                self.assertLess(np.count_nonzero(result), np.count_nonzero(image))


if __name__ == "__main__":
    unittest.main()
