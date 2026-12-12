import unittest

import cv2
import numpy as np

from backend.app.postprocess import complete_boundary_lines, prune_dangling_branches


class PostprocessTests(unittest.TestCase):
    def test_topological_pruning_removes_internal_tail_and_preserves_cycle(self):
        mask = np.zeros((90, 90), dtype=np.uint8)
        cv2.rectangle(mask, (20, 20), (60, 60), 255, 3)
        cv2.line(mask, (60, 40), (82, 40), 255, 3)

        pruned, stats = prune_dangling_branches(mask, max_branch_length=100, thickness_px=1)

        self.assertEqual(int(pruned[40, 80]), 0)
        self.assertGreater(int(np.count_nonzero(pruned[18:63, 18:63])), 100)
        self.assertGreater(stats["removed_skeleton_pixels"], 10)


    def test_cycle_pruning_removes_bridge_between_two_closed_objects(self):
        mask = np.zeros((120, 180), dtype=np.uint8)
        cv2.rectangle(mask, (15, 25), (65, 85), 255, 1)
        cv2.rectangle(mask, (115, 25), (165, 85), 255, 1)
        cv2.line(mask, (65, 55), (115, 55), 255, 1)
        pruned, _stats = prune_dangling_branches(mask, thickness_px=1)
        self.assertEqual(int(pruned[55, 90]), 0)
        self.assertGreater(int(np.count_nonzero(pruned[20:90, 10:70])), 150)
        self.assertGreater(int(np.count_nonzero(pruned[20:90, 110:170])), 150)

    def test_cycle_pruning_removes_open_border_to_border_line(self):
        mask = np.zeros((90, 90), dtype=np.uint8)
        cv2.line(mask, (0, 45), (89, 45), 255, 1)
        pruned, _stats = prune_dangling_branches(mask, thickness_px=1)
        self.assertEqual(int(np.count_nonzero(pruned)), 0)

    def test_completion_only_adds_straight_bridge_and_preserves_square(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.line(mask, (20, 20), (44, 20), 255, 1)
        cv2.line(mask, (56, 20), (80, 20), 255, 1)
        cv2.line(mask, (80, 20), (80, 80), 255, 1)
        cv2.line(mask, (80, 80), (20, 80), 255, 1)
        cv2.line(mask, (20, 80), (20, 20), 255, 1)
        original = mask.copy()
        completed, stats = complete_boundary_lines(
            mask, "combined", thickness_px=1, directional_length=10, endpoint_bridge_distance=20
        )
        self.assertTrue(np.all(completed[original > 0] == 255))
        self.assertTrue(np.all(completed[20, 45:56] == 255))
        self.assertEqual(stats["changed_existing_pixels"], 0)
        self.assertEqual(stats["bridges_added"], 1)


if __name__ == "__main__":
    unittest.main()
