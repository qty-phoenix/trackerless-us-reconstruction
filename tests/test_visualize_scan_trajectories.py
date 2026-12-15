from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from geometry import ScanPrediction, global_from_labels, score_scan
from scripts.visualize_scan_trajectories import (
    compound_volume,
    read_prediction,
    scan_corners,
    wireframe_topology,
)


class ScanVisualizationTests(unittest.TestCase):
    def setUp(self):
        self.scale = torch.diag(torch.tensor([2, 3, 1, 1], dtype=torch.float64))
        self.spatial = torch.tensor([[0, 0, 1, 17], [0, 1, 0, -9], [-1, 0, 0, 30],
                                     [0, 0, 0, 1]], dtype=torch.float64)
        self.identity = torch.eye(4, dtype=torch.float64)

    def to_tool(self, image_poses):
        return self.spatial @ image_poses @ torch.linalg.inv(self.spatial)

    def test_archive_and_adjacent_poses_follow_evaluation_chain(self):
        quarter_turn = self.identity.clone()
        quarter_turn[:2, :2] = quarter_turn.new_tensor([[0, -1], [1, 0]])
        step = self.identity.clone()
        step[0, 3] = 5
        image_global = torch.stack([self.identity, quarter_turn, quarter_turn @ step])
        tool_global = self.to_tool(image_global)
        world_offset = self.identity.clone()
        world_offset[:3, 3] = world_offset.new_tensor([70, -30, 300])
        labels = world_offset @ tool_global
        truth = ScanPrediction(global_from_labels(labels), self.scale, self.spatial)
        expected = np.array([[-3, 7, 0], [-3, 13, 0], [-9, 13, 0], [-9, 7, 0]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prediction.npz"
            np.savez(path, tool_global=tool_global.numpy(), pixel_to_mm=self.scale.numpy(),
                     image_mm_to_tool=self.spatial.numpy())
            np.savez(path.with_name("reference.npz"), tool_to_world=labels.numpy())
            archive = read_prediction(path, labels, self.scale, self.spatial)
            np.testing.assert_allclose(scan_corners(archive, 3, 4), scan_corners(truth, 3, 4),
                                       atol=1e-12)
            np.savez(path, image_relative=torch.stack([quarter_turn, step]).numpy())
            adjacent = read_prediction(path, labels, self.scale, self.spatial)
            np.testing.assert_allclose(scan_corners(adjacent, 3, 4)[-1], expected, atol=1e-12)
            np.savez(path, tool_relative=self.to_tool(torch.stack([quarter_turn, step])).numpy())
            adjacent_tool = read_prediction(path, labels, self.scale, self.spatial)
            np.testing.assert_allclose(scan_corners(adjacent_tool, 3, 4)[-1], expected, atol=1e-12)
            bad_reference = labels.clone()
            bad_reference[1, 0, 3] += 1
            with self.assertRaisesRegex(ValueError, "different scan or GT"):
                read_prediction(path, bad_reference, self.scale, self.spatial)

    def test_millimetre_shift_matches_scoring(self):
        truth = ScanPrediction(self.identity.repeat(3, 1, 1), self.scale, self.spatial)
        displaced = self.identity.repeat(3, 1, 1)
        displaced[1:, 1, 3] = 5
        prediction = ScanPrediction(self.to_tool(displaced), self.scale, self.spatial)
        corners = scan_corners(prediction, 3, 4) - scan_corners(truth, 3, 4)
        np.testing.assert_allclose(corners[0], 0, atol=1e-12)
        np.testing.assert_allclose(corners[1:], np.broadcast_to([0, 5, 0], (2, 4, 3)),
                                   atol=1e-12)
        scores = score_scan(prediction, truth.tool_global, np.array([[1, 1, 1], [2, 4, 3]]),
                            height=3, width=4, chunk_size=5)
        for key, expected in {"GPE": 5.0, "GLE": 5.0, "LPE": 2.5, "LLE": 2.5}.items():
            self.assertAlmostEqual(scores[key], expected, places=12)

    def test_volume_samples_land_on_tracked_planes(self):
        image_poses = self.identity.repeat(2, 1, 1)
        image_poses[1, 2, 3] = 2
        truth = ScanPrediction(self.to_tool(image_poses), self.scale, self.spatial)
        corners = scan_corners(truth, 2, 2)
        frames = np.array([[[20, 40], [60, 80]], [[100, 120], [140, 160]]], dtype=np.uint8)
        mask = np.array([[True, True], [False, True]])
        values, origin = compound_volume(frames, truth, corners, mask, spacing=1, pixel_step=1,
                                         batch_frames=1, max_voxels=1000)
        for frame in range(2):
            indices = np.rint(corners[frame] - origin).astype(int)
            actual = values[indices[:, 2], indices[:, 1], indices[:, 0]]
            expected = frames[frame][[0, 0, 1, 1], [0, 1, 1, 0]] * [1, 1, 1, 0]
            np.testing.assert_allclose(actual, expected, atol=2e-5)
        self.assertEqual(np.count_nonzero(values > 1), 6)

    def test_wireframe_keeps_rail_points_between_rectangles(self):
        cells = wireframe_topology(count=4, step=2).tolist()
        lines = []
        while cells:
            size = cells.pop(0)
            lines.append(cells[:size])
            cells = cells[size:]
        self.assertEqual(lines, [[0, 1, 2, 3, 0], [8, 9, 10, 11, 8], [12, 13, 14, 15, 12],
                                 [0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]])


if __name__ == "__main__":
    unittest.main()
