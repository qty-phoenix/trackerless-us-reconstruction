"""Native-resolution rigid FairBench scores with affine pixel evaluation."""
import numpy as np
from numba import njit, prange

from prepare import CALIB
from geometry import ScanPrediction, landmark_ddfs, global_from_labels
import torch

SPATIAL = CALIB["image_mm_to_tool"]
INVERSE = np.linalg.inv(SPATIAL)
PIXEL = CALIB["pixel_to_mm"]
AXIS_X, AXIS_Y = PIXEL.diagonal()[:2]


@njit(parallel=True, fastmath=True, cache=True)
def pixel_distances(difference, height, width):
    result = np.empty(len(difference), dtype=np.float64)
    for frame in prange(len(difference)):
        m = difference[frame]
        total = 0.
        for row in range(1, height + 1):
            y = (row - .5) * (480 * AXIS_Y / height) + .5 * AXIS_Y
            v0 = m[0, 1] * y + m[0, 3]
            v1 = m[1, 1] * y + m[1, 3]
            v2 = m[2, 1] * y + m[2, 3]
            for col in range(1, width + 1):
                x = (col - .5) * (640 * AXIS_X / width) + .5 * AXIS_X
                d0, d1, d2 = m[0, 0]*x + v0, m[1, 0]*x + v1, m[2, 0]*x + v2
                total += np.sqrt(d0*d0 + d1*d1 + d2*d2)
        result[frame] = total / (height * width)
    return result


class RigidScorer:
    def __init__(self, truth, landmarks=None):
        self.truth = global_from_labels(torch.as_tensor(truth, dtype=torch.float64))
        global_img = INVERSE @ self.truth.numpy() @ SPATIAL
        self.global_mm = global_img[1:]
        self.local_mm = np.linalg.solve(global_img[:-1], global_img[1:])
        self.landmarks = landmarks
        if landmarks is not None:
            self.labels = landmark_ddfs(self.prediction(self.truth), landmarks)

    def prediction(self, pose):
        return ScanPrediction(torch.as_tensor(pose, dtype=torch.float64), torch.from_numpy(PIXEL),
                              torch.from_numpy(SPATIAL))

    def frame_pixel_errors(self, pose, native=True):
        global_img = INVERSE @ pose @ SPATIAL
        local_mm = np.linalg.solve(global_img[:-1], global_img[1:])
        height, width = (480, 640) if native else (24, 32)
        gpe = pixel_distances(global_img[1:] - self.global_mm, height, width)
        lpe = pixel_distances(local_mm - self.local_mm, height, width)
        return gpe, lpe

    def metrics(self, pose, native=True):
        gpe, lpe = self.frame_pixel_errors(pose, native)
        result = dict(GPE=gpe.mean(), LPE=lpe.mean(), end_GPE=gpe[-1])
        if self.landmarks is not None:
            distances = [torch.linalg.vector_norm(a - b, dim=0).mean().item() for a, b in
                         zip(landmark_ddfs(self.prediction(pose), self.landmarks), self.labels)]
            result.update(GLE=distances[0], LLE=distances[1])
        return result
