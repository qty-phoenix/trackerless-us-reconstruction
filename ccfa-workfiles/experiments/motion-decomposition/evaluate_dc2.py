"""FairBench inference with native 480x640 rigid CPU scoring for the DC2 head study."""
from pathlib import Path
import sys

import numba
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'longterm-decorrelation-correction'))
from prepare import CALIB
from evaluate import main
from geometry import landmark_ddfs
from scoring import RigidScorer


def score_native(prediction, tool_to_world, landmarks, *, chunk_size, return_details):
    if prediction.field is not None or prediction.tool_global.device.type != 'cpu':
        raise ValueError('DC2 evaluation requires rigid poses and CPU geometry')
    np.testing.assert_array_equal(prediction.pixel_to_mm.numpy(), CALIB['pixel_to_mm'])
    np.testing.assert_array_equal(prediction.image_mm_to_tool.numpy(), CALIB['image_mm_to_tool'])
    scorer = RigidScorer(tool_to_world, landmarks)
    gpe, lpe = scorer.frame_pixel_errors(prediction.tool_global.numpy())
    gl, ll = landmark_ddfs(prediction, landmarks)
    true_gl, true_ll = scorer.labels
    gle = torch.linalg.vector_norm(gl - true_gl, dim=0).numpy()
    lle = torch.linalg.vector_norm(ll - true_ll, dim=0).numpy()
    metrics = dict(GPE=float(gpe.mean()), LPE=float(lpe.mean()), GLE=float(gle.mean()), LLE=float(lle.mean()))
    if not return_details:
        return metrics
    return metrics, dict(global_pixel_error_per_frame_mm=gpe, local_pixel_error_per_frame_mm=lpe,
                         global_landmark_errors_mm=gle, local_landmark_errors_mm=lle,
                         pred_GL=gl.numpy(), pred_LL=ll.numpy(), true_GL=true_gl.numpy(), true_LL=true_ll.numpy())


if __name__ == '__main__':
    numba.set_num_threads(min(4, numba.get_num_threads()))
    main(score_native, pixel_scoring='native rigid affine CPU')
