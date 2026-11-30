"""Shared low-frequency pose tables and temporal regularizers for refiners."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class SmoothPoseTable(nn.Module):
    """Anchored rotation/translation controls interpolated over all frames.

    ``control_stride=1`` exactly recovers a free parameter per non-anchor frame.
    Larger strides form a low-frequency piecewise-linear trajectory while the
    first frame remains identically zero.
    """
    def __init__(self, num_frames, control_stride=1):
        super().__init__()
        if num_frames < 2 or control_stride < 1:
            raise ValueError('A pose table needs at least two frames and positive stride')
        self.num_frames = int(num_frames)
        self.control_stride = int(control_stride)
        self.num_controls = (num_frames - 1 + control_stride - 1) // control_stride + 1
        self.rotation = nn.Parameter(torch.zeros(self.num_controls - 1, 3))
        self.translation = nn.Parameter(torch.zeros(self.num_controls - 1, 3))

    def _interpolate(self, parameter):
        controls = torch.cat((parameter.new_zeros(1, 3), parameter), 0)
        if self.num_controls == self.num_frames:
            return controls
        value = F.interpolate(controls.T[None], size=self.num_frames, mode='linear',
                              align_corners=True)[0].T
        # Preserve the gauge exactly rather than relying on interpolation arithmetic.
        return torch.cat((value.new_zeros(1, 3), value[1:]), 0)

    def all_values(self):
        return torch.cat((self._interpolate(self.rotation),
                          self._interpolate(self.translation)), -1)

    @torch.no_grad()
    def project_(self, max_rotation_deg=0., max_translation_mm=0.):
        if max_rotation_deg > 0:
            limit = math.radians(max_rotation_deg)
            norm = torch.linalg.vector_norm(self.rotation, dim=-1, keepdim=True)
            self.rotation.mul_((limit / norm.clamp_min(limit)).clamp(max=1.))
        if max_translation_mm > 0:
            norm = torch.linalg.vector_norm(self.translation, dim=-1, keepdim=True)
            self.translation.mul_((max_translation_mm /
                                   norm.clamp_min(max_translation_mm)).clamp(max=1.))


def temporal_pose_losses(values, rotation_scale_mm=50.):
    """Return mm-equivalent correction magnitude, velocity and acceleration."""
    if values.ndim != 2 or values.shape[-1] != 6 or len(values) < 2:
        raise ValueError('Pose values must be [N,6] with N >= 2')
    scaled = torch.cat((values[:, :3] * rotation_scale_mm, values[:, 3:]), -1)
    velocity = scaled[1:] - scaled[:-1]
    acceleration = velocity[1:] - velocity[:-1]
    return {'pose_magnitude': scaled.square().sum(-1).mean(),
            'pose_velocity': velocity.square().sum(-1).mean(),
            'pose_acceleration': (acceleration.square().sum(-1).mean()
                                  if len(acceleration) else scaled.new_zeros(()))}
