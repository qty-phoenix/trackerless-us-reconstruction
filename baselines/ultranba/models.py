"""Core BARF field and SE(3) pose refinement used by UltraNBA.

The public implementation stores a per-frame Lie-algebra correction and applies
``exp(xi) @ T_initial``.  Translation parameters are expressed in millimetres in
this adaptation; rotations are radians.  The first frame is not parameterised,
which removes the otherwise free global gauge.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from baselines.pose_refinement import SmoothPoseTable


def _skew(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(
        *vector.shape[:-1], 3, 3)


def _series_coefficients(theta):
    """Stable Rodrigues A/B/C coefficients for an angle tensor."""
    square = theta.square()
    safe = square.clamp_min(1e-12)
    a = torch.sin(theta) / theta.clamp_min(1e-6)
    b = (1 - torch.cos(theta)) / safe
    c = (theta - torch.sin(theta)) / (safe * theta.clamp_min(1e-6))
    small = theta < 1e-4
    a_series = 1 - square / 6 + square.square() / 120
    b_series = .5 - square / 24 + square.square() / 720
    c_series = 1 / 6 - square / 120 + square.square() / 5040
    return (torch.where(small, a_series, a), torch.where(small, b_series, b),
            torch.where(small, c_series, c))


def se3_exp(value):
    """Map ``[..., rotation_radians, translation_mm]`` to homogeneous SE(3)."""
    if value.shape[-1] != 6:
        raise ValueError('SE(3) parameters must end in six values')
    rotation, translation = value[..., :3], value[..., 3:]
    skew = _skew(rotation)
    theta = torch.linalg.vector_norm(rotation, dim=-1, keepdim=True)[..., None]
    a, b, c = _series_coefficients(theta)
    identity = torch.eye(3, device=value.device, dtype=value.dtype)
    identity = identity.expand(*value.shape[:-1], 3, 3)
    square = skew @ skew
    matrix = identity + a * skew + b * square
    jacobian = identity + b * skew + c * square
    result = value.new_zeros(*value.shape[:-1], 4, 4)
    result[..., :3, :3] = matrix
    result[..., :3, 3] = (jacobian @ translation[..., None])[..., 0]
    result[..., 3, 3] = 1
    return result


class PoseCorrections(SmoothPoseTable):
    """Learn one correction per non-anchor frame."""
    def __init__(self, num_frames, control_stride=1):
        super().__init__(num_frames, control_stride)

    def forward(self, initial):
        if initial.shape != (self.num_frames, 4, 4):
            raise ValueError('Initial poses must be [N,4,4]')
        return se3_exp(self.all_values()) @ initial


class BARFField(nn.Module):
    """NeRF MLP with BARF's coarse-to-fine positional encoding."""
    def __init__(self, depth=8, width=128, frequencies=16, c2f=(.1, .5), output_channels=3):
        super().__init__()
        if depth < 2 or width < 1 or frequencies < 0:
            raise ValueError('Invalid BARF dimensions')
        self.depth, self.width = depth, width
        self.frequencies, self.c2f = frequencies, c2f
        encoded = 3 * (1 + 2 * frequencies)
        layers = []
        for index in range(depth):
            input_width = encoded if index == 0 else width
            if index == 5:
                input_width += encoded
            layers.append(nn.Linear(input_width, width))
        self.layers = nn.ModuleList(layers)
        self.output = nn.Linear(width, output_channels)
        self.register_buffer('progress', torch.tensor(0.))

    def encode(self, points):
        if self.frequencies == 0:
            return points
        frequency = 2 ** torch.arange(self.frequencies, device=points.device,
                                       dtype=points.dtype) * math.pi
        spectrum = points[..., None] * frequency
        encoded = torch.stack((spectrum.sin(), spectrum.cos()), -2)
        if self.c2f is not None:
            start, end = self.c2f
            alpha = (self.progress - start) / (end - start) * self.frequencies
            bands = torch.arange(self.frequencies, device=points.device, dtype=points.dtype)
            weight = (1 - torch.cos(math.pi * (alpha - bands).clamp(0, 1))) / 2
            encoded = encoded * weight
        return torch.cat((points, encoded.flatten(-3)), -1)

    def forward(self, points):
        encoded = self.encode(points)
        value = encoded
        for index, layer in enumerate(self.layers):
            if index == 5:
                value = torch.cat((encoded, value), -1)
            value = F.relu(layer(value))
        return self.output(value)
