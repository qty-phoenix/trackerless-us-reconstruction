"""Paper-based GAU-NeRF field, pose table, and gradient reweighting.

The authors' repository is still an embargo placeholder (checked 2026-11-11),
so this module deliberately keeps the under-specified Jacobian intervention in
one auditable class rather than presenting it as recovered official code.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from baselines.pose_refinement import SmoothPoseTable


class GAUField(nn.Module):
    """Eight-layer BARF MLP returning the five paper-defined US parameters."""
    def __init__(self, depth=8, width=256, frequencies=10, c2f=(.1, .5)):
        super().__init__()
        if depth < 2 or width < 1 or frequencies < 0:
            raise ValueError('Invalid GAU-NeRF field dimensions')
        self.frequencies, self.c2f = frequencies, c2f
        encoded = 3 * (1 + 2 * frequencies)
        self.layers = nn.ModuleList()
        for index in range(depth):
            input_width = encoded if index == 0 else width
            if index == 5:
                input_width += encoded
            self.layers.append(nn.Linear(input_width, width))
        self.output = nn.Linear(width, 5)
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
            bands = torch.arange(self.frequencies, device=points.device,
                                 dtype=points.dtype)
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


def gram_schmidt_rotation(theta):
    """Paper equations (5)-(6): small-angle columns then Gram-Schmidt."""
    if theta.shape[-1] != 3:
        raise ValueError('Rotation parameter must end in three values')
    x, y, z = theta.unbind(-1)
    one = torch.ones_like(x)
    u1_prime = torch.stack((one, -z, y), -1)
    u2_prime = torch.stack((z, one, -x), -1)
    u1 = F.normalize(u1_prime, dim=-1)
    u2 = u2_prime - (u1 * u2_prime).sum(-1, keepdim=True) * u1
    u2 = F.normalize(u2, dim=-1)
    u3 = torch.linalg.cross(u1, u2, dim=-1)
    return torch.stack((u1, u2, u3), -1)


def pose_delta(value):
    """Map ``[..., theta_xyz, translation_mm]`` to a homogeneous transform."""
    if value.shape[-1] != 6:
        raise ValueError('Pose correction must end in six values')
    result = value.new_zeros(*value.shape[:-1], 4, 4)
    result[..., :3, :3] = gram_schmidt_rotation(value[..., :3])
    result[..., :3, 3] = value[..., 3:]
    result[..., 3, 3] = 1
    return result


class GAUPoseCorrections(SmoothPoseTable):
    """Learn one left correction per frame while fixing the first-frame gauge."""
    def __init__(self, num_frames, control_stride=1):
        super().__init__(num_frames, control_stride)

    def forward(self, initial):
        if initial.shape != (self.num_frames, 4, 4):
            raise ValueError('Initial poses must be [N,4,4]')
        return pose_delta(self.all_values()) @ initial


class GeometryAwareGradient:
    """Equation (11)-(13) proxy acting only on the coordinate/pose gradient.

    The paper defines an average of consecutive network Jacobians but does not
    specify how those Jacobians are retained/aligned under random ray sampling.
    With no released implementation, we retain the previous realized coordinate
    gradient (same tensor layout) and replace the gradient flowing from field
    coordinates to poses. Field-parameter gradients remain untouched.
    """
    def __init__(self, total_steps, q=.4):
        if total_steps < 1 or not 0 <= q <= 1:
            raise ValueError('Invalid gradient schedule')
        self.total_steps, self.q = int(total_steps), float(q)
        self.previous = {}

    def weight(self, step):
        progress = float(step) / self.total_steps
        return 0. if progress < self.q else min(progress, 1.)

    def transform(self, gradient, step, key=None):
        current = gradient
        previous = self.previous.get(key)
        if previous is None or previous.shape != current.shape:
            result = current
        else:
            average = .5 * (current + previous.to(current))
            weight = self.weight(step)
            result = weight * current + (1 - weight) * average
        self.previous[key] = current.detach()
        return result

    def attach(self, coordinates, step, key=None):
        if coordinates.requires_grad:
            coordinates.register_hook(lambda value: self.transform(value, step, key))
        return coordinates
