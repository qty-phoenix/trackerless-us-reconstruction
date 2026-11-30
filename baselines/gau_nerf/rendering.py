"""Linear-probe acoustic renderer for the paper-based GAU-NeRF adaptation."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def exclusive_cumsum(value):
    return torch.cat((torch.zeros_like(value[..., :1]), value[..., :-1].cumsum(-1)), -1)


class SeparablePSF(nn.Module):
    """Spatially varying rank-one 3x3 PSF initialized by Gaussian SVD."""
    def __init__(self, height, width, size=3, std=1.):
        super().__init__()
        if size % 2 != 1 or size < 1:
            raise ValueError('PSF size must be positive and odd')
        axis = torch.arange(size, dtype=torch.float32) - size // 2
        one = torch.exp(-axis.square() / (2 * std * std))
        kernel = one[:, None] * one[None]
        kernel /= kernel.sum()
        u, singular, vh = torch.linalg.svd(kernel)
        vertical = u[:, 0] * singular[0].sqrt()
        horizontal = vh[0] * singular[0].sqrt()
        self.vertical = nn.Parameter(vertical[:, None].repeat(1, height))
        self.horizontal = nn.Parameter(horizontal[:, None].repeat(1, width))
        self.height, self.width, self.size = height, width, size

    def kernel_at(self, row, column):
        return self.vertical[:, row, None] * self.horizontal[None, :, column]

    def forward(self, image):
        if image.shape[-2:] != (self.height, self.width):
            raise ValueError('PSF image size mismatch')
        shape = image.shape
        value = image.reshape(-1, 1, self.height, self.width)
        horizontal = F.unfold(value, (1, self.size), padding=(0, self.size // 2))
        horizontal = horizontal.view(len(value), self.size, self.height, self.width)
        value = (horizontal * self.horizontal[None, :, None]).sum(1, keepdim=True)
        vertical = F.unfold(value, (self.size, 1), padding=(self.size // 2, 0))
        vertical = vertical.view(len(value), self.size, self.height, self.width)
        value = (vertical * self.vertical[None, :, :, None]).sum(1)
        return value.reshape(*shape)


def linear_probe_points(transform, pixel_to_mm, height, width, *, stratified=False):
    """Return ``[width,height,3]`` world points in metres for a linear probe."""
    if transform.shape != (4, 4) or pixel_to_mm.shape != (4, 4):
        raise ValueError('Transforms and calibration must be 4x4')
    x = torch.arange(1, width + 1, device=transform.device, dtype=transform.dtype)
    local_pixels = torch.stack((x, torch.ones_like(x), torch.zeros_like(x),
                                torch.ones_like(x)), -1)
    local_mm = (pixel_to_mm @ local_pixels.T).T
    origins = (transform @ local_mm.T).T[..., :3] * .001
    step_mm = pixel_to_mm[:3, :3] @ pixel_to_mm.new_tensor([0., 1., 0.])
    direction = transform[:3, :3] @ (step_mm / torch.linalg.vector_norm(step_mm).clamp_min(1e-8))
    depth = torch.linalg.vector_norm(step_mm) * max(height - 1, 1) * .001
    if stratified:
        edges = torch.linspace(0, 1, height + 1, device=transform.device,
                               dtype=transform.dtype)
        fractions = edges[:-1] + torch.rand(height, device=transform.device,
                                             dtype=transform.dtype) * (edges[1:] - edges[:-1])
    else:
        fractions = torch.linspace(0, 1, height, device=transform.device,
                                   dtype=transform.dtype)
    return origins[:, None] + direction[None, None] * (fractions * depth)[None, :, None]


def _sample_mask(probability, continuous, stochastic):
    probability = probability.clamp(1e-4, 1 - 1e-4)
    distribution = (torch.distributions.ContinuousBernoulli(probs=probability)
                    if continuous else torch.distributions.RelaxedBernoulli(.1, probs=probability))
    if stochastic:
        return distribution.rsample()
    return distribution.mean if continuous else probability


def render_acoustic(field, points, psf, max_reflection=.34, stochastic=True):
    """Render one frame from the paper's five tissue parameters (eq. 3-4)."""
    raw = field(points)
    attenuation = F.softplus(raw[..., 0])
    reflectance = torch.sigmoid(raw[..., 1]) * max_reflection
    boundary = _sample_mask(torch.sigmoid(raw[..., 2]), False, stochastic)
    scatter = _sample_mask(torch.sigmoid(raw[..., 3]), True, stochastic)
    amplitude = F.softplus(raw[..., 4])
    distance = 1 / max(points.shape[-2] - 1, 1)
    confidence_log = (exclusive_cumsum(-attenuation * distance) +
                      exclusive_cumsum(torch.log((1 - reflectance * boundary).clamp_min(1e-6))))
    confidence = torch.exp(confidence_log)
    # Raw tensors are [scanline/width, depth/height]; the PSF consumes [H,W].
    scatter_psf = psf(scatter.T).T.clamp_min(1e-6)
    amplitude_psf = psf((scatter * amplitude).T).T.clamp_min(1e-6)
    reflected = confidence * reflectance * scatter_psf
    backscattered = confidence * reflectance * amplitude_psf
    intensity = reflected + backscattered
    return {'intensity_map': intensity, 'attenuation': attenuation,
            'reflectance': reflectance, 'boundary_probability': torch.sigmoid(raw[..., 2]),
            'scatter_probability': torch.sigmoid(raw[..., 3]), 'scatter_amplitude': amplitude,
            'confidence': confidence}
