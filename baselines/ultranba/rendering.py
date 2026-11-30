"""Device-agnostic version of UltraNBA's linear-probe acoustic renderer."""
import math

import torch
from torch.nn import functional as F


def gaussian_kernel(size=3, std=1., *, device=None, dtype=None):
    axis = torch.arange(-size, size + 1, device=device, dtype=dtype)
    values = torch.exp(-axis.square() / (2 * std * std))
    kernel = values[:, None] * values[None]
    return kernel / kernel.sum()


def exclusive_cumsum(value):
    return torch.cat((torch.zeros_like(value[..., :1]), value[..., :-1].cumsum(-1)), -1)


def linear_probe_rays(transform, pixel_to_mm, height, width):
    """Return ray origins/directions in metres and the physical imaging depth."""
    if transform.shape[-2:] != (4, 4) or pixel_to_mm.shape != (4, 4):
        raise ValueError('Transforms and calibration must be 4x4')
    x = torch.arange(1, width + 1, device=transform.device, dtype=transform.dtype)
    local_pixels = torch.stack((x, torch.ones_like(x), torch.zeros_like(x),
                                torch.ones_like(x)), -1)
    local_mm = (pixel_to_mm @ local_pixels.T).T
    origins = (transform @ local_mm.T).T[..., :3] * .001
    step_mm = pixel_to_mm[:3, :3] @ pixel_to_mm.new_tensor([0., 1., 0.])
    local_direction = step_mm / torch.linalg.vector_norm(step_mm).clamp_min(1e-8)
    directions = (transform[:3, :3] @ local_direction).expand(width, 3)
    depth = torch.linalg.vector_norm(step_mm) * max(height - 1, 1) * .001
    return origins, directions, depth


def render_acoustic(field, origins, directions, depth, samples, max_reflection=.34,
                    stochastic_scatter=True):
    """Render one ultrasound frame; tensors are shaped ``[rays, depth]``."""
    if origins.ndim != 2 or origins.shape[-1] != 3 or directions.shape != origins.shape:
        raise ValueError('Origins and directions must be [R,3]')
    fractions = torch.linspace(0, 1, samples, device=origins.device, dtype=origins.dtype)
    points = origins[:, None] + directions[:, None] * (fractions * depth)[None, :, None]
    raw = field(points)
    attenuation_coeff = raw[..., 0]
    reflection_coeff = torch.sigmoid(raw[..., 1]) * max_reflection
    distance = 1 / max(samples - 1, 1)
    log_attenuation = -attenuation_coeff * distance
    log_transmission = torch.log((1 - reflection_coeff).clamp_min(1e-6))
    confidence_log = exclusive_cumsum(log_attenuation) + exclusive_cumsum(log_transmission)
    if stochastic_scatter:
        probability, temperature = .75, .1
        uniform = torch.rand_like(reflection_coeff).clamp(1e-6, 1 - 1e-6)
        logistic = math.log(probability / (1 - probability)) + torch.log(uniform) - torch.log1p(-uniform)
        density = torch.sigmoid(logistic / temperature)
    else:
        density = torch.full_like(reflection_coeff, .75)
    scatter = density * raw[..., 2]
    kernel = gaussian_kernel(device=raw.device, dtype=raw.dtype)
    psf = F.conv2d(scatter[None, None], kernel[None, None], padding='same')[0, 0]
    confidence = torch.exp(confidence_log)
    backscatter = confidence * psf.clamp_min(1e-6)
    reflection = confidence * reflection_coeff.clamp_min(1e-6)
    amplified = torch.log1p(math.pi * reflection) * math.log1p(math.pi)
    return {'intensity_map': backscatter + amplified,
            'attenuation_coeff': attenuation_coeff,
            'reflection_coeff': reflection_coeff,
            'scatter_amplitude': raw[..., 2],
            'confidence_maps': confidence}


def _ssim_kernel(size, sigma, channels, value):
    axis = torch.arange(size, device=value.device, dtype=value.dtype) - (size - 1) / 2
    one = torch.exp(-axis.square() / (2 * sigma * sigma))
    kernel = (one[:, None] * one[None])
    kernel = kernel / kernel.sum()
    return kernel.expand(channels, 1, size, size)


def ssim_loss(prediction, target, window=7, k1=.01, k2=.1):
    """Gaussian SSIM loss matching the public MONAI configuration."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError('SSIM inputs must have the same [B,C,H,W] shape')
    kernel = _ssim_kernel(window, 1.5, prediction.shape[1], prediction)
    padding = window // 2
    mean_x = F.conv2d(prediction, kernel, padding=padding, groups=prediction.shape[1])
    mean_y = F.conv2d(target, kernel, padding=padding, groups=target.shape[1])
    var_x = F.conv2d(prediction.square(), kernel, padding=padding,
                     groups=prediction.shape[1]) - mean_x.square()
    var_y = F.conv2d(target.square(), kernel, padding=padding,
                     groups=target.shape[1]) - mean_y.square()
    covariance = F.conv2d(prediction * target, kernel, padding=padding,
                          groups=prediction.shape[1]) - mean_x * mean_y
    c1, c2 = k1 * k1, k2 * k2
    score = ((2 * mean_x * mean_y + c1) * (2 * covariance + c2) /
             ((mean_x.square() + mean_y.square() + c1) * (var_x + var_y + c2)))
    return 1 - score.mean()
