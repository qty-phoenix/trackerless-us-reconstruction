"""Calibrated slice displacement losses for adjacent image transforms."""
import torch
from torch.nn import functional as F

from baselines.nr_rec_fus.models.rigid_pose import se3_from_vec


def displacement_losses(prediction, truth, config):
    mode = config['point_supervision']
    if mode not in ('normal', 'both', 'isolated', 'full', 'matched', 'weighted',
                    'isolated_only', 'both_full'):
        raise ValueError(mode)
    center = prediction.new_tensor(config['image_center_mm'])
    extent = prediction.new_tensor(config['image_half_extent_mm'])
    signs = prediction.new_tensor([-1., 0., 1.])
    xy = torch.cartesian_prod(signs, signs) * extent[:2]
    offsets = F.pad(xy, (0, 1)).T
    identity = torch.eye(3, device=prediction.device, dtype=prediction.dtype)

    def centered(motion):
        rotation = se3_from_vec(motion)[..., :3, :3]
        shift = motion[..., :3] + (rotation - identity) @ center
        return torch.cat((shift, motion[..., 3:]), -1)

    def field(motion):
        rotation = se3_from_vec(motion)[..., :3, :3]
        return motion[..., :3, None] + (rotation - identity) @ offsets

    def penalty(error):
        return F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.1)

    pred = centered(prediction)
    target = centered(truth)
    reference = field(target)
    error = field(pred) - reference
    tangent = error[..., :2, :]
    normal = error[..., 2, :]
    losses = {}
    if mode in ('full', 'matched'):
        length = error.norm(dim=-2)
        weight = 1.
        if mode == 'matched':
            # Match the batch L2 norm of the C2 gradient w.r.t. the 3D field.
            with torch.no_grad():
                def energy(x):
                    return (x.abs() / 0.1).clamp_max(1).square().sum()
                ratio = (energy(tangent.norm(dim=-2)) + energy(normal)) / energy(length).clamp_min(1e-12)
                weight = ratio.clamp_min(1.).sqrt()
        return {'full_point_loss': weight * penalty(length)}
    if mode in ('isolated', 'isolated_only'):
        plane = prediction.new_tensor([True, True, False, False, False, True], dtype=torch.bool)
        tangent = (field(torch.where(plane, pred, target)) - reference)[..., :2, :]
        normal = (field(torch.where(plane, target, pred)) - reference)[..., 2, :]
    if mode in ('isolated', 'both_full'):
        losses['full_point_loss'] = penalty(error.norm(dim=-2))
    if mode != 'normal':
        losses['tangent_loss'] = penalty(tangent.norm(dim=-2))
    if mode == 'weighted':
        plane_mm = reference[..., :2, :].norm(dim=-2).mean(-1, keepdim=True)
        normal_mm = reference[..., 2, :].abs().mean(-1, keepdim=True)
        weight = 0.5 + plane_mm / (plane_mm + normal_mm + 1e-6)
        residual = F.smooth_l1_loss(normal, torch.zeros_like(normal), beta=0.1, reduction='none')
        losses['normal_loss'] = (residual * (weight / weight.mean())).mean()
    else:
        losses['normal_loss'] = penalty(normal)
    return losses
