"""Patient/scan-specific UltraNBA refinement without tracked-pose access."""
from dataclasses import asdict, dataclass
import time

import numpy as np
import torch
from torch.nn import functional as F

from geometry import ScanPrediction
from baselines.pose_refinement import temporal_pose_losses
from .models import BARFField, PoseCorrections, se3_exp
from .rendering import linear_probe_rays, render_acoustic, ssim_loss


@dataclass(frozen=True)
class UltraNBAConfig:
    steps: int = 200000
    height: int = 120
    width: int = 160
    source_height: int = 480
    source_width: int = 640
    network_depth: int = 8
    network_width: int = 128
    frequencies: int = 16
    c2f_start: float = .1
    c2f_end: float = .5
    network_lr: float = 1e-4
    network_lr_end: float = 1e-5
    pose_lr: float = 1e-4
    pose_lr_end: float = 1e-5
    pose_rotation_lr_scale: float = 1.
    pose_translation_lr_scale: float = 1.
    pose_warmup_steps: int = 0
    field_lr_after_warmup_scale: float = 1.
    pose_control_stride: int = 1
    pose_rotation_scale_mm: float = 50.
    pose_magnitude_weight: float = 0.
    pose_velocity_weight: float = 0.
    pose_acceleration_weight: float = 0.
    max_rotation_deg: float = 0.
    max_translation_mm: float = 0.
    acceptance_monitor_frames: int = 0
    minimum_relative_pose_improvement: float = 0.
    pose_application_enabled: bool = True
    ssim_weight: float = .75
    max_reflection: float = .34
    stochastic_scatter: bool = True
    log_every: int = 100

    def validate(self):
        if (self.steps < 0 or min(self.height, self.width) < 2 or
                min(self.source_height, self.source_width) < 2):
            raise ValueError('Invalid UltraNBA step count or image size')
        if not 0 <= self.ssim_weight <= 1:
            raise ValueError('ssim_weight must be in [0,1]')
        if min(self.network_lr, self.network_lr_end, self.pose_lr, self.pose_lr_end,
               self.pose_rotation_lr_scale, self.pose_translation_lr_scale,
               self.field_lr_after_warmup_scale, self.pose_magnitude_weight,
               self.pose_velocity_weight, self.pose_acceleration_weight,
               self.max_rotation_deg, self.max_translation_mm) < 0:
            raise ValueError('Learning rates must be nonnegative')
        if (self.pose_warmup_steps < 0 or self.pose_warmup_steps > self.steps or
                self.pose_control_stride < 0 or self.pose_rotation_scale_mm <= 0 or
                self.acceptance_monitor_frames < 0 or
                self.minimum_relative_pose_improvement < 0):
            raise ValueError('Invalid pose refinement schedule')
        return self


def apply_pose_corrections(initializer, correction):
    """Apply image-coordinate corrections and return a new ScanPrediction."""
    if correction.shape != (len(initializer.tool_global), 6):
        raise ValueError('Corrections must be [N,6]')
    image_initial = initializer.image_global().to(device=correction.device, dtype=correction.dtype)
    image_refined = se3_exp(correction) @ image_initial
    spatial = initializer.image_mm_to_tool.to(device=correction.device, dtype=correction.dtype)
    tool_refined = spatial @ image_refined @ torch.linalg.inv(spatial)
    return ScanPrediction(tool_refined.detach().cpu().double(),
                          initializer.pixel_to_mm.detach().cpu().double(),
                          initializer.image_mm_to_tool.detach().cpu().double())


class UltraNBARefiner:
    """Fit one acoustic field and pose table for one scan.

    Deliberately accepts only image frames and an initializer.  Ground-truth
    transforms cannot enter this interface and are read by the experiment runner
    only after :meth:`refine` returns.
    """
    def __init__(self, config=UltraNBAConfig(), device='cuda', seed=0):
        self.config = config.validate()
        self.device = torch.device(device)
        self.seed = int(seed)

    def _frames(self, frames):
        array = np.asarray(frames)
        if array.ndim != 3 or array.dtype != np.uint8 or len(array) < 2:
            raise ValueError('Expected at least two uint8 frames [N,H,W]')
        value = torch.as_tensor(array.copy(), device=self.device).float()[:, None]
        if tuple(array.shape[1:]) != (self.config.height, self.config.width):
            value = F.interpolate(value, (self.config.height, self.config.width),
                                  mode='bilinear', align_corners=False)
            value = value.round_()
        return value[:, 0].div_(255)

    def refine(self, frames, initializer):
        config = self.config
        images = self._frames(frames)
        if len(initializer.tool_global) != len(images):
            raise ValueError('Initializer and frame count differ')
        torch.manual_seed(self.seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(self.seed)
        model = BARFField(config.network_depth, config.network_width, config.frequencies,
                          (config.c2f_start, config.c2f_end)).to(self.device)
        pose_control_stride = (len(images) - 1 if config.pose_control_stride == 0
                               else config.pose_control_stride)
        poses = PoseCorrections(len(images), pose_control_stride).to(self.device)
        initial = initializer.image_global().to(self.device, torch.float32)
        # ScanPrediction stores the official 480x640 calibration.  The acoustic
        # renderer operates on the unified cache, so map its pixel coordinates
        # back to the official lattice before applying that calibration.
        resize = torch.diag(torch.tensor([config.source_width / config.width,
                                          config.source_height / config.height, 1., 1.],
                                         device=self.device, dtype=torch.float32))
        pixel_to_mm = initializer.pixel_to_mm.to(self.device, torch.float32) @ resize
        network_optimizer = torch.optim.Adam(model.parameters(), lr=config.network_lr,
                                             betas=(.9, .999))
        pose_optimizer = torch.optim.Adam([
            {'params': [poses.rotation],
             'lr': config.pose_lr * config.pose_rotation_lr_scale},
            {'params': [poses.translation],
             'lr': config.pose_lr * config.pose_translation_lr_scale}],
            betas=(.9, .999))
        network_gamma = ((config.network_lr_end / config.network_lr) ** (1 / max(config.steps, 1))
                         if config.network_lr else 1.)
        pose_updates = max(config.steps - config.pose_warmup_steps, 1)
        pose_gamma = ((config.pose_lr_end / config.pose_lr) ** (1 / pose_updates)
                      if config.pose_lr else 1.)
        network_scheduler = torch.optim.lr_scheduler.ExponentialLR(network_optimizer, network_gamma)
        pose_scheduler = torch.optim.lr_scheduler.ExponentialLR(pose_optimizer, pose_gamma)
        generator = torch.Generator().manual_seed(self.seed)
        order = torch.randperm(len(images), generator=generator).tolist()
        position, history, started = 0, [], time.perf_counter()
        first_loss = last_loss = None

        def objective(index, stochastic, corrected=None):
            corrected = poses(initial) if corrected is None else corrected
            origins, directions, depth = linear_probe_rays(
                corrected[index], pixel_to_mm, config.height, config.width)
            rendering = render_acoustic(model, origins, directions, depth, config.height,
                                        config.max_reflection, stochastic)
            prediction = rendering['intensity_map'].T[None, None]
            target = images[index][None, None]
            l2 = F.mse_loss(prediction, target)
            structural = ssim_loss(prediction, target)
            loss = (1 - config.ssim_weight) * l2 + config.ssim_weight * structural
            return loss, l2, structural

        monitor_indices = sorted(set((0, len(images) // 2, len(images) - 1)))
        with torch.no_grad():
            initial_monitor_loss = float(torch.stack(
                [objective(index, False)[0] for index in monitor_indices]).mean())
        for step in range(config.steps):
            if position == len(order):
                order = torch.randperm(len(images), generator=generator).tolist()
                position = 0
            index, position = order[position], position + 1
            model.progress.fill_((step + 1) / max(config.steps, 1))
            photometric, l2, structural = objective(index, config.stochastic_scatter)
            pose_terms = temporal_pose_losses(poses.all_values(),
                                               config.pose_rotation_scale_mm)
            loss = (photometric + config.pose_magnitude_weight * pose_terms['pose_magnitude'] +
                    config.pose_velocity_weight * pose_terms['pose_velocity'] +
                    config.pose_acceleration_weight * pose_terms['pose_acceleration'])
            network_optimizer.zero_grad(set_to_none=True)
            pose_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            network_optimizer.step()
            if step == config.pose_warmup_steps and config.field_lr_after_warmup_scale != 1:
                for group in network_optimizer.param_groups:
                    group['lr'] *= config.field_lr_after_warmup_scale
            pose_active = step >= config.pose_warmup_steps
            if pose_active:
                pose_optimizer.step()
                poses.project_(config.max_rotation_deg, config.max_translation_mm)
                pose_scheduler.step()
            network_scheduler.step()
            last_loss = float(loss.detach())
            first_loss = last_loss if first_loss is None else first_loss
            if step == 0 or step + 1 == config.steps or (step + 1) % config.log_every == 0:
                history.append({'step': step + 1, 'frame': index, 'loss': last_loss,
                                'photometric_loss': float(photometric.detach()),
                                'l2': float(l2.detach()), 'ssim_loss': float(structural.detach()),
                                **{key: float(value.detach()) for key, value in pose_terms.items()},
                                'pose_active': pose_active})
        with torch.no_grad():
            final_monitor_loss = float(torch.stack(
                [objective(index, False)[0] for index in monitor_indices]).mean())
        optimized_correction = poses.all_values().detach().cpu()
        accepted, acceptance = True, None
        if config.acceptance_monitor_frames:
            acceptance_indices = torch.linspace(0, len(images) - 1,
                                                config.acceptance_monitor_frames).round().long()
            acceptance_indices = sorted(set(acceptance_indices.tolist()))
            with torch.no_grad():
                candidate_transforms = poses(initial)
                initializer_loss = float(torch.stack([
                    objective(index, False, initial)[0] for index in acceptance_indices]).mean())
                candidate_loss = float(torch.stack([
                    objective(index, False, candidate_transforms)[0]
                    for index in acceptance_indices]).mean())
            relative = ((initializer_loss - candidate_loss) /
                        max(abs(initializer_loss), 1e-12))
            accepted = relative >= config.minimum_relative_pose_improvement
            acceptance = {'frames': acceptance_indices,
                          'fixed_field_initializer_loss': initializer_loss,
                          'fixed_field_candidate_loss': candidate_loss,
                          'relative_pose_improvement': relative,
                          'required_relative_improvement':
                              config.minimum_relative_pose_improvement,
                          'accepted': accepted}
        if not config.pose_application_enabled:
            photometric_accepted = accepted
            accepted = False
            acceptance = ({'frames': [], 'accepted': False}
                          if acceptance is None else acceptance)
            acceptance.update({
                'photometric_gate_accepted': photometric_accepted,
                'application_enabled': False,
                'accepted': False,
                'decision_reason': 'disabled_by_validation_observability_audit'})
        elif acceptance is not None:
            acceptance.update({'photometric_gate_accepted': accepted,
                               'application_enabled': True})
        correction = (optimized_correction if accepted else
                      torch.zeros_like(optimized_correction))
        # A rejected candidate is a true fallback, not a zero correction passed
        # through the float32 SE(3) conversion.  The latter can introduce tiny
        # round-off changes and defeats the gate's promise that fallback output
        # is exactly the initializer.
        refined = (apply_pose_corrections(initializer, correction)
                   if accepted else initializer)
        diagnostics = {'config': asdict(config), 'seed': self.seed, 'steps': config.steps,
                       'first_loss': first_loss, 'last_loss': last_loss,
                       'resolved_pose_control_stride': pose_control_stride,
                       'monitor_frames': monitor_indices,
                       'initial_monitor_loss': initial_monitor_loss,
                       'final_monitor_loss': final_monitor_loss,
                       'seconds': time.perf_counter() - started, 'history': history,
                       'correction': correction.numpy(),
                       'optimized_correction': optimized_correction.numpy(),
                       'acceptance': acceptance,
                       'network_state': {key: value.detach().cpu()
                                         for key, value in model.state_dict().items()}}
        return refined, diagnostics
