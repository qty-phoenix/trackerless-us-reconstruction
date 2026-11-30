"""Per-scan GAU-NeRF refinement with no tracked-pose access."""
from dataclasses import asdict, dataclass
import time

import numpy as np
import torch
from torch.nn import functional as F

from geometry import ScanPrediction
from baselines.pose_refinement import temporal_pose_losses
from .models import (GAUField, GAUPoseCorrections, GeometryAwareGradient,
                     pose_delta)
from .rendering import SeparablePSF, linear_probe_points, render_acoustic


@dataclass(frozen=True)
class GAUNeRFConfig:
    steps: int = 200000
    height: int = 120
    width: int = 160
    source_height: int = 480
    source_width: int = 640
    network_depth: int = 8
    network_width: int = 256
    frequencies: int = 10
    c2f_start: float = .1
    c2f_end: float = .5
    gradient_q: float = .4
    rays_per_update: int = 16384
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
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
    max_reflection: float = .34
    stochastic_masks: bool = True
    log_every: int = 100

    def validate(self):
        if (self.steps < 0 or min(self.height, self.width) < 2 or
                min(self.source_height, self.source_width) < 2 or
                self.rays_per_update < 1):
            raise ValueError('Invalid GAU-NeRF budget or image size')
        if not 0 <= self.gradient_q <= 1:
            raise ValueError('gradient_q must be in [0,1]')
        if min(self.learning_rate, self.weight_decay, self.pose_rotation_lr_scale,
               self.pose_translation_lr_scale, self.field_lr_after_warmup_scale,
               self.pose_magnitude_weight, self.pose_velocity_weight,
               self.pose_acceleration_weight, self.max_rotation_deg,
               self.max_translation_mm) < 0:
            raise ValueError('Optimizer values must be nonnegative')
        if (self.pose_warmup_steps < 0 or self.pose_warmup_steps > self.steps or
                self.pose_control_stride < 0 or self.pose_rotation_scale_mm <= 0 or
                self.acceptance_monitor_frames < 0 or
                self.minimum_relative_pose_improvement < 0):
            raise ValueError('Invalid pose refinement schedule')
        return self


def apply_pose_corrections(initializer, correction):
    if correction.shape != (len(initializer.tool_global), 6):
        raise ValueError('Corrections must be [N,6]')
    image_initial = initializer.image_global().to(device=correction.device,
                                                   dtype=correction.dtype)
    image_refined = pose_delta(correction) @ image_initial
    spatial = initializer.image_mm_to_tool.to(device=correction.device,
                                               dtype=correction.dtype)
    tool_refined = spatial @ image_refined @ torch.linalg.inv(spatial)
    return ScanPrediction(tool_refined.detach().cpu().double(),
                          initializer.pixel_to_mm.detach().cpu().double(),
                          initializer.image_mm_to_tool.detach().cpu().double())


class GAUNeRFRefiner:
    """Jointly fit a GAU acoustic field, PSF and pose table for one scan.

    Only frames and an image-only initializer are accepted. Reference poses are
    intentionally absent from this interface and are opened by the runner only
    after :meth:`refine` returns.
    """
    def __init__(self, config=GAUNeRFConfig(), device='cuda', seed=0):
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
                                  mode='bilinear', align_corners=False).round_()
        return value[:, 0].div_(255)

    def refine(self, frames, initializer):
        config = self.config
        images = self._frames(frames)
        if len(initializer.tool_global) != len(images):
            raise ValueError('Initializer and frame count differ')
        torch.manual_seed(self.seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(self.seed)
        field = GAUField(config.network_depth, config.network_width, config.frequencies,
                         (config.c2f_start, config.c2f_end)).to(self.device)
        psf = SeparablePSF(config.height, config.width).to(self.device)
        pose_control_stride = (len(images) - 1 if config.pose_control_stride == 0
                               else config.pose_control_stride)
        poses = GAUPoseCorrections(len(images), pose_control_stride).to(self.device)
        gradient = GeometryAwareGradient(max(config.steps, 1), config.gradient_q)
        initial = initializer.image_global().to(self.device, torch.float32)
        resize = torch.diag(torch.tensor([config.source_width / config.width,
                                          config.source_height / config.height, 1., 1.],
                                         device=self.device, dtype=torch.float32))
        pixel_to_mm = initializer.pixel_to_mm.to(self.device, torch.float32) @ resize
        field_optimizer = torch.optim.Adam([*field.parameters(), *psf.parameters()],
                                           lr=config.learning_rate, betas=(.9, .99),
                                           eps=1e-9, weight_decay=config.weight_decay)
        pose_optimizer = torch.optim.Adam([
            {'params': [poses.rotation],
             'lr': config.learning_rate * config.pose_rotation_lr_scale},
            {'params': [poses.translation],
             'lr': config.learning_rate * config.pose_translation_lr_scale}],
            betas=(.9, .99), eps=1e-9, weight_decay=config.weight_decay)
        cpu_generator = torch.Generator().manual_seed(self.seed)
        device_generator = torch.Generator(device=self.device).manual_seed(self.seed)
        order = torch.randperm(len(images), generator=cpu_generator).tolist()
        position, history, started = 0, [], time.perf_counter()
        first_loss = last_loss = None

        def render(index, stochastic, step=None, corrected=None):
            corrected = poses(initial) if corrected is None else corrected
            points = linear_probe_points(corrected[index], pixel_to_mm, config.height,
                                         config.width, stratified=stochastic)
            if step is not None:
                gradient.attach(points, step, key=index)
            return render_acoustic(field, points, psf, config.max_reflection, stochastic)

        monitor_indices = sorted(set((0, len(images) // 2, len(images) - 1)))
        with torch.no_grad():
            initial_monitor_loss = float(torch.stack([
                F.mse_loss(render(index, False)['intensity_map'].T, images[index])
                for index in monitor_indices]).mean())
        for step in range(config.steps):
            if position == len(order):
                order = torch.randperm(len(images), generator=cpu_generator).tolist()
                position = 0
            index, position = order[position], position + 1
            field.progress.fill_((step + 1) / max(config.steps, 1))
            prediction = render(index, config.stochastic_masks, step)['intensity_map'].T
            count = min(config.rays_per_update, config.height * config.width)
            selected = torch.randperm(config.height * config.width, device=self.device,
                                      generator=device_generator)[:count]
            photometric = F.mse_loss(prediction.flatten()[selected],
                                     images[index].flatten()[selected])
            pose_terms = temporal_pose_losses(poses.all_values(),
                                               config.pose_rotation_scale_mm)
            loss = (photometric + config.pose_magnitude_weight * pose_terms['pose_magnitude'] +
                    config.pose_velocity_weight * pose_terms['pose_velocity'] +
                    config.pose_acceleration_weight * pose_terms['pose_acceleration'])
            field_optimizer.zero_grad(set_to_none=True)
            pose_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            field_optimizer.step()
            if step == config.pose_warmup_steps and config.field_lr_after_warmup_scale != 1:
                for group in field_optimizer.param_groups:
                    group['lr'] *= config.field_lr_after_warmup_scale
            pose_active = step >= config.pose_warmup_steps
            if pose_active:
                pose_optimizer.step()
                poses.project_(config.max_rotation_deg, config.max_translation_mm)
            last_loss = float(loss.detach())
            first_loss = last_loss if first_loss is None else first_loss
            if step == 0 or step + 1 == config.steps or (step + 1) % config.log_every == 0:
                history.append({'step': step + 1, 'frame': index, 'loss': last_loss,
                                'photometric_loss': float(photometric.detach()),
                                'gradient_weight': gradient.weight(step),
                                **{key: float(value.detach()) for key, value in pose_terms.items()},
                                'pose_active': pose_active})
        with torch.no_grad():
            final_monitor_loss = float(torch.stack([
                F.mse_loss(render(index, False)['intensity_map'].T, images[index])
                for index in monitor_indices]).mean())
        optimized_correction = poses.all_values().detach().cpu()
        accepted, acceptance = True, None
        if config.acceptance_monitor_frames:
            acceptance_indices = torch.linspace(0, len(images) - 1,
                                                config.acceptance_monitor_frames).round().long()
            acceptance_indices = sorted(set(acceptance_indices.tolist()))
            with torch.no_grad():
                candidate_transforms = poses(initial)
                initializer_loss = float(torch.stack([
                    F.mse_loss(render(index, False, corrected=initial)['intensity_map'].T,
                               images[index]) for index in acceptance_indices]).mean())
                candidate_loss = float(torch.stack([
                    F.mse_loss(render(index, False, corrected=candidate_transforms)
                               ['intensity_map'].T, images[index])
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
        # Preserve an exact initializer fallback when the image-only gate
        # rejects the optimized candidate; applying an all-zero float32 update
        # would still add numerical round-off during the SE(3) reconstruction.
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
                       'field_state': {key: value.detach().cpu()
                                       for key, value in field.state_dict().items()},
                       'psf_state': {key: value.detach().cpu()
                                     for key, value in psf.state_dict().items()},
                       'gradient_implementation':
                           'previous realized coordinate gradient keyed by frame; pose path only'}
        return refined, diagnostics
