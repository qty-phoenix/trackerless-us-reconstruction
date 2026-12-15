"""Train the FairBench CAT-Flow adaptation or its lightweight smoke config."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from geometry import calibration_tensors, image_points
from models_longterm import (euler_xyz_to_matrix, reference_image_points,
                             relative_tool_transforms, transform_points)
from baselines.recon.models import chain_relative
from training import run_training, seed_all, select_device
from .dataset import CATFlowDataset
from .models import (CATFlowModel, chain_pose_deltas, load_cat_flow_encoder_state,
                     matrix_to_pose9, pose9_to_matrix)


def motion_labels(tforms, spatial, translation_scale_mm=1.):
    """Return N pose deltas with an identity pivot in calibrated image space."""
    relative_tool = torch.linalg.inv(tforms[:, :-1]) @ tforms[:, 1:]
    relative_image = torch.linalg.inv(spatial) @ relative_tool @ spatial
    identity = torch.eye(4, device=tforms.device, dtype=tforms.dtype)
    identity = identity.expand(len(tforms), 1, 4, 4)
    matrices = torch.cat((identity, relative_image), 1)
    return matrix_to_pose9(matrices, translation_scale_mm)


def local_pair_objective(params, tforms, scale, spatial, size):
    """Supervise every adjacent tool transform using calibrated image corners."""
    with torch.autocast(device_type=params.device.type, enabled=False):
        predicted = euler_xyz_to_matrix(params.float())
        tforms = tforms.float()
        target = torch.linalg.solve(tforms[:, :-1], tforms[:, 1:])
        image_to_tool = spatial.float() @ scale.float()
        corners = reference_image_points(*size)
        predicted_points = transform_points(predicted, image_to_tool, corners)
        target_points = transform_points(target, image_to_tool, corners)
        difference = predicted_points - target_points
        loss = difference.square().mean()

        with torch.no_grad():
            static_points = (image_to_tool @ corners.to(params.device))[:3]
            relative_rotation = predicted[..., :3, :3] @ target[..., :3, :3].transpose(-1, -2)
            skew = torch.stack((relative_rotation[..., 2, 1] - relative_rotation[..., 1, 2],
                                relative_rotation[..., 0, 2] - relative_rotation[..., 2, 0],
                                relative_rotation[..., 1, 0] - relative_rotation[..., 0, 1]), -1)
            trace = relative_rotation.diagonal(dim1=-2, dim2=-1).sum(-1)
            angle = torch.atan2(skew.norm(dim=-1), trace - 1)
            distance = difference.norm(dim=2).mean()
            metrics = {
                'distance_mm': distance,
                'adjacent_distance_mm': distance,
                'translation_error_mm': (predicted[..., :3, 3] - target[..., :3, 3]).norm(dim=-1).mean(),
                'rotation_error_deg': torch.rad2deg(angle).mean(),
                'predicted_motion_mm': (predicted_points - static_points).norm(dim=2).mean(),
                'zero_motion_distance_mm': (target_points - static_points).norm(dim=2).mean(),
            }
    return loss, metrics


def inplane_residual_objective(predicted, base, tforms, scale, spatial, size):
    """Fit the residual to the x/y displacement error at the image center."""
    with torch.autocast(device_type=predicted.device.type, enabled=False):
        height, width = size
        center = scale.float() @ scale.new_tensor([320.5 * width / 640, 240.5 * height / 480, 0., 1.]).float()
        tforms = tforms.float()
        image_to_tool = spatial.float()
        target = torch.linalg.solve(image_to_tool, torch.linalg.solve(tforms[:, :-1], tforms[:, 1:]) @ image_to_tool)
        difference = ((predicted.float() - target)[..., :2, :] @ center)
        loss = difference.square().mean()
        with torch.no_grad():
            distance = difference.norm(dim=-1).mean()
            baseline_difference = (base.float() - target)[..., :2, :] @ center
            metrics = {'distance_mm': distance,
                       'inplane_center_error_mm': distance,
                       'baseline_inplane_center_error_mm': baseline_difference.norm(dim=-1).mean(),
                       'inplane_correction_mm': (predicted[..., :2, 3] - base[..., :2, 3]).norm(dim=-1).mean()}
    return loss, metrics


def objective(model, batch, scale, spatial, config, device):
    frames = batch['frames'].to(device)
    output_size = int(config['height']), int(config['width'])
    if tuple(frames.shape[-2:]) != output_size:
        batch_size, length = frames.shape[:2]
        frames = F.interpolate(frames.reshape(batch_size * length, 1, *frames.shape[-2:]),
                               size=output_size, mode='bilinear',
                               align_corners=False).reshape(batch_size, length, *output_size)
    tforms = batch['tforms'].to(device)
    if model.pose_head == 'local_pair':
        return local_pair_objective(model(frames), tforms, scale, spatial, output_size)
    if model.pose_head == 'inplane_residual':
        predicted, base = model(frames)
        return inplane_residual_objective(predicted, base, tforms, scale, spatial, output_size)
    if model.pose_head == 'longterm':
        points = reference_image_points(*output_size)
        image_to_tool = spatial @ scale
        predicted_transforms = euler_xyz_to_matrix(model(frames).float())
        target_transforms = relative_tool_transforms(tforms)
        predicted = transform_points(predicted_transforms, image_to_tool, points)
        target = transform_points(target_transforms, image_to_tool, points)
        difference = predicted - target
        pairs = model.dit.pairs
        anchor_edges = pairs[:, 0] == 0
        adjacent_edges = pairs[:, 1] - pairs[:, 0] == 1
        supervision = config.get('longterm_supervision', 'all')
        if supervision not in ('all', 'adjacent'):
            raise ValueError(f'Unknown Long-Term pair supervision: {supervision}')
        supervised_difference = difference[:, adjacent_edges] if supervision == 'adjacent' else difference
        distance = torch.linalg.vector_norm(difference.detach(), dim=2)
        metrics = {
            'distance_mm': distance.mean(),
            'selection_distance_mm': distance[:, 0].mean(),
            'trajectory_distance_mm': distance[:, anchor_edges].mean(),
            'adjacent_distance_mm': distance[:, adjacent_edges].mean(),
        }
        if not model.training:
            trajectory = chain_relative(predicted_transforms[:, adjacent_edges])[:, 1:]
            trajectory_points = transform_points(trajectory, image_to_tool, points)
            metrics['adjacent_trajectory_distance_mm'] = (
                trajectory_points - target[:, anchor_edges]).norm(dim=2).mean().detach()
        return supervised_difference.square().mean(), metrics
    target = motion_labels(tforms, spatial, config['translation_scale_mm'])
    validation_seed = None
    if model.pose_head == 'direct_adjacent':
        proxy_estimate = model(frames)
        loss = F.mse_loss(proxy_estimate, target)
    elif model.training:
        noise = torch.randn_like(target) * config['flow_noise_sigma']
        timestep = torch.rand(len(frames), device=device)
    else:
        # Fixed validation windows must also use fixed flow noise; otherwise
        # checkpoint selection would fluctuate even when weights do not.
        identity = '|'.join(batch['scan_id']) + ':' + str(batch['indices'].tolist())
        digest = hashlib.sha256(identity.encode()).digest()
        validation_seed = config['seed'] + int.from_bytes(digest[:4], 'little')
        generator = torch.Generator(device=device)
        generator.manual_seed(validation_seed)
        noise = torch.randn(target.shape, device=device, dtype=target.dtype,
                            generator=generator) * config['flow_noise_sigma']
        timestep = torch.rand(len(frames), device=device, generator=generator)
    if model.pose_head == 'flow':
        interpolation = timestep[:, None, None]
        noisy = (1 - interpolation) * noise + interpolation * target
        target_velocity = target - noise
        prediction = model(frames, noisy, timestep)
        loss = F.mse_loss(prediction, target_velocity)

    with torch.no_grad():
        # For a linear flow path, this is the clean endpoint implied by the
        # current velocity estimate without running an expensive ODE per batch.
        if model.pose_head == 'flow':
            proxy_estimate = noisy + (1 - interpolation) * prediction
        selected_estimate = proxy_estimate
        if (model.pose_head == 'flow' and not model.training
                and config.get('validation_ode_selection', False)):
            sample_generator = torch.Generator(device=device)
            sample_generator.manual_seed(validation_seed + 0x5F3759DF)
            selected_estimate = model.sample(
                frames, int(config.get('ode_steps', 50)), sample_generator,
                config['flow_noise_sigma'])
        predicted_matrix = pose9_to_matrix(selected_estimate[:, 1],
                                            config['translation_scale_mm'])
        proxy_matrix = pose9_to_matrix(proxy_estimate[:, 1],
                                       config['translation_scale_mm'])
        target_matrix = pose9_to_matrix(target[:, 1],
                                         config['translation_scale_mm'])
        points = scale @ image_points(*frames.shape[-2:], device=device,
                                      dtype=frames.dtype)
        corners = torch.tensor([0, frames.shape[-1] - 1,
                                (frames.shape[-2] - 1) * frames.shape[-1],
                                frames.shape[-2] * frames.shape[-1] - 1], device=device)
        points = points.index_select(-1, corners)
        predicted_points = (predicted_matrix @ points)[:, :3]
        proxy_points = (proxy_matrix @ points)[:, :3]
        target_points = (target_matrix @ points)[:, :3]
        selection = torch.linalg.vector_norm(predicted_points - target_points,
                                             dim=1).mean()
        proxy_selection = torch.linalg.vector_norm(proxy_points - target_points,
                                                   dim=1).mean()
        # The legacy metric above scores only the first adjacent edge.  Score
        # every cumulative pose in the window as well, so checkpoint selection
        # observes the same drift mechanism that dominates full-scan inference.
        predicted_trajectory = chain_pose_deltas(
            selected_estimate, config['translation_scale_mm'])
        proxy_trajectory = chain_pose_deltas(
            proxy_estimate, config['translation_scale_mm'])
        target_trajectory = chain_pose_deltas(target, config['translation_scale_mm'])
        trajectory_points = (predicted_trajectory[:, 1:] @ points)[:, :, :3]
        proxy_trajectory_points = (proxy_trajectory[:, 1:] @ points)[:, :, :3]
        target_trajectory_points = (target_trajectory[:, 1:] @ points)[:, :, :3]
        trajectory_selection = torch.linalg.vector_norm(
            trajectory_points - target_trajectory_points, dim=2).mean()
        proxy_trajectory_selection = torch.linalg.vector_norm(
            proxy_trajectory_points - target_trajectory_points, dim=2).mean()

        predicted_edges = pose9_to_matrix(selected_estimate[:, 1:],
                                           config['translation_scale_mm'])
        target_edges = pose9_to_matrix(target[:, 1:], config['translation_scale_mm'])
        relative_rotation = (predicted_edges[..., :3, :3] @
                             target_edges[..., :3, :3].transpose(-1, -2))
        cosine = ((relative_rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2)
        rotation_error = torch.rad2deg(torch.acos(cosine.clamp(-1, 1))).mean()
        translation_error = torch.linalg.vector_norm(
            predicted_edges[..., :3, 3] - target_edges[..., :3, 3], dim=-1).mean()
    return loss, {'flow_loss': loss.detach(), 'distance_mm': selection,
                  'selection_distance_mm': selection,
                  'proxy_distance_mm': proxy_selection,
                  'trajectory_distance_mm': trajectory_selection,
                  'proxy_trajectory_distance_mm': proxy_trajectory_selection,
                  'translation_error_mm': translation_error,
                  'rotation_error_deg': rotation_error}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='baselines/cat_flow/configs/smoke.json')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output')
    parser.add_argument('--resume', default='')
    parser.add_argument('--encoder-checkpoint', default='',
                        help='Override config encoder checkpoint (for staged MAE runs)')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--steps', '--max-steps', dest='max_steps', type=int, default=0)
    parser.add_argument('--val-steps', type=int, default=0)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.epochs is not None:
        config['epochs'] = args.epochs
    if args.encoder_checkpoint:
        config['encoder_checkpoint'] = args.encoder_checkpoint
    config['method'] = 'cat_flow'
    config.setdefault('pair_time_encoding', False)
    config.setdefault('confidence_value_gate', False)
    config.setdefault('pose_head', 'flow')
    selection_metrics = {'local_pair': 'val_adjacent_distance_mm',
                         'inplane_residual': 'val_inplane_center_error_mm',
                         'longterm': 'val_trajectory_distance_mm'}
    config.setdefault('selection_metric', selection_metrics.get(
        config['pose_head'], 'val_selection_distance_mm'))
    local_pairs = config['pose_head'] in ('local_pair', 'inplane_residual')
    if local_pairs and config['sample_range'] != config['num_samples']:
        raise ValueError('CAT local-pair training requires contiguous frames')
    seed_all(config['seed'])
    device = select_device(args.device)
    size = config['height'], config['width']
    scale, spatial = calibration_tensors(Path(config['root']) / 'calib_matrix.csv',
                                         device, size=size)
    dataset_args = (config['root'], config['preprocessed'], config['num_samples'],
                    config['sample_range'], size, config['seed'], config['val_windows'],
                    config.get('frame_cache'))
    train = CATFlowDataset(dataset_args[0], 'train', *dataset_args[1:])
    val = CATFlowDataset(dataset_args[0], 'val', *dataset_args[1:])
    if local_pairs and config.get('frame_cache'):
        config['frame_cache_size'] = [train.height, train.width]
    selection_val_scans = int(config.get('selection_val_scans', 0))
    if selection_val_scans:
        if not 1 < selection_val_scans <= len(val.rows):
            raise ValueError('selection_val_scans must be in [2, number of validation scans]')
        indices = [round(index * (len(val.rows) - 1) / (selection_val_scans - 1))
                   for index in range(selection_val_scans)]
        val.rows = [val.rows[index] for index in indices]
        val.val_windows = int(config.get('selection_val_windows_per_scan', 1))
        if val.val_windows < 1:
            raise ValueError('selection_val_windows_per_scan must be positive')
    model = CATFlowModel(config).to(device)
    if model.pose_head == 'inplane_residual' and not args.resume:
        baseline_path = Path(config['baseline_checkpoint'])
        baseline = torch.load(baseline_path, map_location='cpu', weights_only=False)
        baseline_config = baseline['config']
        if (baseline.get('method', baseline_config.get('method')) != 'two_frame_cnn' or
                (baseline_config['height'], baseline_config['width']) != size):
            raise ValueError('In-plane residual training requires a TwoFrameCNN checkpoint at the input size')
        model.pose_initializer.load_state_dict(baseline.get('model_ema', baseline['model']))
        print(json.dumps({'frozen_pose_initializer': str(baseline_path.resolve())}), flush=True)
    encoder_checkpoint = config.get('encoder_checkpoint')
    if encoder_checkpoint:
        saved = torch.load(encoder_checkpoint, map_location='cpu', weights_only=False)
        load_report = load_cat_flow_encoder_state(
            model.encoder, saved, config.get('encoder_checkpoint_format', 'auto'))
        print(json.dumps({'loaded_encoder': str(Path(encoder_checkpoint).resolve()),
                          **load_report}), flush=True)
    fn = lambda current, batch: objective(current, batch, scale, spatial, config, device)
    run_training(model, train, val, fn, config, device,
                 args.output or config['output'], config['epochs'], config['batch_size'],
                 config['lr'], args.workers, args.resume, args.max_steps, args.val_steps,
                 config['weight_decay'])


if __name__ == '__main__':
    main()
