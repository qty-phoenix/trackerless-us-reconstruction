"""Train the paper-defined DC2-Net losses on the TUS-REC2024 split."""
import argparse
import json
import math
from pathlib import Path
import torch
from torch.nn import functional as F

from geometry import calibration_tensors, image_points
from training import run_training, seed_all, select_device
from baselines.recon.models import dof_to_matrix, matrix_to_dof
from .dataset import DC2Dataset
from .models import DC2Net, native_dc2_motion


def motion_labels(tforms, spatial, inverse=False):
    """Mean neighboring motion for every video segment, in mm and degrees."""
    first, next_ = tforms[..., :-1, :, :], tforms[..., 1:, :, :]
    if inverse:
        first, next_ = next_, first
    relative_tool = torch.linalg.inv(first) @ next_
    relative_image = torch.linalg.inv(spatial) @ relative_tool @ spatial
    dof = matrix_to_dof(relative_image)
    dof = torch.cat((dof[..., :3], torch.rad2deg(dof[..., 3:])), -1)
    return dof.mean(-2)


def pearson_case_loss(prediction, target, eps=1e-6):
    """Pearson loss over the K segments of each scan and every DoF."""
    x = prediction - prediction.mean(1, keepdim=True)
    y = target - target.mean(1, keepdim=True)
    numerator = (x * y).sum(1)
    squared_denominator = x.square().sum(1) * y.square().sum(1)
    valid = squared_denominator > eps**2
    correlation = numerator / squared_denominator.clamp_min(eps**2).sqrt()
    # Constant target axes contain no correlation information.
    return ((1 - correlation) * valid).sum() / valid.sum().clamp_min(1)


def margin_ranking_loss(embedding, target, margin):
    """All valid within-batch anchor/pair rankings from the paper's loss."""
    feature_distance = torch.cdist(embedding, embedding)
    label_distance = torch.cdist(target, target)
    ids = torch.arange(len(embedding), device=embedding.device)
    anchor, left, right = ids[:, None, None], ids[None, :, None], ids[None, None, :]
    coefficient = (label_distance[:, None, :] - label_distance[:, :, None]).sign()
    valid = (left < right) & (anchor != left) & (anchor != right) & (coefficient != 0)
    feature_difference = feature_distance[:, :, None] - feature_distance[:, None, :]
    penalty = F.relu(coefficient * feature_difference + margin)
    return (penalty * valid).sum() / valid.sum().clamp_min(1)


def motion_to_matrix(motion):
    return dof_to_matrix(torch.cat((motion[..., :3], torch.deg2rad(motion[..., 3:])), -1))


def normal_motion_objective(predicted_matrix, target_matrix, center_mm, target_scale):
    """Emphasize segments with substantial displacement normal to the transducer image."""
    predicted = predicted_matrix[..., 2, :] @ center_mm
    target = target_matrix[..., 2, :] @ center_mm
    residual = predicted - target
    weight = 1 + (target.abs() / target_scale).clamp(max=4)
    direction = target.mean(dim=1).sign()
    return (weight * residual.square()).sum() / weight.sum(), (residual * direction[:, None]).mean()


def point_metrics(predicted_matrix, target_matrix, scale, size):
    height, width = size
    points = scale @ image_points(height, width, device=scale.device, dtype=scale.dtype)
    delta = ((predicted_matrix - target_matrix) @ points)[..., :3, :]
    distance = torch.linalg.vector_norm(delta, dim=-2)
    corners = torch.tensor([0, width - 1, (height - 1) * width, height * width - 1], device=scale.device)
    return distance.mean(), distance[:, 0].index_select(-1, corners).mean()


def objective(model, batch, scale, spatial, config, device):
    frames = batch['frames'].to(device)
    tforms = batch['tforms'].to(device)
    batch_size, cases, samples, height, width = frames.shape
    with torch.autocast(device_type=frames.device.type, enabled=False):
        target = motion_labels(tforms, spatial)
    motion_scale = torch.as_tensor(config['motion_scale'], device=device,
                                   dtype=frames.dtype)
    prediction_scaled, embedding, _ = model(frames.reshape(-1, samples, height, width))
    prediction = (prediction_scaled.float() * motion_scale).reshape(batch_size, cases, 6)
    center = scale.new_tensor([320.5 * width / 640, 240.5 * height / 480, 0, 1])
    with torch.autocast(device_type=frames.device.type, enabled=False):
        center_mm = scale @ center
    if config.get('dc2_head_layout', 'linear') != 'linear':
        prediction = native_dc2_motion(prediction, center_mm)
    embedding = embedding.float().reshape(batch_size, cases, -1)
    mse = F.mse_loss(prediction, target)
    correlation = pearson_case_loss(prediction, target)
    ranking = margin_ranking_loss(embedding.flatten(0, 1), target.flatten(0, 1),
                                  config['margin'])
    loss = (config['mse_weight'] * mse + config['correlation_weight'] * correlation +
            config['ranking_weight'] * ranking)
    normal_weight = config.get('normal_motion_weight', 0)
    diagnostics = {}
    with torch.autocast(device_type=frames.device.type, enabled=False):
        predicted_matrix = motion_to_matrix(prediction)
        target_matrix = motion_to_matrix(target)
        if normal_weight:
            # Full-resolution midpoint expressed in the resized pixel grid.
            normal_mse, bias = normal_motion_objective(predicted_matrix, target_matrix, center_mm,
                                                       config['normal_motion_scale_mm'])
            loss = loss + normal_weight * normal_mse
            diagnostics.update(normal_motion_MSE=normal_mse, signed_normal_bias_mm=bias)
        with torch.no_grad():
            distance, selection = point_metrics(predicted_matrix, target_matrix, scale, (height, width))
    return loss, {'distance_mm': distance, 'MSE': mse, 'COR': correlation,
                  'selection_distance_mm': selection,
                  'MARGIN': ranking, 'motion_mae': (prediction - target).abs().mean(), **diagnostics}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='baselines/dc2_net/configs/tus_rec2024.json')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output')
    parser.add_argument('--resume', default='')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--steps', '--max-steps', dest='max_steps', type=int, default=0)
    parser.add_argument('--val-steps', type=int, default=0)
    parser.add_argument('--tiny-model', action='store_true',
                        help='Debug-only shallow model; requires a limited-step run')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.epochs is not None:
        config['epochs'] = args.epochs
    if args.tiny_model:
        if not args.max_steps or not args.val_steps:
            parser.error('--tiny-model is restricted to capped debug runs')
        config.update(model_layers=[1, 1, 1, 1], groups=1, base_width=4)
    config.update(method='dc2_net')
    config.setdefault('selection_metric', 'val_distance_mm')
    if config.get('normal_motion_weight', 0) < 0 or (
            config.get('normal_motion_weight', 0) and config.get('normal_motion_scale_mm', 0) <= 0):
        parser.error('Normal motion supervision requires a nonnegative weight and positive target scale')
    seed_all(config['seed'])
    device = select_device(args.device)
    size = config['height'], config['width']
    scale, spatial = calibration_tensors(Path(config['root']) / 'calib_matrix.csv',
                                         device, size=size)
    datasets = [DC2Dataset(config['root'], split, config['preprocessed'],
                           config['num_samples'], config['case_windows'], size,
                           config['seed'], config['val_windows'], config.get('frame_cache'))
                for split in ('train', 'val')]
    model = DC2Net(tuple(config['model_layers']), config['groups'],
                   config['base_width'], config.get('dc2_head_layout', 'linear')).to(device)
    loss_fn = lambda m, b: objective(m, b, scale, spatial, config, device)
    run_training(model, *datasets, loss_fn, config, device,
                 args.output or config['output'], config['epochs'], config['batch_size'],
                 config['lr'], args.workers, args.resume, args.max_steps, args.val_steps,
                 config['weight_decay'])


if __name__ == '__main__':
    main()
