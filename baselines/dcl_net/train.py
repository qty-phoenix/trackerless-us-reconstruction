"""Run the paper's case-wise DCL-Net objective on the FairBench splits."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from baselines.dc2_net.dataset import DC2Dataset
from baselines.dc2_net.train import motion_labels, motion_to_matrix, pearson_case_loss, point_metrics
from geometry import calibration_tensors
from training import run_training, seed_all, select_device

from .models import DCLNet


def objective(model, batch, scale, spatial, mean, deviation, device):
    frames = batch['frames'].to(device)
    tforms = batch['tforms'].to(device)
    with torch.autocast(device_type=frames.device.type, enabled=False):
        motion = motion_labels(tforms, spatial, inverse=True)
        target = (motion - mean) / deviation
    prediction, _, _ = model(frames.flatten(0, 1))
    prediction = prediction.float().reshape_as(target)
    mse = F.mse_loss(prediction, target)
    correlation = pearson_case_loss(prediction, target)
    with torch.no_grad(), torch.autocast(device_type=frames.device.type, enabled=False):
        predicted_matrix = torch.linalg.inv(motion_to_matrix(prediction * deviation + mean))
        target_matrix = torch.linalg.inv(motion_to_matrix(motion))
        distance, selection = point_metrics(predicted_matrix, target_matrix, scale, frames.shape[-2:])
    return mse + correlation, {'MSE': mse, 'COR': correlation, 'distance_mm': distance,
                               'selection_distance_mm': selection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='baselines/dcl_net/configs/fairbench_v1.json')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output')
    parser.add_argument('--resume', default='')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--steps', type=int, default=0)
    parser.add_argument('--val-steps', type=int, default=0)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.epochs is not None:
        config['epochs'] = args.epochs
    config['method'] = 'dcl_net'
    seed_all(config['seed'])
    device = select_device(args.device)
    size = config['height'], config['width']
    scale, spatial = calibration_tensors(Path(config['root']) / 'calib_matrix.csv', device, size=size)
    mean = scale.new_tensor(config['motion_mean'])
    deviation = scale.new_tensor(config['motion_scale'])
    if mean.shape != (6,) or deviation.shape != (6,) or not torch.isfinite(mean).all() or not (
            torch.isfinite(deviation) & (deviation > 0)).all():
        parser.error('DCL-Net needs finite means and positive deviations for six motion components')
    datasets = [DC2Dataset(config['root'], split, config['preprocessed'], config['num_samples'],
                           config['case_windows'], size, config['seed'], config['val_windows'],
                           config.get('frame_cache'), spread_windows=True) for split in ('train', 'val')]
    model = DCLNet().to(device)
    loss_fn = lambda m, b: objective(m, b, scale, spatial, mean, deviation, device)
    run_training(model, *datasets, loss_fn, config, device, args.output or config['output'],
                 config['epochs'], config['batch_size'], config['lr'], args.workers, args.resume,
                 args.steps, args.val_steps, config['weight_decay'])


if __name__ == '__main__':
    main()
