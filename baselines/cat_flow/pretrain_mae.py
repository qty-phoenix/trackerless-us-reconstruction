"""Pretrain the CAT-Flow ViT with MAE on FairBench training subjects only."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from training import run_training, seed_all, select_device
from .mae import MAEFrameDataset, MaskedAutoencoder


def objective(model, batch, config, device):
    frames = batch['frames'].to(device, non_blocking=True).float().div_(255.)
    frames = F.interpolate(frames[:, None], size=(config['height'], config['width']),
                           mode='bilinear', align_corners=False).squeeze(1)
    generator = None
    if not model.training:
        identity = str(batch['frame_index'].tolist()).encode()
        seed = config['seed'] + int.from_bytes(hashlib.sha256(identity).digest()[:4], 'little')
        generator = torch.Generator(device=device).manual_seed(seed)
    loss, prediction, target, masked = model(frames, generator)
    with torch.no_grad():
        masked_rmse = ((prediction - target).square().mean(-1)[masked].mean()).sqrt()
    return loss, {'reconstruction_loss': loss.detach(), 'masked_rmse': masked_rmse}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='baselines/cat_flow/configs/mae_fairbench_train.json')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output')
    parser.add_argument('--resume', default='')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--steps', '--max-steps', dest='max_steps', type=int, default=0)
    parser.add_argument('--val-steps', type=int, default=0)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.epochs is not None:
        config['epochs'] = args.epochs
    config['method'] = 'cat_flow_mae'
    config.setdefault('selection_metric', 'val_reconstruction_loss')
    seed_all(config['seed'])
    device = select_device(args.device)
    common = {'preprocessed': config['preprocessed'], 'frame_cache': config['frame_cache'],
              'size': (config['height'], config['width']),
              'val_subjects': config['mae_val_subjects']}
    train = MAEFrameDataset(**common, split='train',
                            frame_stride=config.get('train_frame_stride', 1),
                            max_frames=config.get('max_train_frames', 0))
    val = MAEFrameDataset(**common, split='val',
                          frame_stride=config.get('val_frame_stride', 1),
                          max_frames=config.get('max_val_frames', 0))
    effective_batch = int(config.get('effective_batch_size') or config['batch_size'])
    usable = len(train) // effective_batch * effective_batch
    if not usable:
        raise ValueError('MAE training set is smaller than one effective batch')
    train.entries = train.entries[:usable]
    model = MaskedAutoencoder(config).to(device)
    fn = lambda current, batch: objective(current, batch, config, device)
    run_training(model, train, val, fn, config, device,
                 args.output or config['output'], config['epochs'], config['batch_size'],
                 config['lr'], args.workers, args.resume, args.max_steps, args.val_steps,
                 config['weight_decay'])


if __name__ == '__main__':
    main()
