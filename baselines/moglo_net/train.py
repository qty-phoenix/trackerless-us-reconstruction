"""MoGLo-Net training on TUS-REC2024 using the public loss formulation."""
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from geometry import calibration_tensors, image_points
from training import seed_all, select_device, run_training
from baselines.nr_rec_fus.models.rigid_pose import se3_from_vec
from .dataset import MoGLoDataset
from .models import build_model, transforms_to_motion


def motion_labels(tforms, spatial):
    relative_tool = torch.linalg.inv(tforms[:, :-1]) @ tforms[:, 1:]
    relative_image = torch.linalg.inv(spatial) @ relative_tool @ spatial
    return transforms_to_motion(relative_image)


def objective(model, batch, scale, spatial, config, device):
    frames = batch['frames'].to(device).unsqueeze(2)
    tforms = batch['tforms'].to(device)
    scale_motion = torch.as_tensor(config['motion_scale'], device=device, dtype=frames.dtype)
    spatial_model = config.get('model') == 'moglo_spatial'
    with torch.autocast(device_type=frames.device.type, enabled=False):
        target = motion_labels(tforms, spatial) / scale_motion
    aux_loss = None
    if config.get('mask_weight', 0) and model.training:
        predictions, embedding, _, aux_loss = model(frames, auxiliary=True)
    else:
        predictions, embedding, _ = model(frames)
    predictions, embedding = predictions.float(), embedding.float()
    if spatial_model:
        mme = (predictions - target[:, None]).abs().mean()
        correlation = 1 - F.cosine_similarity(predictions.transpose(0, 1).reshape(predictions.shape[1], -1),
                                              target.flatten()[None], dim=1).mean()
    else:
        mme = (F.smooth_l1_loss(predictions[:, 0], target) +
               F.smooth_l1_loss(predictions[:, 1], target)) / 2
        correlation = (1 - F.cosine_similarity(predictions[:, 0].flatten(1), target.flatten(1), dim=1).mean() +
                       1 - F.cosine_similarity(predictions[:, 1].flatten(1), target.flatten(1), dim=1).mean()) / 2
    # US3D ranks triplets of the final pair embedding using target cosine distances.
    triplet = predictions.new_zeros(())
    if len(frames) >= 3:
        emb = embedding[:, -1]
        y = target[:, -1]
        anchor, left, right = torch.combinations(torch.arange(len(frames), device=frames.device), r=3).T
        cos_left = F.cosine_similarity(y[anchor], y[left])
        cos_right = F.cosine_similarity(y[anchor], y[right])
        dist_left = torch.linalg.vector_norm(emb[anchor] - emb[left], dim=1)
        dist_right = torch.linalg.vector_norm(emb[anchor] - emb[right], dim=1)
        triplet = F.relu((cos_left - cos_right).sign() * (dist_left - dist_right) +
                         config['triplet_margin']).mean()
    loss = (config['mme_weight'] * mme + config['correlation_weight'] * correlation +
            config['triplet_weight'] * triplet)
    with torch.no_grad(), torch.autocast(device_type=frames.device.type, enabled=False):
        predicted_motion = (predictions.mean(1) if spatial_model else predictions[:, 1]) * scale_motion
        true_motion = target * scale_motion
        points = image_points(*frames.shape[-2:], device=device, dtype=frames.dtype)
        predicted_t = se3_from_vec(predicted_motion)
        true_t = se3_from_vec(true_motion)
        predicted_points = (predicted_t @ (scale @ points))[:, :, :3]
        true_points = (true_t @ (scale @ points))[:, :, :3]
        distance = torch.linalg.vector_norm(predicted_points - true_points, dim=2).mean()
        corners = torch.tensor([0, frames.shape[-1] - 1,
                                (frames.shape[-2] - 1) * frames.shape[-1],
                                frames.shape[-2] * frames.shape[-1] - 1], device=device)
        selection = torch.linalg.vector_norm(
            predicted_points[:, 0].index_select(-1, corners) -
            true_points[:, 0].index_select(-1, corners), dim=1).mean()
    auxiliary_metrics = {}
    if config.get('point_supervision'):
        from .point_supervision import displacement_losses
        with torch.autocast(device_type=frames.device.type, enabled=False):
            terms = displacement_losses(predictions.mean(1) * scale_motion, true_motion, config)
            loss = loss + sum(terms.values())
            auxiliary_metrics.update(terms)
    if aux_loss is not None:
        loss = loss + config['mask_weight'] * aux_loss
        auxiliary_metrics['masked_cosine_loss'] = aux_loss
    if config.get('warp_weight', 0) and model.training:
        from .local_matching import warp_correspondence_loss
        warp_loss = warp_correspondence_loss(model, frames[:,0])
        loss = loss + config['warp_weight'] * warp_loss
        auxiliary_metrics['warp_ce'] = warp_loss
    return loss, {**auxiliary_metrics, 'distance_mm': distance, 'MME': mme, 'COR': correlation,
                  'selection_distance_mm': selection,
                  'TRI': triplet, 'motion_mae': (predicted_motion - true_motion).abs().mean()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='baselines/moglo_net/configs/tus_rec2024.json')
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', default=None)
    p.add_argument('--resume', default='')
    p.add_argument('--epochs', type=int)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--steps', '--max-steps', dest='max_steps', type=int, default=0)
    p.add_argument('--val-steps', type=int, default=0)
    a = p.parse_args()
    config = json.loads(Path(a.config).read_text())
    if a.epochs is not None:
        config['epochs'] = a.epochs
    config['method'] = 'moglo_net'
    seed_all(config['seed'])
    device = select_device(a.device)
    scale, spatial = calibration_tensors(Path(config['root']) / 'calib_matrix.csv', device,
                                         size=(config['height'], config['width']))
    train = MoGLoDataset(config['root'], 'train', config['preprocessed'], config['num_samples'],
                         config['sample_range'], (config['height'], config['width']), config['seed'], config['val_windows'],
                         config.get('frame_cache'))
    val = MoGLoDataset(config['root'], 'val', config['preprocessed'], config['num_samples'],
                       config['sample_range'], (config['height'], config['width']), config['seed'], config['val_windows'],
                       config.get('frame_cache'))
    model = build_model(config).to(device)
    if config.get('finetune_from') and not a.resume:
        state = torch.load(config['finetune_from'], map_location=device, weights_only=False)['model']
        if config.get('motion_readout', 'original') != 'original':
            for name in ('local_head', 'global_head'):
                head = getattr(model, name)
                head.initialize_from(state.pop(name+'.weight'), state.pop(name+'.bias'))
                state.update({f'{name}.{k}': v for k, v in head.state_dict().items()})
        if config.get('masked_match'):
            model.warm_start(state)
        else:
            model.load_state_dict(state, strict=True)
    fn = lambda m, b: objective(m, b, scale, spatial, config, device)
    run_training(model, train, val, fn, config, device, a.output or config['output'], config['epochs'],
                 config['batch_size'], config['lr'], a.workers, a.resume, a.max_steps, a.val_steps,
                 config['weight_decay'])


if __name__ == '__main__':
    main()
