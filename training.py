"""Shared reproducible training, validation, history and resumable checkpoints."""
import json
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device(name):
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; explicitly use --device cpu for a smoke test')
    return device


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def atomic_save(value, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def atomic_link_or_copy(source, path):
    """Atomically publish an already-serialized checkpoint as another name."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)
    except OSError:
        shutil.copy2(source, temporary)
    temporary.replace(path)


def plot_history(history, output, title='Training history'):
    """Persist loss curves alongside JSON so every run is visually auditable."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError('matplotlib is required to preserve training plots') from exc
    if not history:
        return
    epochs = [row['epoch'] + 1 for row in history]
    names = [('loss', 'Total loss'), ('reconstruction_loss', 'Reconstruction loss'),
             ('distance_mm', 'Point distance (mm)'),
             ('rigid_distance_mm', 'Rigid point distance (mm)'),
             ('refined_loss', 'Refined point loss'), ('registration_loss', 'Registration loss')]
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 14), sharex=True)
    for axis, (name, label) in zip(axes, names):
        for split, color in (('train', 'tab:blue'), ('val', 'tab:orange')):
            key = f'{split}_{name}'
            if any(key in row for row in history):
                values = [row.get(key, np.nan) for row in history]
                axis.plot(epochs, values, label=split, color=color, linewidth=1.5)
        axis.set_ylabel(label)
        axis.grid(alpha=.25)
        if axis.lines:
            axis.legend(loc='best')
    axes[-1].set_xlabel('Epoch')
    fig.suptitle(title)
    fig.tight_layout()
    for suffix in ('png', 'svg'):
        temporary = output / f'loss_curves.{suffix}.tmp'
        final = output / f'loss_curves.{suffix}'
        fig.savefig(temporary, format=suffix, dpi=160 if suffix == 'png' else None)
        temporary.replace(final)
    plt.close(fig)


def run_training(model, train, val, loss_fn, config, device, output, epochs,
                 batch_size, lr, workers=0, resume='', max_steps=0, val_steps=0,
                 weight_decay=0.):
    device = torch.device(device)
    validate_every = int(config.get('validate_every', 1))
    plot_every = int(config.get('plot_every', 1))
    checkpoint_every = int(config.get('checkpoint_every', 1))
    val_batch_size = int(config.get('val_batch_size', 1))
    effective_batch_size = int(config.get('effective_batch_size') or batch_size)
    if effective_batch_size < batch_size or effective_batch_size % batch_size:
        raise ValueError('effective_batch_size must be a positive multiple of batch_size')
    accumulation_steps = effective_batch_size // batch_size
    grad_clip = config.get('grad_clip')
    if (epochs < 1 or batch_size < 1 or val_batch_size < 1 or
            validate_every < 1 or plot_every < 1 or checkpoint_every < 1 or
            min(max_steps, val_steps, workers) < 0 or
            (grad_clip is not None and grad_clip <= 0)):
        raise ValueError('Invalid training limits')
    train_subjects = {r['subject'] for r in train.rows}
    val_subjects = {r['subject'] for r in val.rows}
    if train_subjects & val_subjects:
        raise ValueError('Train and validation subjects overlap')
    output = Path(output)
    if not resume and any((output / f).exists() for f in ('best.pt', 'last.pt', 'history.json')):
        raise FileExistsError(f'{output} has a previous run; use --resume or a new --output')
    output.mkdir(parents=True, exist_ok=True)
    config = {**config, 'max_steps': max_steps, 'val_steps': val_steps, 'batch_size': batch_size}
    optimizer_name = config.get('optimizer', 'adamw').lower()
    named_trainable_parameters = {name: parameter for name, parameter in model.named_parameters()
                                  if parameter.requires_grad}
    trainable_parameters = list(named_trainable_parameters.values())
    if not trainable_parameters:
        raise ValueError('Model has no trainable parameters')
    fused_optimizer = bool(config.get('fused_optimizer', False))
    if fused_optimizer and device.type != 'cuda':
        raise ValueError('Fused optimizer requires CUDA')
    optimizer_params = trainable_parameters
    if config.get('special_lr_prefix'):
        prefix = config['special_lr_prefix']
        special = [p for n,p in named_trainable_parameters.items() if n.startswith(prefix)]
        base = [p for n,p in named_trainable_parameters.items() if not n.startswith(prefix)]
        if not special or not base or config['special_lr'] <= 0:
            raise ValueError('Invalid optimizer parameter group')
        optimizer_params = [dict(params=base), dict(params=special, lr=config['special_lr'])]
    if optimizer_name == 'adam':
        optimizer = torch.optim.Adam(optimizer_params, lr=lr, weight_decay=weight_decay,
                                     fused=fused_optimizer)
    elif optimizer_name == 'adamw':
        optimizer = torch.optim.AdamW(optimizer_params, lr=lr, weight_decay=weight_decay,
                                      fused=fused_optimizer)
    else:
        raise ValueError(f'Unsupported optimizer: {optimizer_name}')
    scheduler = None
    if config.get('lr_step_size') is not None:
        if config['lr_step_size'] < 1 or not 0 < config.get('lr_gamma', 0) <= 1:
            raise ValueError('Require lr_step_size >= 1 and 0 < lr_gamma <= 1')
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config['lr_step_size'], gamma=config['lr_gamma'])
    amp_enabled = bool(config.get('amp', False))
    amp_name = config.get('amp_dtype', 'float16')
    amp_types = {'float16': torch.float16, 'bfloat16': torch.bfloat16}
    if amp_name not in amp_types:
        raise ValueError(f'Unsupported amp_dtype: {amp_name}')
    if amp_enabled and device.type != 'cuda':
        raise ValueError('AMP training requires CUDA')
    amp_dtype = amp_types[amp_name]
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled and amp_dtype == torch.float16)
    ema_decay = config.get('ema_decay')
    if ema_decay is not None:
        ema_decay = float(ema_decay)
        if not 0 < ema_decay < 1:
            raise ValueError('ema_decay must be in (0,1)')
    ema_warmup_updates = int(config.get('ema_warmup_updates', 0))
    if ema_warmup_updates < 0 or (ema_decay is None and ema_warmup_updates):
        raise ValueError('ema_warmup_updates requires EMA and must be nonnegative')
    ema_state = None
    start, best, history, optimizer_updates_total = 0, float('inf'), [], 0
    if resume:
        checkpoint = torch.load(resume, map_location=device, weights_only=False)
        old = checkpoint.get('config', checkpoint.get('args', {}))
        if old.get('dc2_head_layout', 'linear') != config.get('dc2_head_layout', 'linear'):
            raise ValueError('Resume configuration mismatch: dc2_head_layout')
        for key in ('method', 'stage', 'num_samples', 'sample_range', 'height', 'width', 'model',
                    'volume_shape', 'deform_channels', 'max_displacement_mm', 'margin_mm',
                    'reg_loss_weight', 'smooth_weight', 'refined_loss_weight', 'val_windows', 'seed',
                    'max_steps', 'val_steps', 'batch_size', 'weight_decay', 'motion_scale', 'motion_mean',
                    'lr_step_size', 'lr_gamma', 'case_windows', 'margin', 'mse_weight',
                    'correlation_weight', 'ranking_weight', 'normal_motion_weight', 'normal_motion_scale_mm',
                    'model_layers', 'groups',
                    'base_width', 'optimizer', 'validate_every', 'plot_every',
                    'val_batch_size', 'grad_clip', 'dropout', 'flip_h_prob',
                    'reverse_sweep_prob', 'skip_frame_prob', 'frame_cache', 'frame_cache_size',
                    'pairs_per_scan', 'equivalent_scanwise_epochs', 'train_shuffle',
                    'initialization', 'effective_batch_size', 'patch_size', 'rotation_scale_mm_per_rad',
                    'hidden_dim', 'heads', 'encoder_family', 'encoder_depth', 'encoder_stride', 'query_tokens',
                    'query_depth', 'dit_depth', 'correspondence_temperature',
                    'correspondence_subtract_constant_features',
                    'pair_time_encoding', 'confidence_value_gate', 'pose_head',
                    'encoder_resize_position',
                    'match_tokens', 'pool_context', 'encoder_patch_only',
                    'longterm_supervision',
                    'translation_scale_mm', 'flow_noise_sigma', 'ode_steps',
                    'amp', 'amp_dtype', 'fused_optimizer', 'encoder_trainable',
                    'encoder_checkpoint', 'checkpoint_every', 'link_best_checkpoint',
                    'ema_decay', 'ema_warmup_updates', 'validation_ode_selection',
                    'selection_val_scans', 'selection_val_windows_per_scan', 'baseline_checkpoint',
                    'selection_metric'):
            if key in old and key in config and old[key] != config[key]:
                raise ValueError(f'Resume configuration mismatch: {key}')
        for key in ('special_lr_prefix', 'special_lr', 'fusion_mode', 'evidence_gate'):
            if old.get(key) != config.get(key):
                raise ValueError(f'Resume configuration mismatch: {key}')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if scaler.is_enabled() and checkpoint.get('scaler') is not None:
            scaler.load_state_dict(checkpoint['scaler'])
        if ema_decay is not None and checkpoint.get('ema') is not None:
            ema_state = {name: value.to(device) for name, value in checkpoint['ema'].items()}
        if scheduler is not None:
            if 'scheduler' not in checkpoint:
                raise ValueError('Scheduled training resume requires scheduler state')
            scheduler.load_state_dict(checkpoint['scheduler'])
        start = checkpoint['epoch'] + 1
        history = checkpoint.get('history', [])
        optimizer_updates_total = checkpoint.get(
            'optimizer_updates_total',
            sum(int(row.get('optimizer_steps', 0)) for row in history))
        # Old Long-Term checkpoint selection used random validation windows. Reset
        # best when migrating it to the new fixed validation protocol.
        best = checkpoint.get('best', float('inf')) if checkpoint.get('version') == 2 else float('inf')
        if Path(resume).resolve().parent != output.resolve() and checkpoint.get('version') == 2:
            # A new output directory is a new selection run. Do not retain an
            # inaccessible historical best value without its corresponding weights.
            best = float('inf')
        if 'rng' in checkpoint:
            restore_rng(checkpoint['rng'])
        print(f'Resuming at epoch {start}', flush=True)
    if ema_decay is not None and ema_state is None:
        ema_state = {name: parameter.detach().clone()
                     for name, parameter in named_trainable_parameters.items()}
    if start >= epochs:
        raise ValueError('--epochs is the total target epoch count; checkpoint already reached it')
    selection_metric = config.get('selection_metric', 'val_distance_mm')
    config = {**config, 'max_steps': max_steps, 'val_steps': val_steps,
              'debug_run': bool(max_steps or val_steps), 'selection_metric': selection_metric,
              'validation_protocol': 'fixed_windows_v2', 'epochs': epochs, 'batch_size': batch_size,
              'effective_batch_size': effective_batch_size,
              'gradient_accumulation_steps': accumulation_steps,
              'trainable_parameters': sum(parameter.numel() for parameter in trainable_parameters),
              'amp': amp_enabled, 'amp_dtype': amp_name,
              'fused_optimizer': fused_optimizer,
              'ema_decay': ema_decay,
              'ema_warmup_updates': ema_warmup_updates,
              'lr': optimizer.param_groups[0]['lr'], 'resume': str(resume)}
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    attempt_id = datetime.now(timezone.utc).isoformat()
    raw_log = (output / 'steps.jsonl').open('a', buffering=1)
    try:
        for epoch in range(start, epochs):
            epoch_started = time.perf_counter()
            train.set_epoch(epoch)
            row = {'epoch': epoch}
            run_validation = ((epoch + 1) % validate_every == 0 or epoch + 1 == epochs)
            phases = [('train', train, max_steps)]
            if run_validation:
                phases.append(('val', val, val_steps))
            for split, dataset, cap in phases:
                ema_backup = None
                if split == 'val' and ema_state is not None:
                    ema_backup = {name: parameter.detach().clone()
                                  for name, parameter in named_trainable_parameters.items()}
                    with torch.no_grad():
                        for name, parameter in named_trainable_parameters.items():
                            parameter.copy_(ema_state[name])
                model.train(split == 'train')
                generator = torch.Generator().manual_seed(config['seed'] + epoch)
                shuffle = split == 'train' and config.get('train_shuffle', True)
                loader = DataLoader(dataset, batch_size=(batch_size if split == 'train'
                                                         else val_batch_size),
                                    shuffle=shuffle, num_workers=workers, generator=generator)
                sums, count = {}, 0
                phase_steps = min(len(loader), cap) if cap else len(loader)
                if split == 'train' and phase_steps % accumulation_steps:
                    raise ValueError('Training micro-batches must be divisible by gradient accumulation steps')
                optimizer_steps = 0
                if split == 'train':
                    optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(split == 'train'):
                    for step, batch in enumerate(loader):
                        step_started = time.perf_counter()
                        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                            enabled=amp_enabled):
                            loss, metrics = loss_fn(model, batch)
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f'Non-finite {split} loss at epoch {epoch}, step {step}')
                        if split == 'train':
                            scaler.scale(loss / accumulation_steps).backward()
                            if (step + 1) % accumulation_steps == 0:
                                if grad_clip is not None:
                                    scaler.unscale_(optimizer)
                                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                                scaler.step(optimizer)
                                scaler.update()
                                optimizer_updates_total += 1
                                if ema_state is not None:
                                    with torch.no_grad():
                                        for name, parameter in named_trainable_parameters.items():
                                            if optimizer_updates_total <= ema_warmup_updates:
                                                ema_state[name].copy_(parameter.detach())
                                            else:
                                                ema_state[name].lerp_(parameter.detach(), 1 - ema_decay)
                                optimizer.zero_grad(set_to_none=True)
                                optimizer_steps += 1
                        n = len(batch['frames'])
                        scalars = {}
                        for key, value in {'loss': loss, **metrics}.items():
                            scalar = float(value.detach())
                            if not np.isfinite(scalar):
                                raise FloatingPointError(f'Non-finite metric {key}')
                            sums[key] = sums.get(key, 0.) + scalar * n
                            scalars[key] = scalar
                        raw = {'attempt_id': attempt_id, 'utc': datetime.now(timezone.utc).isoformat(),
                               'epoch': epoch, 'split': split, 'step': step, 'windows': n,
                               'scan_ids': batch.get('scan_id', []), 'metrics': scalars,
                               'lr': optimizer.param_groups[0]['lr'],
                               'step_seconds': time.perf_counter() - step_started}
                        if split == 'train':
                            raw.update(accumulation_steps=accumulation_steps,
                                       optimizer_step=optimizer_steps)
                        if 'indices' in batch:
                            raw['frame_indices'] = batch['indices'].tolist()
                        raw_log.write(json.dumps(raw) + '\n')
                        count += n
                        if split == 'train' and (step + 1) % 50 == 0:
                            print(f'epoch={epoch} step={step+1}/{len(loader)} loss={float(loss.detach()):.5f}', flush=True)
                        if cap and step + 1 >= cap:
                            break
                if not count:
                    raise ValueError(f'{split} dataset is empty')
                row.update({f'{split}_{k}': v / count for k, v in sums.items()})
                row[f'{split}_windows'] = count
                if split == 'train':
                    row['optimizer_steps'] = optimizer_steps
                if ema_backup is not None:
                    with torch.no_grad():
                        for name, parameter in named_trainable_parameters.items():
                            parameter.copy_(ema_backup[name])
            row['lr'] = optimizer.param_groups[0]['lr']
            improved = False
            if run_validation:
                if selection_metric not in row:
                    raise KeyError(f'Selection metric {selection_metric} was not produced')
                improved = row[selection_metric] < best
                best = min(best, row[selection_metric])
            history.append(row)
            if scheduler is not None:
                scheduler.step()
            checkpoint_due = (epoch == 0 or (epoch + 1) % checkpoint_every == 0 or
                              epoch + 1 == epochs or improved)
            if checkpoint_due:
                checkpoint = {'version': 2, 'method': config['method'], 'model': model.state_dict(),
                              'optimizer': optimizer.state_dict(), 'config': config, 'epoch': epoch,
                              'best': best, 'history': history, 'rng': rng_state(),
                              'optimizer_updates_total': optimizer_updates_total,
                              'scaler': scaler.state_dict() if scaler.is_enabled() else None}
                if ema_state is not None:
                    checkpoint['ema'] = ema_state
                    checkpoint['model_ema'] = {
                        name: ema_state[name] if name in ema_state else value
                        for name, value in model.state_dict().items()}
                if scheduler is not None:
                    checkpoint['scheduler'] = scheduler.state_dict()
                last_checkpoint = output / 'last.pt'
                atomic_save(checkpoint, last_checkpoint)
                if improved:
                    best_checkpoint = output / 'best.pt'
                    if config.get('link_best_checkpoint', False):
                        atomic_link_or_copy(last_checkpoint, best_checkpoint)
                    else:
                        atomic_save(checkpoint, best_checkpoint)
            temporary = output / 'history.json.tmp'
            temporary.write_text(json.dumps(history, indent=2) + '\n')
            temporary.replace(output / 'history.json')
            if (epoch + 1) % plot_every == 0 or epoch + 1 == epochs:
                plot_history(history, output, f"{config['method']} training history")
            print(json.dumps(row), flush=True)
            raw_log.write(json.dumps({'attempt_id': attempt_id, 'epoch': epoch, 'event': 'epoch_complete',
                                      'seconds': time.perf_counter() - epoch_started}) + '\n')
    finally:
        raw_log.close()
        train.close()
        val.close()
