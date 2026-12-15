#!/usr/bin/env python3
"""Train one method and evaluate both FairBench-v1 holdouts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
import traceback

from run_baseline_experiment import (REPO, command, sha256, snapshot, telemetry,
                                     update, utc, write_json)


METHODS = ('longterm', 'nr_rec_fus', 'moglo_net', 'recon', 'dc2_net',
           'two_frame_cnn', 'cat_flow', 'plppi', 'dcl_net')
CONFIGS = {
    name: REPO / f'baselines/{name}/configs/fairbench_v1.json'
    for name in METHODS if name != 'longterm'
}
FAIR = REPO / 'data/tus-rec2024/preprocessed/fairbench_v1'


def load_history(path, expected_epochs, allow_partial=False, expected_train_windows=960,
                 expected_optimizer_steps=120):
    history = json.loads(path.read_text())
    valid_length = (len(history) == expected_epochs or
                    (allow_partial and 0 < len(history) < expected_epochs))
    if not valid_length:
        raise RuntimeError(f'{path}: expected {expected_epochs} epochs, found {len(history)}')
    if [row.get('epoch') for row in history] != list(range(len(history))):
        raise RuntimeError(f'{path}: epochs are not contiguous from zero')
    if any(row.get('train_windows') != expected_train_windows or
           row.get('optimizer_steps') != expected_optimizer_steps
           for row in history):
        raise RuntimeError(
            f'{path}: training did not preserve {expected_train_windows} items and '
            f'{expected_optimizer_steps} updates per epoch')
    return history


def evaluate_manifest(out, method, gpu, checkpoint, name, extra=(), tag='', resume=False,
                      evaluator='evaluate.py'):
    manifest = FAIR / f'{name}.jsonl'
    suffix = name + (('_' + tag) if tag else '')
    output = out / method / suffix
    metrics_path = output / 'metrics.json'
    if not (resume and metrics_path.exists()):
        continuation = ('--resume',) if resume and (output / 'per_scan.jsonl').exists() else ()
        command(out, method, gpu, suffix, [
            evaluator, '--checkpoint', str(checkpoint), '--method', method,
            '--device', 'cuda', '--cpu-threads', '4', '--chunk-size', '131072',
            '--manifest', str(manifest), '--output', str(output), *extra, *continuation])
    metrics = json.loads(metrics_path.read_text())
    expected = 120 if name == 'internal_test' else 72
    if metrics['partial'] or metrics['scan_count'] != expected:
        raise RuntimeError(f'{method} {suffix}: incomplete evaluation')
    if (Path(metrics['checkpoint']) != checkpoint.resolve() or
            Path(metrics['manifest']) != manifest.resolve()):
        raise RuntimeError(f'{method} {suffix}: evaluation inputs do not match this job')
    return metrics


def recover_training(training, expected_epochs, resume, expected_train_windows=960,
                     expected_optimizer_steps=120):
    history = training / 'history.json'
    if not resume or not training.exists():
        return None, None
    best, last = training / 'best.pt', training / 'last.pt'
    if not history.exists():
        raise RuntimeError(f'Cannot safely resume incomplete training directory: {training}')
    rows = load_history(history, expected_epochs, allow_partial=True,
                        expected_train_windows=expected_train_windows,
                        expected_optimizer_steps=expected_optimizer_steps)
    if len(rows) == expected_epochs:
        if not best.exists():
            raise RuntimeError(f'Complete training has no best.pt checkpoint: {training}')
        return best, None
    if not last.exists():
        raise RuntimeError(f'Incomplete training has no last.pt checkpoint: {training}')
    return None, last


def train(out, method, gpu, seed, resume=False, config_override=''):
    folder = out / method
    if method == 'longterm':
        training = folder / 'training'
        checkpoint, resume_checkpoint = recover_training(training, 450, resume)
        if checkpoint is not None:
            return checkpoint
        training_args = [
            'train_longterm.py', '--root', 'data/tus-rec2024',
            '--preprocessed', str(FAIR), '--output', str(training),
            '--frame-cache', 'data/tus-rec2024/preprocessed/two_frame_cnn_fairbench_120x160',
            '--epochs', '450', '--batch-size', '8', '--effective-batch-size', '8',
            '--val-batch-size', '8', '--workers', '4', '--num-samples', '10',
            '--sample-range', '10', '--val-windows', '16', '--lr', '0.0001',
            '--optimizer', 'adam', '--weight-decay', '0', '--grad-clip', '3',
            '--validate-every', '25', '--plot-every', '25', '--seed', str(seed),
            '--device', 'cuda']
        if resume_checkpoint is not None:
            training_args += ['--resume', str(resume_checkpoint)]
        command(out, method, gpu, 'training', training_args)
        load_history(training / 'history.json', 450)
        return training / 'best.pt'

    config_source = Path(config_override) if config_override else CONFIGS[method]
    config = json.loads(config_source.read_text())
    config['seed'] = seed
    if method == 'recon':
        backbone = folder / 'backbone'
        discriminator = folder / 'discriminator'
        config.update(backbone_output=str(backbone), output=str(discriminator))
        config_path = folder / 'train_config.json'
        write_json(config_path, config)
        checkpoint, discriminator_resume = recover_training(
            discriminator, config['discriminator_epochs'], resume)
        if checkpoint is not None:
            return checkpoint
        backbone_checkpoint, backbone_resume = recover_training(
            backbone, config['backbone_epochs'], resume)
        if backbone_checkpoint is None:
            backbone_args = [
                '-m', 'baselines.recon.train', '--stage', 'backbone', '--config',
                str(config_path), '--device', 'cuda', '--workers', '4',
                '--no-imagenet-pretrained']
            if backbone_resume is not None:
                backbone_args += ['--resume', str(backbone_resume)]
            command(out, method, gpu, 'backbone_training', backbone_args)
            load_history(backbone / 'history.json', config['backbone_epochs'])
            backbone_checkpoint = backbone / 'best.pt'
        discriminator_args = [
            '-m', 'baselines.recon.train', '--stage', 'discriminator', '--config',
            str(config_path), '--backbone-checkpoint', str(backbone_checkpoint),
            '--device', 'cuda', '--workers', '4']
        if discriminator_resume is not None:
            discriminator_args += ['--resume', str(discriminator_resume)]
        command(out, method, gpu, 'discriminator_training', discriminator_args)
        load_history(discriminator / 'history.json', config['discriminator_epochs'])
        return discriminator / 'best.pt'

    training = folder / 'training'
    effective_batch = int(config.get('effective_batch_size') or config['batch_size'])
    expected_train_windows = 960
    if expected_train_windows % effective_batch:
        raise RuntimeError(
            f'FairBench train size {expected_train_windows} is not divisible by effective batch '
            f'{effective_batch}')
    expected_optimizer_steps = expected_train_windows // effective_batch
    checkpoint, resume_checkpoint = recover_training(
        training, config['epochs'], resume,
        expected_train_windows=expected_train_windows,
        expected_optimizer_steps=expected_optimizer_steps)
    if checkpoint is not None:
        return checkpoint
    config['output'] = str(training)
    config_path = folder / 'train_config.json'
    write_json(config_path, config)
    modules = {'nr_rec_fus': 'baselines.nr_rec_fus.train',
               'moglo_net': 'baselines.moglo_net.train',
               'dc2_net': 'baselines.dc2_net.train',
               'dcl_net': 'baselines.dcl_net.train',
               'two_frame_cnn': 'baselines.two_frame_cnn.train',
               'cat_flow': 'baselines.cat_flow.train',
               'plppi': 'baselines.plppi.train'}
    training_args = [
        '-m', modules[method], '--config', str(config_path), '--device', 'cuda',
        '--workers', str(config.get('workers', 0 if method == 'cat_flow' else 4))]
    if resume_checkpoint is not None:
        training_args += ['--resume', str(resume_checkpoint)]
    command(out, method, gpu, 'training', training_args)
    load_history(training / 'history.json', config['epochs'],
                 expected_train_windows=expected_train_windows,
                 expected_optimizer_steps=expected_optimizer_steps)
    return training / 'best.pt'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--resume', action='store_true',
                        help='Reuse a complete existing training stage and finish missing evaluation')
    parser.add_argument('--config', default='',
                        help='Override the selected method config (for audited adaptation tracks)')
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    folder = out / args.method
    folder.mkdir(exist_ok=args.resume)
    update(out, 'experiment', state='resuming' if args.resume else 'initializing',
           protocol='FairBench-v1', seed=args.seed, error=None, traceback=None)
    if args.resume:
        update(out, args.method, state='resuming', error=None, traceback=None)
    done, monitor = threading.Event(), None
    min_gpus = 1 if args.method in ('plppi', 'dc2_net', 'dcl_net') else 2
    try:
        if not args.resume:
            snapshot(out, min_gpus=min_gpus)
            write_json(out / 'protocol.json', json.loads((FAIR / 'metadata.json').read_text()))
        else:
            resume_snapshot = out / 'resume_snapshot'
            resume_snapshot.mkdir(exist_ok=True)
            snapshot(resume_snapshot, min_gpus=min_gpus)
        monitor = threading.Thread(target=telemetry, args=(out, done), daemon=True)
        monitor.start()
        checkpoint = train(out, args.method, args.gpu, args.seed, args.resume, args.config)
        primary_extra = ('--rigid-only',) if args.method == 'nr_rec_fus' else ()
        evaluator = 'evaluate.py'
        if args.method == 'dc2_net':
            config = json.loads((folder / 'training' / 'config.json').read_text())
            if config.get('dc2_head_layout', 'linear') != 'linear':
                # Use the study's verified full-resolution affine CPU scorer.
                primary_extra = ('--metric-device', 'cpu')
                evaluator = 'ccfa-workfiles/experiments/motion-decomposition/evaluate_dc2.py'
        resume_eval = args.resume and args.method in ('plppi', 'dc2_net', 'dcl_net')
        results = {
            'internal_test': evaluate_manifest(out, args.method, args.gpu, checkpoint,
                                               'internal_test', primary_extra, resume=resume_eval,
                                               evaluator=evaluator),
            'external_val': evaluate_manifest(out, args.method, args.gpu, checkpoint,
                                              'external_val', primary_extra, resume=resume_eval,
                                              evaluator=evaluator)}
        if args.method == 'nr_rec_fus':
            results['internal_test_native'] = evaluate_manifest(
                out, args.method, args.gpu, checkpoint, 'internal_test', tag='native')
            results['external_val_native'] = evaluate_manifest(
                out, args.method, args.gpu, checkpoint, 'external_val', tag='native')
        if args.method == 'recon':
            results['internal_test_offline'] = evaluate_manifest(
                out, args.method, args.gpu, checkpoint, 'internal_test',
                ('--online-epochs', '0'), 'offline')
            results['external_val_offline'] = evaluate_manifest(
                out, args.method, args.gpu, checkpoint, 'external_val',
                ('--online-epochs', '0'), 'offline')
        write_json(out / 'comparison.json', results)
        update(out, args.method, state='complete', phase='complete', gpu=args.gpu,
               checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
               internal_test=results['internal_test']['mean'],
               external_val=results['external_val']['mean'], ended_utc=utc(),
               error=None, traceback=None)
        update(out, 'experiment', state='complete', ended_utc=utc(),
               error=None, traceback=None)
        budget = 'Training budget: 432,000 method-native items, effective batch 8, 54,000 optimizer updates.'
        training_config_path = out / args.method / 'training' / 'config.json'
        if args.method == 'cat_flow' and training_config_path.exists():
            training_config = json.loads(training_config_path.read_text())
            effective_batch = int(training_config['effective_batch_size'])
            train_items = 960 * int(training_config['epochs'])
            budget = (f'Training budget: {train_items:,} method-native items, effective batch '
                      f'{effective_batch}, {train_items // effective_batch:,} optimizer updates.')
        lines = [f'# FairBench-v1: {args.method}, seed {args.seed}', '',
                 'Subject-disjoint train/selection/internal/external split: 000–039 / 040–044 / 045–049 / 050–052.',
                 budget,
                 'All results cover complete full-resolution scans.', '']
        for name, metrics in results.items():
            mean = metrics['mean']
            keys = ('GPE', 'GLE', 'LPE', 'LLE')
            if args.method == 'plppi':
                keys += ('DE', 'FD', 'FE', 'elevational_RMSE_mm',
                         'inference_seconds', 'peak_gpu_memory_MiB')
            lines += [f'## {name}', '',
                      '| ' + ' | '.join(keys) + ' |',
                      '| ' + ' | '.join('---:' for _ in keys) + ' |',
                      '| ' + ' | '.join(f"{mean[key]:.6f}" for key in keys) + ' |', '']
        (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
        checksums = {}
        for path in sorted(out.rglob('*')):
            if path.is_file() and path.name not in ('artifacts_sha256.json', 'status.json',
                                                    'gpu_telemetry.jsonl'):
                checksums[str(path.relative_to(out))] = sha256(path)
        write_json(out / 'artifacts_sha256.json', checksums)
        if evaluator != 'evaluate.py' and out.is_relative_to(REPO / 'runs/dc2_motion_decomposition'):
            # Publish completed splits while the remaining seeds are training.
            # The campaign performs its own strict final aggregation after all jobs.
            interim = Path(evaluator).with_name('score_dc2_heads.py')
            refreshed = subprocess.run([sys.executable, '-B', str(interim), '--available'], cwd=REPO)
            if refreshed.returncode:
                print(f'Interim report refresh exited {refreshed.returncode}', flush=True)
        print(json.dumps({'output': str(out), 'results': {k: v['mean'] for k, v in results.items()}}),
              flush=True)
    except BaseException as exc:
        update(out, args.method, state='failed', error=str(exc), traceback=traceback.format_exc())
        update(out, 'experiment', state='failed', error=str(exc))
        raise
    finally:
        done.set()
        if monitor is not None:
            monitor.join(timeout=10)


if __name__ == '__main__':
    main()
