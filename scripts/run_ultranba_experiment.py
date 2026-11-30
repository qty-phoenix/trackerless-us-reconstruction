#!/usr/bin/env python3
"""Evaluate Long-Term before/after per-scan UltraNBA refinement.

The ordering in this file is intentional: frames are loaded, image-only
initialization and refinement finish, and only then are reference poses opened.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from baselines.ultranba import UltraNBAConfig, UltraNBARefiner
from geometry import ScanPrediction, score_scan
from inference import Predictor


METRICS = ('GPE', 'GLE', 'LPE', 'LLE')


def scan_seed(seed, scan_id):
    digest = hashlib.sha256(f'{seed}:{scan_id}'.encode()).digest()
    return int.from_bytes(digest[:4], 'little')


def mean_rows(rows, prefix=''):
    return {key: float(np.mean([row[prefix + key] for row in rows])) for key in METRICS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, help='Same-seed Long-Term best.pt')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--root', default='data/tus-rec2024')
    parser.add_argument('--frame-cache',
                        default='data/tus-rec2024/preprocessed/two_frame_cnn_fairbench_120x160',
                        help='Unified uint8 cache root; only frames are read')
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, required=True,
                        help='Per-scan test-time updates; public config is 200000')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--metric-device', default='cpu')
    parser.add_argument('--max-scans', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--chunk-size', type=int, default=131072)
    parser.add_argument('--network-depth', type=int, default=8)
    parser.add_argument('--network-width', type=int, default=128)
    parser.add_argument('--frequencies', type=int, default=16)
    parser.add_argument('--height', type=int, default=120)
    parser.add_argument('--width', type=int, default=160)
    parser.add_argument('--pose-control-stride', type=int, default=1,
                        help='Control spacing; 0 means one segment over the full scan')
    parser.add_argument('--pose-rotation-lr-scale', type=float, default=1.)
    parser.add_argument('--pose-translation-lr-scale', type=float, default=1.)
    parser.add_argument('--pose-warmup-steps', type=int, default=0)
    parser.add_argument('--field-lr-after-warmup-scale', type=float, default=1.)
    parser.add_argument('--pose-magnitude-weight', type=float, default=0.)
    parser.add_argument('--pose-velocity-weight', type=float, default=0.)
    parser.add_argument('--pose-acceleration-weight', type=float, default=0.)
    parser.add_argument('--max-rotation-deg', type=float, default=0.)
    parser.add_argument('--max-translation-mm', type=float, default=0.)
    parser.add_argument('--acceptance-monitor-frames', type=int, default=0)
    parser.add_argument('--minimum-relative-pose-improvement', type=float, default=0.)
    parser.add_argument('--disable-pose-application', action='store_true',
                        help='Audit the optimized candidate but always return the initializer')
    parser.add_argument('--deterministic-scatter', action='store_true',
                        help='Debug-only expected-density renderer')
    args = parser.parse_args()
    if args.steps < 0 or args.max_scans < 0:
        parser.error('Step and scan limits must be nonnegative')
    root, manifest, output = Path(args.root), Path(args.manifest), Path(args.output)
    frame_cache = Path(args.frame_cache)
    cache_metadata = json.loads((frame_cache / 'metadata.json').read_text())
    if (not cache_metadata.get('complete') or cache_metadata.get('height') != args.height or
            cache_metadata.get('width') != args.width or cache_metadata.get('dtype') != 'uint8'):
        raise ValueError(f'Incomplete or incompatible unified frame cache: {frame_cache}')
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    selected = rows[:args.max_scans] if args.max_scans else rows
    output.mkdir(parents=True, exist_ok=args.resume)
    path = output / 'per_scan.jsonl'
    completed = ([json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                 if path.exists() else [])
    if completed and not args.resume:
        raise FileExistsError(f'{path} exists; pass --resume or choose a new output')
    if [row['scan_id'] for row in completed] != [row['id'] for row in selected[:len(completed)]]:
        raise ValueError('Existing per-scan rows are not an exact manifest prefix')
    predictor = Predictor(args.checkpoint, args.device, 'longterm')
    config = UltraNBAConfig(steps=args.steps, height=args.height, width=args.width,
                            network_depth=args.network_depth, network_width=args.network_width,
                            frequencies=args.frequencies,
                            pose_control_stride=args.pose_control_stride,
                            pose_rotation_lr_scale=args.pose_rotation_lr_scale,
                            pose_translation_lr_scale=args.pose_translation_lr_scale,
                            pose_warmup_steps=args.pose_warmup_steps,
                            field_lr_after_warmup_scale=args.field_lr_after_warmup_scale,
                            pose_magnitude_weight=args.pose_magnitude_weight,
                            pose_velocity_weight=args.pose_velocity_weight,
                            pose_acceleration_weight=args.pose_acceleration_weight,
                            max_rotation_deg=args.max_rotation_deg,
                            max_translation_mm=args.max_translation_mm,
                            acceptance_monitor_frames=args.acceptance_monitor_frames,
                            minimum_relative_pose_improvement=
                                args.minimum_relative_pose_improvement,
                            pose_application_enabled=not args.disable_pose_application,
                            stochastic_scatter=not args.deterministic_scatter)
    for row in selected[len(completed):]:
        # No tforms/landmark handle is opened before both image-only stages finish.
        with h5py.File(root / row['frames_path'], 'r') as source:
            frames = source['frames'][:]
        cached_frames = np.load(frame_cache / 'frames' / f"{row['id']}.npy", mmap_mode='r')
        if len(cached_frames) != len(frames):
            raise ValueError(f'Frame cache length mismatch for {row["id"]}')
        started = time.perf_counter()
        initializer = predictor.predict_scan(frames, root / 'calib_matrix.csv')
        initializer_seconds = time.perf_counter() - started
        refiner = UltraNBARefiner(config, args.device, scan_seed(args.seed, row['id']))
        refined, diagnostics = refiner.refine(cached_frames, initializer)
        total_seconds = time.perf_counter() - started

        with h5py.File(root / row['tforms_path'], 'r') as source:
            reference = source['tforms'][:]
        with h5py.File(root / row['landmarks_path'], 'r') as source:
            landmarks = source[row['landmarks_key']][:]
        metric_device = torch.device(args.metric_device)
        def move(prediction):
            return ScanPrediction(prediction.tool_global.to(metric_device),
                                  prediction.pixel_to_mm.to(metric_device),
                                  prediction.image_mm_to_tool.to(metric_device))
        initial_metrics = score_scan(move(initializer), reference, landmarks,
                                     chunk_size=args.chunk_size)
        refined_metrics = score_scan(move(refined), reference, landmarks,
                                     chunk_size=args.chunk_size)
        result = {'scan_id': row['id'], 'num_frames': len(frames),
                  **{f'initial_{key}': value for key, value in initial_metrics.items()},
                  **refined_metrics, 'initializer_seconds': initializer_seconds,
                  'refinement_seconds': diagnostics['seconds'],
                  'inference_seconds': total_seconds,
                  'first_loss': diagnostics['first_loss'],
                  'last_loss': diagnostics['last_loss'],
                  'initial_monitor_loss': diagnostics['initial_monitor_loss'],
                  'final_monitor_loss': diagnostics['final_monitor_loss']}
        completed.append(result)
        with path.open('a') as stream:
            stream.write(json.dumps(result) + '\n')
        scan_output = output / row['id']
        scan_output.mkdir(parents=True, exist_ok=True)
        optimized_correction = diagnostics.pop('optimized_correction')
        np.savez_compressed(scan_output / 'prediction.npz',
                            tool_global=refined.tool_global.numpy(),
                            initializer_tool_global=initializer.tool_global.numpy(),
                            pixel_to_mm=refined.pixel_to_mm.numpy(),
                            image_mm_to_tool=refined.image_mm_to_tool.numpy(),
                            correction=diagnostics.pop('correction'),
                            optimized_correction=optimized_correction)
        torch.save({'method': 'ultranba_acoustic_field',
                    'config': config.__dict__, 'scan_id': row['id'],
                    'seed': diagnostics['seed'],
                    'model': diagnostics.pop('network_state')}, scan_output / 'field.pt')
        (scan_output / 'optimization.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
        print(json.dumps(result), flush=True)
    summary = {'method': 'longterm+ultranba', 'role': 'supplementary_test_time_refinement',
               'seed': args.seed, 'checkpoint': str(Path(args.checkpoint).resolve()),
               'manifest': str(manifest.resolve()), 'scan_count': len(completed),
               'frame_cache': str(frame_cache.resolve()),
               'partial': len(completed) != len(rows), 'config': config.__dict__,
               'initializer_mean': mean_rows(completed, 'initial_'),
               'refined_mean': mean_rows(completed),
               'mean_initializer_seconds': float(np.mean([x['initializer_seconds'] for x in completed])),
               'mean_refinement_seconds': float(np.mean([x['refinement_seconds'] for x in completed])),
               'ground_truth_pose_available_to_refiner': False,
               'aggregation': 'unweighted mean over scans', 'units': 'mm'}
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
