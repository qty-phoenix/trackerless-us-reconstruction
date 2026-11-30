#!/usr/bin/env python3
"""Validation-only synthetic-perturbation audit for neural-field refiners.

Tracked poses are used to construct and score deterministic synthetic input
errors on subjects 040--044.  They are never passed to ``refine``: each method
still receives only cached ultrasound frames and the perturbed initializer.
The optimized candidate is scored independently from the configured safety
gate so photometric observability and gate calibration can be audited without
touching the internal-test split.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from baselines.gau_nerf import GAUNeRFConfig, GAUNeRFRefiner
from baselines.gau_nerf.refine import apply_pose_corrections as apply_gau_corrections
from baselines.ultranba import UltraNBAConfig, UltraNBARefiner
from baselines.ultranba.models import se3_exp
from baselines.ultranba.refine import apply_pose_corrections as apply_ultra_corrections
from geometry import (ScanPrediction, calibration_tensors, global_from_labels,
                      score_scan)


METRICS = ('GPE', 'GLE', 'LPE', 'LLE')
DEFAULT_SCANS = ('042/LH_Par_L_DtP', '040/LH_Par_C_PtD',
                 '041/RH_Par_C_DtP')
DEFAULT_PERTURBATIONS = ('clean', 'rotation_ramp', 'translation_ramp',
                         'smooth_combined', 'jitter_combined')
GATE_THRESHOLDS = (0., .001, .0025, .005, .01, .02, .05)


def case_seed(method, scan_id, perturbation):
    digest = hashlib.sha256(
        f'observability-v1:{method}:{scan_id}:{perturbation}'.encode()).digest()
    return int.from_bytes(digest[:4], 'little')


def unit(value):
    value = torch.as_tensor(value, dtype=torch.float64)
    return value / torch.linalg.vector_norm(value)


def make_perturbation(name, num_frames):
    """Return deterministic image-coordinate ``[rotation rad, translation mm]``."""
    if num_frames < 2:
        raise ValueError('Perturbations require at least two frames')
    t = torch.linspace(0, 1, num_frames, dtype=torch.float64)
    rotation_direction = unit((.25, 1., .5))
    translation_direction = unit((1., .5, -.25))
    value = torch.zeros(num_frames, 6, dtype=torch.float64)
    if name == 'clean':
        return value
    if name == 'rotation_ramp':
        value[:, :3] = t[:, None] * math.radians(1.) * rotation_direction
    elif name == 'translation_ramp':
        value[:, 3:] = t[:, None] * 2. * translation_direction
    elif name == 'smooth_combined':
        envelope = torch.sin(math.pi * t)
        value[:, :3] = envelope[:, None] * math.radians(1.) * rotation_direction
        value[:, 3:] = envelope[:, None] * 2. * translation_direction
    elif name == 'jitter_combined':
        # Twenty-four cycles give a 15--25 frame period over the selected scans.
        envelope = torch.sin(2 * math.pi * 24 * t)
        value[:, :3] = envelope[:, None] * math.radians(.5) * rotation_direction
        value[:, 3:] = envelope[:, None] * 1. * translation_direction
    else:
        raise ValueError(f'Unknown perturbation: {name}')
    value[0].zero_()
    return value


def perturb_prediction(truth, correction):
    image = se3_exp(correction) @ truth.image_global()
    spatial = truth.image_mm_to_tool
    tool = spatial @ image @ torch.linalg.inv(spatial)
    return ScanPrediction(tool.double(), truth.pixel_to_mm.double(), spatial.double())


def score(prediction, reference, landmarks, chunk_size):
    return score_scan(prediction, reference, landmarks, chunk_size=chunk_size)


def recovery(initial, candidate):
    return {key: ((initial[key] - candidate[key]) / initial[key]
                  if initial[key] > 1e-12 else None) for key in METRICS}


def config_for(method, steps, num_frames):
    common = dict(steps=steps, height=120, width=160,
                  acceptance_monitor_frames=9,
                  minimum_relative_pose_improvement=.01, log_every=1000)
    if method == 'ultranba':
        return UltraNBAConfig(
            **common, pose_control_stride=1,
            pose_magnitude_weight=.0005, pose_velocity_weight=.05,
            pose_acceleration_weight=.02)
    return GAUNeRFConfig(
        **common, pose_control_stride=num_frames - 1,
        pose_rotation_lr_scale=.1, pose_translation_lr_scale=1.,
        pose_warmup_steps=steps * 4 // 5,
        field_lr_after_warmup_scale=0.,
        pose_magnitude_weight=.0001, pose_velocity_weight=.01,
        pose_acceleration_weight=.005,
        max_rotation_deg=1., max_translation_mm=2.)


def rank_correlation(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    def ranks(value):
        order = np.argsort(value, kind='stable')
        result = np.empty(len(value), dtype=np.float64)
        result[order] = np.arange(len(value), dtype=np.float64)
        # Average tied ranks. Exact ties are common when a gate produces identity.
        unique, inverse = np.unique(value, return_inverse=True)
        for index in range(len(unique)):
            mask = inverse == index
            result[mask] = result[mask].mean()
        return result
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def aggregate_gate(rows, method, threshold):
    method_rows = [row for row in rows if row['method'] == method]
    perturbed = [row for row in method_rows if row['perturbation'] != 'clean']
    clean = [row for row in method_rows if row['perturbation'] == 'clean']
    accepted = [row for row in perturbed
                if row['relative_pose_improvement'] >= threshold]
    clean_accepted = [row for row in clean
                      if row['relative_pose_improvement'] >= threshold]
    output_metrics = []
    recoveries = []
    harmful = 0
    for row in perturbed:
        use_candidate = row['relative_pose_improvement'] >= threshold
        result = row['candidate_metrics'] if use_candidate else row['initializer_metrics']
        output_metrics.append(result)
        recoveries.append(recovery(row['initializer_metrics'], result))
        if (use_candidate and row['candidate_metrics']['LPE'] >
                row['initializer_metrics']['LPE'] * 1.01):
            harmful += 1
    return {
        'method': method, 'threshold': threshold,
        'accepted_perturbed': len(accepted),
        'total_perturbed': len(perturbed),
        'accepted_clean': len(clean_accepted), 'total_clean': len(clean),
        'accepted_lpe_harm_gt_1pct': harmful,
        'mean_output_metrics': {
            key: float(np.mean([item[key] for item in output_metrics]))
            for key in METRICS},
        'mean_recovery': {
            key: float(np.mean([item[key] for item in recoveries
                                if item[key] is not None]))
            for key in METRICS}
    }


def write_summary(output, rows):
    (output / 'summary.json').write_text(json.dumps(rows, indent=2) + '\n')
    methods = [method for method in ('ultranba', 'gau_nerf')
               if any(row['method'] == method for row in rows)]
    calibratable = [method for method in methods
                    if any(row['method'] == method and
                           row['perturbation'] == 'clean' for row in rows) and
                    any(row['method'] == method and
                        row['perturbation'] != 'clean' for row in rows)]
    gate = [aggregate_gate(rows, method, threshold)
            for method in calibratable
            for threshold in GATE_THRESHOLDS]
    correlations = {}
    recommendations = {}
    reject_all = {}
    disposition = {}
    for method in calibratable:
        subset = [row for row in rows
                  if row['method'] == method and row['perturbation'] != 'clean']
        correlations[method] = {
            f'photometric_vs_{key.lower()}_recovery_spearman': rank_correlation(
                [row['relative_pose_improvement'] for row in subset],
                [row['candidate_recovery'][key] for row in subset])
            for key in METRICS}
        safe = [item for item in gate if item['method'] == method and
                item['accepted_clean'] == 0 and
                item['accepted_lpe_harm_gt_1pct'] == 0]
        nontrivial = [item for item in safe if item['accepted_perturbed'] > 0]
        recommendations[method] = (max(
            nontrivial, key=lambda item: item['mean_recovery']['LPE'])['threshold']
            if nontrivial else None)
        reject_all_items = [item for item in safe
                            if item['accepted_perturbed'] == 0]
        reject_all[method] = (min(item['threshold'] for item in reject_all_items)
                              if reject_all_items else None)
        disposition[method] = ('calibrated_nontrivial_threshold'
                               if nontrivial else
                               'disable_automatic_pose_application')
    audit = {'gate_thresholds': gate, 'correlations': correlations,
             'validation_selected_threshold': recommendations,
             'first_observed_reject_all_threshold': reject_all,
             'validation_disposition': disposition,
             'selection_rule': ('a usable threshold must accept at least one perturbed '
                                'candidate while producing zero clean acceptances and '
                                'zero accepted >1% LPE harms; reject-all thresholds are '
                                'reported separately and are not called calibrated')}
    (output / 'gate_calibration.json').write_text(json.dumps(audit, indent=2) + '\n')

    lines = [
        '# Validation neural-field observability results\n\n',
        'Subjects 040--044 only. Tracked poses construct and score deterministic '
        'synthetic errors but are never passed to either refiner.\n\n',
        '| Method | Scan | Perturbation | Initial LPE | Candidate LPE | LPE recovery | '
        'Pose-only gain | 1% gate |\n',
        '|---|---|---|---:|---:|---:|---:|---|\n']
    for row in rows:
        value = row['candidate_recovery']['LPE']
        recovery_text = 'n/a' if value is None else f'{100 * value:.2f}%'
        lines.append(
            f"| {row['method']} | {row['scan_id']} | {row['perturbation']} | "
            f"{row['initializer_metrics']['LPE']:.6f} | "
            f"{row['candidate_metrics']['LPE']:.6f} | {recovery_text} | "
            f"{100 * row['relative_pose_improvement']:.3f}% | "
            f"{'accept' if row['gate_accepted'] else 'reject'} |\n")
    lines.extend(['\n## Gate calibration\n\n',
                  '| Method | Threshold | Accepted perturbed | Accepted clean | '
                  '>1% LPE harms | Mean LPE recovery |\n',
                  '|---|---:|---:|---:|---:|---:|\n'])
    for item in gate:
        lines.append(
            f"| {item['method']} | {100 * item['threshold']:.2f}% | "
            f"{item['accepted_perturbed']}/{item['total_perturbed']} | "
            f"{item['accepted_clean']}/{item['total_clean']} | "
            f"{item['accepted_lpe_harm_gt_1pct']} | "
            f"{100 * item['mean_recovery']['LPE']:.2f}% |\n")
    lines.extend(['\n## Correlation and selected validation threshold\n\n',
                  '```json\n', json.dumps({'correlations': correlations,
                                            'validation_selected_threshold': recommendations,
                                            'first_observed_reject_all_threshold': reject_all,
                                            'validation_disposition': disposition},
                                           indent=2), '\n```\n'])
    (output / 'RESULTS.md').write_text(''.join(lines))


def write_hashes(output):
    artifacts = {}
    for path in sorted(output.rglob('*')):
        if (not path.is_file() or path.name == 'artifacts_sha256.json' or
                path.name == 'REPORT.md'):
            continue
        artifacts[str(path.relative_to(output))] = hashlib.sha256(
            path.read_bytes()).hexdigest()
    (output / 'artifacts_sha256.json').write_text(json.dumps(
        {'algorithm': 'sha256', 'artifacts': artifacts}, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest',
                        default='data/tus-rec2024/preprocessed/fairbench_v1/val.jsonl')
    parser.add_argument('--root', default='data/tus-rec2024')
    parser.add_argument('--frame-cache',
                        default='data/tus-rec2024/preprocessed/two_frame_cnn_fairbench_120x160')
    parser.add_argument('--output', default='runs/refiner_observability_validation_5k')
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--chunk-size', type=int, default=131072)
    parser.add_argument('--methods', nargs='+', choices=('ultranba', 'gau_nerf'),
                        default=('ultranba', 'gau_nerf'))
    parser.add_argument('--scans', nargs='+', default=DEFAULT_SCANS)
    parser.add_argument('--perturbations', nargs='+', choices=DEFAULT_PERTURBATIONS,
                        default=DEFAULT_PERTURBATIONS)
    args = parser.parse_args()
    if args.steps < 5:
        parser.error('steps must be at least 5')
    root, cache, output = Path(args.root), Path(args.frame_cache), Path(args.output)
    rows_by_id = {row['id']: row for row in (
        json.loads(line) for line in Path(args.manifest).read_text().splitlines()
        if line.strip())}
    missing = set(args.scans) - rows_by_id.keys()
    if missing:
        parser.error(f'Scans are not in the validation manifest: {sorted(missing)}')
    if any(not scan_id.startswith(tuple(f'{subject:03d}/' for subject in range(40, 45)))
           for scan_id in args.scans):
        parser.error('This audit is restricted to validation subjects 040--044')
    output.mkdir(parents=True, exist_ok=True)
    pixel_to_mm, spatial = calibration_tensors(root / 'calib_matrix.csv',
                                                dtype=torch.float64)
    completed = []
    for method in args.methods:
        for scan_id in args.scans:
            row = rows_by_id[scan_id]
            with h5py.File(root / row['tforms_path'], 'r') as source:
                reference = source['tforms'][:]
            with h5py.File(root / row['landmarks_path'], 'r') as source:
                landmarks = source[row['landmarks_key']][:]
            cached_frames = np.load(cache / 'frames' / f'{scan_id}.npy', mmap_mode='r')
            if len(cached_frames) != len(reference):
                raise ValueError(f'Frame/pose length mismatch for {scan_id}')
            truth = ScanPrediction(global_from_labels(torch.as_tensor(reference).double()),
                                   pixel_to_mm, spatial)
            for perturbation in args.perturbations:
                target = output / method / scan_id / perturbation
                result_path = target / 'case.json'
                if result_path.exists():
                    result = json.loads(result_path.read_text())
                    completed.append(result)
                    print(json.dumps({'resume': str(result_path)}), flush=True)
                    continue
                target.mkdir(parents=True, exist_ok=True)
                injected = make_perturbation(perturbation, len(reference))
                initializer = perturb_prediction(truth, injected)
                initial_metrics = score(initializer, reference, landmarks, args.chunk_size)
                config = config_for(method, args.steps, len(reference))
                seed = case_seed(method, scan_id, perturbation)
                started = time.perf_counter()
                if method == 'ultranba':
                    refined, diagnostics = UltraNBARefiner(
                        config, args.device, seed).refine(cached_frames, initializer)
                    optimized = torch.as_tensor(diagnostics['optimized_correction'])
                    candidate = apply_ultra_corrections(initializer, optimized)
                    diagnostics.pop('network_state')
                else:
                    refined, diagnostics = GAUNeRFRefiner(
                        config, args.device, seed).refine(cached_frames, initializer)
                    optimized = torch.as_tensor(diagnostics['optimized_correction'])
                    candidate = apply_gau_corrections(initializer, optimized)
                    diagnostics.pop('field_state')
                    diagnostics.pop('psf_state')
                candidate_metrics = score(candidate, reference, landmarks, args.chunk_size)
                acceptance = diagnostics['acceptance']
                # The refiner applies exactly the optimized candidate when the
                # gate accepts and returns the initializer object when it rejects.
                # Reuse those already-scored metrics instead of making a third
                # full-resolution pass over every validation frame and pixel.
                applied_metrics = (candidate_metrics if acceptance['accepted']
                                   else initial_metrics)
                optimized_array = diagnostics.pop('optimized_correction')
                applied_array = diagnostics.pop('correction')
                result = {
                    'method': method, 'scan_id': scan_id,
                    'num_frames': len(reference), 'perturbation': perturbation,
                    'steps': args.steps, 'seed': seed, 'config': asdict(config),
                    'initializer_metrics': initial_metrics,
                    'candidate_metrics': candidate_metrics,
                    'applied_metrics': applied_metrics,
                    'candidate_recovery': recovery(initial_metrics, candidate_metrics),
                    'relative_pose_improvement': acceptance['relative_pose_improvement'],
                    'gate_threshold': config.minimum_relative_pose_improvement,
                    'gate_accepted': acceptance['accepted'],
                    'injected_rotation_mean_deg': float(
                        torch.linalg.vector_norm(injected[:, :3], dim=-1).mean() * 180 / math.pi),
                    'injected_rotation_max_deg': float(
                        torch.linalg.vector_norm(injected[:, :3], dim=-1).max() * 180 / math.pi),
                    'injected_translation_mean_mm': float(
                        torch.linalg.vector_norm(injected[:, 3:], dim=-1).mean()),
                    'injected_translation_max_mm': float(
                        torch.linalg.vector_norm(injected[:, 3:], dim=-1).max()),
                    'wall_seconds': time.perf_counter() - started,
                    'ground_truth_pose_available_to_refiner': False,
                    'ground_truth_role': 'validation-only perturbation construction and scoring'
                }
                np.savez_compressed(
                    target / 'corrections.npz', injected=injected.numpy(),
                    optimized_correction=optimized_array,
                    applied_correction=applied_array,
                    initializer_tool_global=initializer.tool_global.numpy(),
                    candidate_tool_global=candidate.tool_global.numpy(),
                    applied_tool_global=refined.tool_global.numpy())
                (target / 'optimization.json').write_text(
                    json.dumps(diagnostics, indent=2) + '\n')
                result_path.write_text(json.dumps(result, indent=2) + '\n')
                completed.append(result)
                write_summary(output, completed)
                print(json.dumps(result), flush=True)
    write_summary(output, completed)
    write_hashes(output)


if __name__ == '__main__':
    main()
