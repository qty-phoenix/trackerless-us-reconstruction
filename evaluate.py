#!/usr/bin/env python3
"""Full-resolution, full-scan geometric evaluation; mean each metric over scans."""
import argparse
import json
import time
from pathlib import Path
import h5py
import numpy as np
import torch
from geometry import ScanPrediction, score_scan
from inference import Predictor, export_ddfs


def main(score_fn=score_scan, pixel_scoring='chunked'):
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--method', choices=('longterm', 'nr_rec_fus', 'moglo_net', 'recon',
                                        'dc2_net', 'dcl_net', 'two_frame_cnn', 'cat_flow', 'plppi'))
    p.add_argument('--root', default='data/tus-rec2024')
    p.add_argument('--split', choices=('train', 'val'), default='val')
    p.add_argument('--manifest', default='',
                   help='Explicit JSONL manifest; overrides --split and permits benchmark holdouts')
    p.add_argument('--device', default='cuda')
    p.add_argument('--metric-device', default=None, help='Defaults to --device; use cpu for CPU scoring')
    p.add_argument('--output', required=True)
    p.add_argument('--max-scans', type=int, default=0, help='Debug subset; 0 evaluates the entire split')
    p.add_argument('--chunk-size', type=int, default=16384)
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--rigid-only', action='store_true', help='NR rigid-branch ablation')
    p.add_argument('--online-epochs', type=int, default=None,
                   help='RecON debug/ablation override; formal protocol uses checkpoint value 30')
    p.add_argument('--cat-flow-stitching', choices=('anchor', 'edge'), default=None,
                   help='CAT-Flow full-scan policy; edge fuses overlapping adjacent motions')
    p.add_argument('--cat-longterm-window-edges', choices=('direct', 'adjacent'),
                   help='Use direct first-frame edges or compose adjacent edges within a CAT Long-Term window')
    p.add_argument('--window-stride', type=int, default=None,
                   help='CAT-Flow edge-fusion stride; must be smaller than the checkpoint window')
    p.add_argument('--ode-samples', type=int, default=None,
                   help='CAT-Flow independent ODE samples fused on each covered edge')
    p.add_argument('--zero-noise', action='store_const', const=True, default=None,
                   help='CAT-Flow deterministic zero initial state instead of Gaussian flow noise')
    p.add_argument('--export-ddfs', action='store_true', help='Write full-resolution GP/GL/LP/LL per scan')
    p.add_argument('--resume', action='store_true',
                   help='Continue an interrupted output whose per-scan rows form a valid manifest prefix')
    a = p.parse_args()
    if a.max_scans < 0 or a.chunk_size < 1 or a.cpu_threads < 1:
        p.error('Invalid evaluation limits')
    torch.set_num_threads(a.cpu_threads)
    root, output = Path(a.root), Path(a.output)
    if (output / 'metrics.json').exists():
        raise FileExistsError(f'{output} already has complete evaluation results')
    per_scan_path = output / 'per_scan.jsonl'
    if per_scan_path.exists() and not a.resume:
        raise FileExistsError(f'{output} has partial evaluation results; use --resume or a new --output')
    manifest = Path(a.manifest) if a.manifest else root / 'manifests' / f'{a.split}.jsonl'
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    expected = len(rows) if a.manifest else (72 if a.split == 'val' else 1200)
    if not rows or len(rows) != expected:
        raise ValueError(f'Incomplete manifest {manifest}: {len(rows)}/{expected}')
    selected = rows[:a.max_scans] if a.max_scans else rows
    results = []
    if per_scan_path.exists():
        results = [json.loads(line) for line in per_scan_path.read_text().splitlines()
                   if line.strip()]
        completed_ids = [row.get('scan_id') for row in results]
        expected_ids = [row['id'] for row in selected[:len(results)]]
        if len(results) > len(selected) or completed_ids != expected_ids:
            raise ValueError(f'{per_scan_path} is not an exact prefix of {manifest}')
    predictor = Predictor(a.checkpoint, a.device, a.method, a.rigid_only, a.online_epochs,
                          a.cat_flow_stitching, a.window_stride, a.ode_samples, a.zero_noise,
                          cat_longterm_window_edges=a.cat_longterm_window_edges)
    metric_device = a.metric_device or a.device
    geometry_metrics = ['GPE', 'GLE', 'LPE', 'LLE']
    resource_metrics = ['inference_seconds']
    measure_plppi_memory = predictor.method == 'plppi' and predictor.device.type == 'cuda'
    if predictor.method == 'plppi':
        from baselines.plppi.metrics import paper_metrics
        geometry_metrics.extend(('DE', 'FD', 'FE', 'elevational_RMSE_mm'))
        if measure_plppi_memory:
            resource_metrics.append('peak_gpu_memory_MiB')
    if any(set(geometry_metrics + resource_metrics) - row.keys() for row in results):
        raise ValueError('Cannot resume evaluation with a different metric set')
    output.mkdir(parents=True, exist_ok=True)
    for row in selected[len(results):]:
        if measure_plppi_memory:
            torch.cuda.reset_peak_memory_stats(predictor.device)
        started = time.perf_counter()
        # The predictor receives only frames and calibration. Read labels later.
        with h5py.File(root / row['frames_path'], 'r') as source:
            prediction = predictor.predict_scan(source['frames'], root / 'calib_matrix.csv')
        inference_seconds = time.perf_counter() - started
        peak_memory = (torch.cuda.max_memory_allocated(predictor.device) / 1024**2
                       if measure_plppi_memory else None)
        with h5py.File(root / row['tforms_path'], 'r') as source:
            tforms = source['tforms'][:]
        with h5py.File(root / row['landmarks_path'], 'r') as source:
            landmarks = source[row['landmarks_key']][:]
        scoring_started = time.perf_counter()
        scoring_prediction = ScanPrediction(prediction.tool_global.to(metric_device),
                                            prediction.pixel_to_mm.to(metric_device),
                                            prediction.image_mm_to_tool.to(metric_device),
                                            prediction.field.to(metric_device) if prediction.field is not None else None,
                                            tuple(x.to(metric_device) for x in prediction.bounds) if prediction.bounds else None)
        metrics, details = score_fn(scoring_prediction, tforms, landmarks, chunk_size=a.chunk_size, return_details=True)
        if predictor.method == 'plppi':
            metrics.update(paper_metrics(scoring_prediction, tforms))
        result = {'scan_id': row['id'], 'num_frames': len(tforms), **metrics,
                  'inference_seconds': inference_seconds,
                  'scoring_seconds': time.perf_counter() - scoring_started}
        if peak_memory is not None:
            result['peak_gpu_memory_MiB'] = peak_memory
        results.append(result)
        print(json.dumps(result), flush=True)
        with per_scan_path.open('a') as stream:
            stream.write(json.dumps(result) + '\n')
        scan_dir = output / row['id']
        scan_dir.mkdir(parents=True, exist_ok=True)
        compact = {'tool_global': prediction.tool_global.numpy(),
                   'pixel_to_mm': prediction.pixel_to_mm.numpy(),
                   'image_mm_to_tool': prediction.image_mm_to_tool.numpy()}
        if prediction.field is not None:
            compact.update(field=prediction.field.numpy(), bounds=np.stack([x.numpy() for x in prediction.bounds]))
        np.savez_compressed(scan_dir / 'prediction.npz', **compact)
        np.savez_compressed(scan_dir / 'reference.npz', tool_to_world=tforms, landmarks=landmarks)
        np.savez_compressed(scan_dir / 'errors.npz', **details)
        if a.export_ddfs:
            export_ddfs(prediction, landmarks, scan_dir)
    summary = {'method': predictor.method, 'checkpoint': str(Path(a.checkpoint).resolve()),
               'checkpoint_config': predictor.config,
               'split': manifest.stem if a.manifest else a.split,
               'manifest': str(manifest.resolve()), 'scan_count': len(results),
               'partial': len(results) != len(rows), 'rigid_only': a.rigid_only,
               'metric_device': metric_device, 'chunk_size': a.chunk_size if pixel_scoring == 'chunked' else None,
               'pixel_scoring': pixel_scoring,
               'units': 'mm', 'aggregation': 'unweighted mean over scans',
               'pixel_coordinates': 'official x=1..640, y=1..480, x-fastest',
               'stitching': ('TwoFrameCNN in-plane CAT residual; compose every adjacent image transform'
                             if predictor.method == 'cat_flow' and predictor.cat_pose_head == 'inplane_residual'
                             else 'CAT local-pair regression; compose every adjacent tool transform'
                             if predictor.method == 'cat_flow' and predictor.cat_pose_head == 'local_pair'
                             else 'CAT Long-Term regression; stride K-1; '
                             f'window edges={predictor.cat_longterm_window_edges}'
                             if predictor.method == 'cat_flow' and predictor.cat_pose_head == 'longterm'
                             else 'CAT-Flow adjacent-edge pose9 fusion; '
                             f'stride={predictor.window_stride}; ode_samples={predictor.ode_samples}; '
                             f'zero_noise={predictor.zero_noise}'
                             if predictor.method == 'cat_flow' and
                             predictor.cat_flow_stitching == 'edge' else
                             'CAT-Flow legacy stride K-1 anchor/retain policy'
                             if predictor.method == 'cat_flow' else
                             'full-sequence adjacent transforms with per-scan online adaptation'
                             if predictor.method == 'recon' else
                             'all overlapping windows; average mean-motion estimates on covered edges'
                             if predictor.method in ('dc2_net', 'dcl_net') else
                             'all adjacent frame pairs; compose predicted image transforms'
                             if predictor.method == 'two_frame_cnn' else
                             'four-frame stride-1 windows; fuse adjacent edges in rotation-6D and translation'
                             if predictor.method == 'plppi' else
                             'stride K-1; anchor window first; retain overlap; include tail'),
               'nr_local_definition': 'difference of anchored refined global positions in previous rigid image basis',
               'mean': {k: float(np.mean([r[k] for r in results])) for k in geometry_metrics + resource_metrics},
               'std': {k: float(np.std([r[k] for r in results])) for k in geometry_metrics}}
    if predictor.method == 'plppi':
        summary['plppi_metric_definitions'] = {
            'DE': 'mean global reconstruction error at the four image corners (mm)',
            'FD': 'global reconstruction error at the final image center (mm)',
            'FE': 'mean previous-frame-relative error at the four image corners (mm)',
            'elevational_RMSE_mm': 'RMSE of the slice-center local error along the image normal (mm)',
            'inference_seconds': 'end-to-end inference time (s/scan, AIT counterpart)',
            'peak_gpu_memory_MiB': 'peak PyTorch GPU allocation during inference (MiB/scan, CUDA only)',
        }
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['mean']), flush=True)


if __name__ == '__main__':
    main()
