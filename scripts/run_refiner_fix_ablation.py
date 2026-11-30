#!/usr/bin/env python3
"""Run cumulative pose-stability fixes on one predefined FairBench scan."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


REPO = Path(__file__).resolve().parents[1]
CHECKPOINT = 'runs/fairbench_v1_formal/seed_0/longterm/longterm/training/best.pt'
MANIFEST = 'data/tus-rec2024/preprocessed/fairbench_v1/internal_test.jsonl'


def stages(method, steps):
    if method == 'ultranba':
        regularization = ['--pose-magnitude-weight', '.0005',
                          '--pose-velocity-weight', '.05',
                          '--pose-acceleration-weight', '.02']
    else:
        regularization = ['--pose-magnitude-weight', '.0001',
                          '--pose-velocity-weight', '.01',
                          '--pose-acceleration-weight', '.005']
    controls = regularization + ['--pose-control-stride', '8']
    balanced = controls + ['--pose-rotation-lr-scale', '.1',
                           '--max-rotation-deg', '1', '--max-translation-mm', '2']
    warmup = balanced + ['--pose-warmup-steps', str(steps // 5),
                         '--field-lr-after-warmup-scale', '.1']
    drift = regularization + ['--pose-control-stride', '398',
                              '--pose-rotation-lr-scale', '.1',
                              '--max-rotation-deg', '1', '--max-translation-mm', '2']
    freeze_20 = drift + ['--pose-warmup-steps', str(steps // 5),
                         '--field-lr-after-warmup-scale', '0']
    freeze_80 = drift + ['--pose-warmup-steps', str(steps * 4 // 5),
                         '--field-lr-after-warmup-scale', '0']
    return [('00_baseline', []), ('01_temporal', regularization),
            ('02_controls', controls), ('03_balanced', balanced),
            ('04_warmup', warmup), ('05_drift_only', drift),
            ('06_freeze_20', freeze_20), ('07_freeze_80', freeze_80)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='runs/refiner_fix_ablation')
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--methods', nargs='+', choices=('ultranba', 'gau_nerf'),
                        default=('ultranba', 'gau_nerf'))
    args = parser.parse_args()
    if args.steps < 5:
        parser.error('steps must be at least 5')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update({'CUDA_VISIBLE_DEVICES': args.gpu, 'OMP_NUM_THREADS': '4',
                        'MKL_NUM_THREADS': '4'})
    rows = []
    for method in args.methods:
        runner = ('scripts/run_ultranba_experiment.py' if method == 'ultranba'
                  else 'scripts/run_gau_nerf_experiment.py')
        for stage, extra in stages(method, args.steps):
            target = output / method / stage
            metrics_path = target / 'metrics.json'
            log_path = output / method / f'{stage}.log'
            target.parent.mkdir(parents=True, exist_ok=True)
            if not metrics_path.exists():
                command = [sys.executable, '-u', runner, '--checkpoint', CHECKPOINT,
                           '--manifest', MANIFEST, '--output', str(target), '--seed', '0',
                           '--steps', str(args.steps), '--max-scans', '1', '--device', 'cuda',
                           '--resume', *extra]
                with log_path.open('w') as stream:
                    subprocess.run(command, cwd=REPO, env=environment, stdout=stream,
                                   stderr=subprocess.STDOUT, check=True)
            metrics = json.loads(metrics_path.read_text())
            scan = json.loads((target / 'per_scan.jsonl').read_text().splitlines()[0])
            rows.append({'method': method, 'stage': stage, 'steps': args.steps,
                         'GPE': scan['GPE'], 'GLE': scan['GLE'],
                         'LPE': scan['LPE'], 'LLE': scan['LLE'],
                         'initial_GPE': scan['initial_GPE'],
                         'initial_GLE': scan['initial_GLE'],
                         'initial_LPE': scan['initial_LPE'],
                         'initial_LLE': scan['initial_LLE'],
                         'initial_monitor_loss': scan['initial_monitor_loss'],
                         'final_monitor_loss': scan['final_monitor_loss'],
                         'refinement_seconds': scan['refinement_seconds'],
                         'config': metrics['config']})
            print(json.dumps(rows[-1]), flush=True)
    (output / 'summary.json').write_text(json.dumps(rows, indent=2) + '\n')
    header = ('| Method | Stage | GPE | GLE | LPE | LLE | Monitor loss | Seconds |\n'
              '|---|---|---:|---:|---:|---:|---:|---:|\n')
    lines = [header]
    for row in rows:
        lines.append(f"| {row['method']} | {row['stage']} | {row['GPE']:.4f} | "
                     f"{row['GLE']:.4f} | {row['LPE']:.4f} | {row['LLE']:.4f} | "
                     f"{row['initial_monitor_loss']:.5f} -> "
                     f"{row['final_monitor_loss']:.5f} | "
                     f"{row['refinement_seconds']:.1f} |\n")
    (output / 'SUMMARY.md').write_text(''.join(lines))


if __name__ == '__main__':
    main()
