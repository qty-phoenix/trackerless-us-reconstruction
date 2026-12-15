"""Run the three end-to-end DC2 heads and integrate their paired scan scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT / 'runs/dc2_motion_decomposition'
BASE = ROOT / 'baselines/dc2_net/configs/fairbench_normal_supervision.json'
LAYOUTS = ('joint', 'mixed', 'geometric')
SEEDS = (0, 1, 2)


def wait_for_workers(status, output):
    # A session may lose its supervisor while a training/evaluation child finishes.
    while status.exists():
        record = json.loads(status.read_text())
        pids = (record.get('pid'), record.get('dc2_net', {}).get('subprocess_pid'))
        running = False
        for pid in filter(None, pids):
            try:
                argv = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
            except (FileNotFoundError, ProcessLookupError):
                continue
            if any(value == bytes(output) or value.startswith(bytes(output) + b'/') for value in argv):
                running = True
        if not running:
            return
        time.sleep(30)


def run_lane(gpu, jobs):
    while True:
        try:
            seed, layout = jobs.get_nowait()
        except Empty:
            return
        output = RUNS / layout / f'seed_{seed}'
        status = output / 'status.json'
        wait_for_workers(status, output)
        if status.exists() and json.loads(status.read_text())['experiment']['state'] == 'complete':
            continue
        argv = [sys.executable, '-u', str(ROOT / 'scripts/run_fairbench_experiment.py'),
                '--method', 'dc2_net', '--seed', str(seed), '--gpu', str(gpu),
                '--config', str(RUNS / f'{layout}.json'), '--output', str(output)]
        if status.exists():
            argv.append('--resume')
        print(f'GPU {gpu}: {layout}, seed {seed}', flush=True)
        with (RUNS / f'gpu_{gpu}.log').open('a') as log:
            subprocess.run(argv, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', nargs='+', type=int, required=True)
    parser.add_argument('--wait-for-active', action='store_true',
                        help='Wait for the active supervisor, then recover any unfinished jobs.')
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus):
        parser.error('Each GPU can only have one lane')
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / 'campaign.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if args.wait_for_active else fcntl.LOCK_NB))
        if args.wait_for_active and (HERE / 'results/dc2_end_to_end/provenance.json').exists():
            if '### DC²-Net 端到端三组对照结果' in (HERE / 'REPORT.md').read_text():
                return
        base_config = json.loads(BASE.read_text())
        for layout in LAYOUTS:
            config = base_config | {'dc2_head_layout': layout}
            path = RUNS / f'{layout}.json'
            if path.exists() and json.loads(path.read_text()) != config:
                raise ValueError(f'Existing campaign config differs: {path}')
            path.write_text(json.dumps(config, indent=2) + '\n')
        jobs = Queue()
        for seed in SEEDS:
            for layout in LAYOUTS[seed:] + LAYOUTS[:seed]:
                jobs.put((seed, layout))
        with ThreadPoolExecutor(len(args.gpus)) as pool:
            lanes = [pool.submit(run_lane, gpu, jobs) for gpu in args.gpus]
            for lane in lanes:
                lane.result()
        subprocess.run([sys.executable, '-B', str(HERE / 'score_dc2_heads.py')], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
