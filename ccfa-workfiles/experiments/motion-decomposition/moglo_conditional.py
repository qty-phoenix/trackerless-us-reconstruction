"""Full-split paired MoGLo fine-tuning and scan evaluations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import compare
from prepare import CALIB, ROOT

HERE = Path(__file__).resolve().parent
RUNS = ROOT / 'runs/moglo_conditional_v1'
ARCHIVE = ROOT / 'runs/fairbench_v1_repaired'
LAYOUTS = ('original','parallel','conditional')


def archive(seed):
    return ARCHIVE / f'seed_{seed}/moglo_net/moglo_net'


def train(layout, seed):
    folder = RUNS / layout / f'seed_{seed}'
    folder.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((archive(seed)/'train_config.json').read_text())
    scale = CALIB['pixel_to_mm'].diagonal()
    cfg.update(motion_readout=layout, finetune_from=str(archive(seed)/'training/best.pt'),
               image_center_mm=[320.5*scale[0],240.5*scale[1],0.],
               epochs=4, validate_every=2, checkpoint_every=1, lr=1e-5,
               output=str(folder/'training'))
    conf = folder/'config.json'
    if conf.exists() and json.loads(conf.read_text()) != cfg:
        raise RuntimeError(f'Conflicting configuration in {folder}')
    conf.write_text(json.dumps(cfg,indent=2)+'\n')
    history = folder/'training/history.json'
    if history.exists() and len(json.loads(history.read_text())) == cfg['epochs']:
        assert (folder/'training/best.pt').is_file()
        return
    cmd = [sys.executable,'-Bu','-m','baselines.moglo_net.train','--config',str(conf),'--workers','4']
    last = folder/'training/last.pt'
    if last.exists():
        cmd += ['--resume',str(last)]
    print(f'Training {layout} seed {seed}',flush=True)
    with (folder/'train.log').open('a') as log:
        subprocess.run(cmd,cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('lane',type=int,choices=(0,1))
    p.add_argument('--score',action='store_true')
    args = p.parse_args()
    jobs = [(layout,seed) for seed in range(3) for layout in LAYOUTS[seed:]+LAYOUTS[:seed]]
    for layout,seed in jobs[args.lane::2]:
        if args.score:
            from score_moglo_conditional import evaluate
            evaluate(layout,seed)
        else:
            train(layout,seed)


if __name__=='__main__':
    main()
