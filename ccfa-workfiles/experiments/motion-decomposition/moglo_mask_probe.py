"""Paired masked-feature validation using only FairBench train and model-selection subjects."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from moglo_conditional import ROOT, archive

RUNS = ROOT/'runs/moglo_mask_probe'


def train(layout,seed, *, runs=RUNS, options=None):
    folder = runs/layout/f'seed_{seed}'
    folder.mkdir(exist_ok=True,parents=True)
    cfg = json.loads((archive(seed)/'train_config.json').read_text())
    cfg.update(masked_match=True,mask_weight=.1 if layout=='masked' else 0.,
               finetune_from=str(archive(seed)/'training/best.pt'),epochs=4,lr=1e-5,
               validate_every=2,checkpoint_every=1,output=str(folder/'training'))
    cfg.update(options or {})
    path=folder/'config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise ValueError(f'Configuration conflict in {folder}')
    path.write_text(json.dumps(cfg,indent=2)+'\n')
    history=folder/'training/history.json'
    if history.exists() and len(json.loads(history.read_text()))==cfg['epochs']:
        return
    cmd=[sys.executable,'-Bu','-m','baselines.moglo_net.train','--config',str(path),'--workers','4']
    last=folder/'training/last.pt'
    if last.exists():
        cmd+=['--resume',str(last)]
    with (folder/'train.log').open('a') as log:
        subprocess.run(cmd,cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('layout',choices=('pose','masked'))
    parser.add_argument('--evaluate',action='store_true')
    args=parser.parse_args()
    for seed in range(3):
        if args.evaluate:
            from score_mask_probe import evaluate
            evaluate(args.layout,seed)
        else:
            train(args.layout,seed)
