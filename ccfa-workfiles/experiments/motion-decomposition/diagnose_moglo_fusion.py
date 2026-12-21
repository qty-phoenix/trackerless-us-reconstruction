"""Run the CPU diagnostics for completed checkpoints; optional queue follower."""
import argparse
import json
import time
from diagnose_moglo_gate import diagnose, torch
from moglo_fusion import BASES, STAGES, RUNS
from score_moglo_supervision import OUT, write_json

DEST = OUT.parent/'moglo_fusion'
GROUPS = [*BASES, *(f'{p}_{b}' for p in STAGES for b in BASES)]


def audit(group, seed, wait):
    folder = RUNS/group/f'seed_{seed}'
    deadline = time.monotonic()+1800
    while not (folder/'audit.json').exists():
        if not wait or time.monotonic()>deadline:
            raise TimeoutError(folder)
        time.sleep(10)
    dest = DEST/group
    dest.mkdir(parents=True,exist_ok=True)
    info = json.loads((folder/'audit.json').read_text())
    path = dest/f'diagnostic_{seed}.json'
    if path.exists() and json.loads(path.read_text()).get('checkpoint')==info['best_sha256']:
        return
    ckpt = torch.load(folder/'training/best.pt',map_location='cpu',weights_only=False)
    cfg = ckpt['config']
    rates = [g['lr'] for g in ckpt['optimizer']['param_groups']]
    assert rates==([1e-5,cfg['special_lr']] if 'special_lr' in cfg else [1e-5])
    assert ckpt['epoch']+1==info['selected_epoch']
    del ckpt
    diagnose(seed,group,dest)
    result = json.loads(path.read_text())
    write_json(path,dict(**result,checkpoint=info['best_sha256'],lrs=rates))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(3)
    for prefix in ['',*(s+'_' for s in STAGES)]:
        for seed in range(3):
            for base in BASES:
                audit(prefix+base,seed,args.wait)
