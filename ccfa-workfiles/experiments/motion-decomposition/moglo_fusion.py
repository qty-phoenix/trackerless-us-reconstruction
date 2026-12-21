"""Four single-factor ablations, each with and without the G1 gate."""
import argparse
import shutil
from moglo_supervision import RUNS, options, train

STAGES = {
    'P0': dict(special_lr_prefix='matcher.output.',special_lr=1e-4),
    'P1': dict(fusion_mode='rms'),
    'P2': dict(fusion_mode='learned',special_lr_prefix='fusion_gain',special_lr=1e-3),
    'P3': dict(epochs=8),
}
BASES = ('C2','G1')


def prepare(stage, base, seed):
    name = stage+'_'+base
    folder = RUNS/name/f'seed_{seed}'/'training'
    if stage=='P3' and not (folder/'last.pt').exists():
        src = RUNS/base/f'seed_{seed}'/'training'
        folder.mkdir(parents=True,exist_ok=True)
        for file in ('steps.jsonl','history.json','best.pt','last.pt'):
            tmp = folder/(file+'.tmp')
            shutil.copyfile(src/file,tmp)
            tmp.replace(folder/file)
    train(name,seed,runs=RUNS,options=dict(options(base),**STAGES[stage]))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stages',nargs='+',choices=STAGES,default=list(STAGES))
    p.add_argument('--action',choices=['train','score','both'],default='both')
    args=p.parse_args()
    for stage in args.stages:
        for seed in range(3):
            for base in BASES:
                print(stage,base,seed,args.action,flush=True)
                if args.action!='score':
                    prepare(stage,base,seed)
                if args.action!='train':
                    from score_moglo_supervision import evaluate,torch
                    torch.set_num_threads(2)
                    evaluate(stage+'_'+base,seed,gpu_pixels=True,epochs=STAGES[stage].get('epochs',4))
                    torch.cuda.empty_cache()
