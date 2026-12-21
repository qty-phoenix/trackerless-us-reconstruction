"""Run gate experiments with one active GPU job and reusable scan outputs."""
import argparse

from moglo_supervision import GATES, RUNS, options, train
from score_moglo_supervision import evaluate, torch

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--groups', nargs='+', choices=GATES, default=list(GATES))
    parser.add_argument('--stage', choices=['train','score','both'], default='both')
    args = parser.parse_args()
    torch.set_num_threads(2)
    for group in args.groups:
        if args.stage != 'score':
            for seed in range(3):
                print('Training',group,seed,flush=True)
                train(group,seed,runs=RUNS,options=options(group))
        if args.stage != 'train':
            for seed in range(3):
                evaluate(group,seed,gpu_pixels=True)
            torch.cuda.empty_cache()
