"""Matched validation of local dual-softmax and warp correspondence supervision."""
import argparse
from moglo_mask_probe import train
from moglo_conditional import ROOT

RUNS = ROOT/'runs/moglo_local_match'
VARIANTS = ('dual','warp','dual_warp')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('lane',type=int,choices=(0,1))
    parser.add_argument('--evaluate',action='store_true')
    args=parser.parse_args()
    jobs=[(layout,seed) for seed in range(3) for layout in VARIANTS]
    for layout,seed in jobs[args.lane::2]:
        if args.evaluate:
            from score_mask_probe import evaluate
            evaluate(layout,seed,runs=RUNS)
        else:
            train(layout,seed,runs=RUNS,options=dict(dual_softmax=layout in ('dual','dual_warp'),
                  warp_weight=.1 if layout in ('warp','dual_warp') else 0.))
