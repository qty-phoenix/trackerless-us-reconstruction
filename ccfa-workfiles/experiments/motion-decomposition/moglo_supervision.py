"""Paired C1-C11 experiments, with C0 from the no-patch CNN series."""
import argparse
from moglo_conditional import ROOT, CALIB
from moglo_mask_probe import train

RUNS = ROOT/'runs/moglo_supervision'
BASE = ROOT/'runs/moglo_no_patch/agreement_cnn'
GATES = dict(G1='joint', G2='confidence', G3='residual', G4='shifted', G5='temporal')
MODES = dict(C1='normal', C2='both', C3=None, C4='both', C5='isolated',
             C6='full', C7='matched', C8='weighted', C9='isolated_only',
             C10='both_full', C11='both', **dict.fromkeys(GATES, 'both'))


def options(layout):
    scale = CALIB['pixel_to_mm'].diagonal()[:3]
    extra = dict(refine_pose=True) if layout == "C11" else {}
    if layout in GATES:
        extra["evidence_gate"] = GATES[layout]
    return dict(**extra, dual_softmax=True, correspondence_agreement=True, warp_weight=0.,
                offset_cnn=True, change_cnn=True, use_patch_correlation=False,
                geometric_pose=layout in ('C3','C4','C5','C9','C10','C11'), point_supervision=MODES[layout],
                image_center_mm=(scale*[320.5,240.5,0]).tolist(),
                image_half_extent_mm=(scale*[319.5,239.5,0]).tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('lane',type=int,choices=(0,1))
    parser.add_argument('--groups', nargs='+', choices=MODES, default=list(MODES))
    args = parser.parse_args()
    jobs = [(layout,seed) for layout in args.groups for seed in range(3)]
    for layout,seed in jobs[args.lane::2]:
        print(layout,seed,flush=True)
        train(layout,seed,runs=RUNS,options=options(layout))
