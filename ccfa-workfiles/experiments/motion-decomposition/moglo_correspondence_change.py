"""Paired validation of correspondence/change encoding and round-trip weighting."""
import argparse

from moglo_conditional import ROOT
from moglo_mask_probe import train
from score_local_match import natural
from score_mask_probe import evaluate

RUNS = ROOT/'runs/moglo_correspondence_change'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('layout', choices=('dual', 'split', 'agreement', 'agreement_cnn'))
    parser.add_argument('--no-patch', action='store_true')
    parser.add_argument('--seeds', type=int, nargs='+', choices=range(3), default=range(3))
    args = parser.parse_args()
    layout = args.layout
    runs = ROOT/'runs/moglo_no_patch' if args.no_patch else RUNS
    options = dict(dual_softmax=True, warp_weight=0.)
    if layout != 'dual':
        options['correspondence_agreement'] = layout in ('agreement','agreement_cnn')
    if args.no_patch:
        options['use_patch_correlation'] = False
    if layout == 'agreement_cnn':
        options.update(offset_cnn=True, change_cnn=True)
    for seed in args.seeds:
        train(layout, seed, runs=runs, options=options)
        evaluate(layout, seed, runs=runs)
        natural(layout, seed, runs=runs)
