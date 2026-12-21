"""Paired full-scan evaluation with identical batched inference for C0-C5."""
import argparse
import json
import os

import h5py
import numpy as np
import torch

from moglo_supervision import BASE, MODES, RUNS
from score_moglo_conditional import (DATA, HERE, Predictor, audit_training, compare,
                                     image_edges, interval, load_rows, pixel_distances,
                                     scorer_for, write_json)
from inference import _window_starts, moglo_window_transforms, read_window, stitch_windows
from geometry import calibration_tensors

GROUPS = ['C0', *MODES]
OUT = HERE/'results/moglo_supervision'


@torch.inference_mode()
def predict(predictor, row):
    # Reproduce the native normalize -> resize -> round sequence once per scan.
    cache = RUNS/'frames'/(row['id']+'.npy')
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(DATA/row['frames_path']) as f:
            raw = f['frames']
            x = read_window(raw, 0, len(raw), predictor.size, predictor.device)
        tmp = cache.with_suffix(f'.{os.getpid()}.npy')
        np.save(tmp, (x*255).round().byte().cpu().numpy())
        tmp.replace(cache)
    frames = torch.from_numpy(np.load(cache)).cuda().float()/255
    size = predictor.window
    starts = _window_starts(len(frames), size, size-1)
    indices = torch.tensor(starts,device='cuda')[:,None]+torch.arange(size,device='cuda')
    windows = frames[indices.clamp_max(len(frames)-1)]
    scale = frames.new_tensor(predictor.config['motion_scale'])
    _, spatial = calibration_tensors(DATA/'calib_matrix.csv', predictor.device)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        outputs = [predictor.model(batch.unsqueeze(2))[0] for batch in windows.split(16)]
    poses = moglo_window_transforms(torch.cat(outputs).float().mean(1)*scale, spatial).cpu()
    mapping = dict(zip(starts, poses))
    return stitch_windows(len(frames), size, lambda i,j: mapping[i][:j-i]).numpy()


def evaluate(layout,seed, *, gpu_pixels=False, epochs=4, fixed_last=False):
    if gpu_pixels:
        from native_pixel_gpu import native_pixels as distances
    else:
        def distances(matrix):
            return pixel_distances(matrix, 480, 640)

    folder = RUNS/layout/f'seed_{seed}'
    source = BASE/f'seed_{seed}' if layout=='C0' else folder
    history = source/'training/history.json'
    if not history.exists() or len(json.loads(history.read_text())) != epochs:
        raise ValueError(f'Training is incomplete in {source}')
    folder.mkdir(exist_ok=True,parents=True)
    audit = audit_training(source,seed,epochs)
    reference = json.loads((BASE/f'seed_{seed}/audit.json').read_text())
    for key in ('initial_sha256','sample_order_sha256'):
        assert audit['first_four_sha256' if key=='sample_order_sha256' else key]==reference[key], key
    if layout=='C0':
        assert audit['best_sha256']==reference['best_sha256']
    if fixed_last:
        folder = folder/'fixed_last'
        folder.mkdir(exist_ok=True)
        from prepare import sha256
        audit['last_sha256'] = sha256(source/'training/last.pt')
    write_json(folder/'audit.json',audit)
    checkpoint = 'last.pt' if fixed_last else 'best.pt'
    predictor = Predictor(source/'training'/checkpoint,device='cuda',method='moglo_net')
    predictor.model.eval()
    for row in load_rows(('val',)):
        path = folder/'validation'/(row['id']+'.json')
        if path.exists():
            continue
        pose = predict(predictor,row)
        with h5py.File(DATA/row['tforms_path']) as f:
            truth = f['tforms'][:].astype(np.float64)
        scorer = scorer_for(row,{'truth':truth})
        gpe = distances(scorer.prediction(pose).image_global()[1:].numpy()-scorer.global_mm)

        def local(tool):
            g = scorer.prediction(tool).image_global()
            return (torch.linalg.inv(g[:-1])[:,:3,:3]@(g[1:]-g[:-1])[:,:3]).numpy()

        lpe = distances(local(torch.from_numpy(pose))-local(scorer.truth))
        edges, target = image_edges(pose), image_edges(truth)
        pixels = tuple(distances(m) for m in compare.geometry_terms(edges,target))
        metrics = compare.measures(edges,target,pixels=pixels)
        for name, take in compare.motion_groups(target).items():
            if take.sum()>=5:
                metrics[name+'_normal_mm'] = float(pixels[1][take].mean())
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp = path.with_suffix(f'.{os.getpid()}.tmp')
        write_json(tmp,dict(seed=seed,layout=layout,subject=row['subject'],scan=row['id'],
                            GPE=gpe.mean(),end_GPE=gpe[-1],LPE=lpe.mean(),**metrics))
        tmp.replace(path)
    print(layout,seed,'complete',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('lane',type=int,choices=(0,1))
    parser.add_argument('--groups', nargs='+', choices=GROUPS, default=GROUPS)
    parser.add_argument('--gpu-pixels', action='store_true')
    parser.add_argument('--wait-training', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    jobs = [(method,seed) for method in args.groups for seed in range(3)]
    for method,seed in jobs[args.lane::2]:
        if args.wait_training and method != 'C0':
            import time
            path = RUNS/method/f'seed_{seed}'/'training/history.json'
            deadline = time.monotonic()+3600
            while not path.exists() or len(json.loads(path.read_text())) < 4:
                if time.monotonic()>deadline:
                    raise TimeoutError(path)
                time.sleep(5)
        evaluate(method,seed,gpu_pixels=args.gpu_pixels)
