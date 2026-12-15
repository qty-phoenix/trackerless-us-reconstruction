"""Paired frozen-DCL ablation with native B-mode patch correlation volumes."""
import argparse

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import cross_backbone as cb
import compare
from measure import CENTER, PATCH_CENTERS, SPACING


OUT = compare.OUTPUT / 'dcl_alignment' / 'paired'
SEEDS = (0, 1, 2)
NORMAL = [2, 3, 4]
BATCH = 32


def xy_grid(axis, device):
    y, x = torch.meshgrid(axis.to(device), axis.to(device), indexing='ij')
    return torch.stack((x, y), -1).flatten(0, 1)


class Correlator:
    def __init__(self, device):
        self.device = device
        self.center = torch.as_tensor(CENTER, device=device, dtype=torch.float)
        self.spacing = torch.as_tensor(SPACING.copy(), device=device, dtype=torch.float)
        centers = torch.as_tensor(PATCH_CENTERS, device=device, dtype=torch.float)
        self.anchor = centers[:, None, :] + xy_grid(torch.arange(-6, 7, 2), device)
        self.offsets = xy_grid(torch.arange(-2, 3, 2), device)

    def align(self, edges):
        # DCL edges map the following slice to the current centered image frame.
        # Invert its SE(2) projection to fetch following-image samples at reference locations.
        yaw = torch.atan2(edges[:, 1, 0], edges[:, 0, 0])
        c, s = yaw.cos(), yaw.sin()
        rot = torch.stack((c, -s, s, c), -1).reshape(-1, 2, 2)
        points = (self.anchor - self.center) * self.spacing
        centered = points[None] - edges[:, None, None, :2, 3]
        return torch.einsum('bpki,bij->bpkj', centered, rot) / self.spacing + self.center

    @staticmethod
    def sample(frames, pixels):
        h, w = frames.shape[-2:]
        grid = pixels * pixels.new_tensor([2 / (w-1), 2 / (h-1)]) - 1
        return F.grid_sample(frames[:, None], grid.flatten(1, -3), align_corners=True)[:, 0]

    def volumes(self, first, following, edges, aligned):
        b = len(first)
        anchor = self.anchor.expand(b, -1, -1, -1)
        ref = self.sample(first, anchor)
        brightness = ref.mean(-1, keepdim=True)
        ref = ref - brightness
        appearance = torch.cat((brightness.squeeze(-1), ref.square().mean(-1).sqrt()), 1)

        def correlate(center):
            positions = center[:, :, None] + self.offsets[None, None, :, None]
            moving = self.sample(following, positions).reshape(b, len(PATCH_CENTERS), 9, -1)
            moving -= moving.mean(-1, keepdim=True)
            den = moving.norm(dim=-1) * ref.norm(dim=-1)[:, :, None]
            return ((moving * ref[:, :, None]).sum(-1) / den.clamp_min(1)).flatten(1)

        volume = correlate(self.align(edges) if aligned else anchor)
        return torch.cat((appearance, volume), 1)

    def check(self):
        image = torch.rand((1, 480, 640), device=self.device) * 255
        pose = torch.eye(4, device=self.device)[None]
        raw = self.volumes(image, image, pose, False)
        identity = self.volumes(image, image, pose, True)
        torch.testing.assert_close(raw, identity, atol=2e-4, rtol=0)
        pose[:, 0, 3] = 3 * self.spacing[0]
        moving = image.roll(-3, -1)
        raw = self.volumes(image, moving, pose, False)[:, 60:]
        aligned = self.volumes(image, moving, pose, True)[:, 60:]
        assert aligned.reshape(-1, 9)[:, 4].min() > .999
        assert raw.reshape(-1, 9)[:, 4].mean() < .3


def extract(row, corr, aligned):
    train = row['role'] == 'train'
    with np.load(cb.cache_path(row)) as data:
        idx = data['index']
        ctx = data['dcl_net_obs'][:, :54]
        edge = data['dcl_net_edges'] if train else compare.image_edges(cb.archived(row, 'dcl_net'))
    assert np.array_equal(idx, cb.train_indices(row) if train else np.arange(row['num_frames']-1))
    volumes = []
    with h5py.File(cb.DATA / row['frames_path']) as f:
        for start in range(0, len(idx), BATCH):
            select = idx[start:start+BATCH]
            images = torch.from_numpy(f['frames'][select[0]:select[-1]+2]).to(corr.device).float()
            poses = torch.as_tensor(edge[start:start+BATCH], device=corr.device, dtype=torch.float)
            volumes.append(corr.volumes(images[:-1], images[1:], poses, aligned).cpu().numpy())
    features = np.concatenate((ctx, np.concatenate(volumes)), axis=1)
    assert np.isfinite(features).all()
    return idx, edge, features


def make_head(dim):
    head = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 3))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


def fit(folder, corr, aligned):
    xs, ys = [], []
    for row in cb.load_rows(('train',)):
        idx, edge, x = extract(row, corr, aligned)
        truth = compare.image_edges(cb.load_scan(row)['truth'])[idx]
        xs.append(x)
        ys.append(compare.residual(edge, truth)[:, NORMAL])
    x = torch.as_tensor(np.concatenate(xs), device=corr.device)
    y = torch.as_tensor(np.concatenate(ys), device=corr.device, dtype=torch.float)
    assert len(y) == 3840
    mean = x.mean(0)
    std = x.std(0, unbiased=False).clamp_min(1e-4)
    scale = y.square().mean(0).sqrt().clamp_min(y.new_tensor([.02, .0002, .0002]))
    x, y = (x-mean)/std, y/scale
    models = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        head = make_head(x.shape[1]).to(corr.device)
        opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.001)
        for _ in range(20):
            for i in np.array_split(rng.permutation(len(y)), 30):
                loss = F.smooth_l1_loss(head(x[i]), y[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
        torch.save(dict(head=head.state_dict(), mean=mean, std=std, scale=scale),
                   folder / f'seed_{seed}.pt')
        models.append(head.eval())
    return models, mean, std, scale


@torch.no_grad()
def score(row, corr, aligned, models, mean, std, scale):
    _, edge, x = extract(row, corr, aligned)
    x = (torch.as_tensor(x, device=corr.device)-mean)/std
    updates = [(model(x)*scale).cpu().numpy() for model in models]
    return score_updates(row, edge, updates, 'aligned' if aligned else 'raw')


def score_updates(row, edge, updates, layout):
    truth_scan = cb.load_scan(row)
    truth = compare.image_edges(truth_scan['truth'])
    scorer = cb.scorer_for(row, truth_scan)
    first = cb.archived(row, 'dcl_net')[0]
    groups = compare.motion_groups(truth)
    records = []
    for seed, update in zip(SEEDS, updates, strict=True):
        delta = np.zeros((len(edge), 6))
        delta[:, NORMAL] = update
        pred = compare.apply(edge, delta)
        pose = compare.trajectory(pred, first)
        pixels = compare.component_pixels(pred, truth)
        geo = compare.measures(pred, truth, pixels=pixels)
        common = dict(role=row['role'], subject=row['subject'], scan=row['id'], seed=seed,
                      layout=layout)
        records.append(dict(**common, subset='all', **geo, **scorer.metrics(pose)))
        for part in compare.subgroup_records(row, common['layout'], seed, pred, truth,
                                            groups=groups, pixels=pixels):
            records.append(part)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('raw', 'aligned'))
    args = parser.parse_args()
    folder = OUT / args.variant
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    corr = Correlator(torch.device('cuda'))
    corr.check()
    aligned = args.variant == 'aligned'
    paths = [folder / f'seed_{seed}.pt' for seed in SEEDS]
    if all(p.exists() for p in paths):
        models = []
        for p in paths:
            state = torch.load(p, map_location=corr.device, weights_only=True)
            mean, std, scale = (state[k] for k in ('mean','std','scale'))
            model = make_head(len(mean)).to(corr.device)
            model.load_state_dict(state['head'])
            models.append(model.eval())
    else:
        models, mean, std, scale = fit(folder, corr, aligned)
    print('Training complete. Starting whole-scan evaluations.', flush=True)
    rows = cb.load_rows(compare.ROLES)
    for i, row in enumerate(rows, 1):
        path = folder / row['role'] / (row['id']+'.json')
        if not path.exists():
            records = score(row, corr, aligned, models, mean, std, scale)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.tmp')
            cb.write_json(tmp, records)
            tmp.replace(path)
        if i % 12 == 0:
            print(f'{i}/{len(rows)} scans', flush=True)


if __name__ == '__main__':
    main()
