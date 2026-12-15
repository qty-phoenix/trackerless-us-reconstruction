"""Learn a shared native-resolution CNN before DCL patch correlation."""
import argparse

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import dcl_alignment as base
from dcl_alignment import cb, compare


OUT = base.OUT.parent / 'learned'
RADIUS = 13


def tiles(frames, centers):
    # Integer crops preserve native samples and supply a halo for the encoder.
    device = frames.device
    offsets = torch.arange(-RADIUS, RADIUS+1, device=device)
    x = centers[..., 0, None] + offsets
    y = centers[..., 1, None] + offsets
    if x.min()<0 or x.max()>=frames.shape[-1] or y.min()<0 or y.max()>=frames.shape[-2]:
        raise ValueError('Patch outside the image')
    batch = torch.arange(len(frames), device=device)[:, None, None, None]
    return frames[batch, y[..., None], x[:, :, None, :]]


def inputs(images, edges, context, corr, aligned):
    b = len(edges)
    anchor = corr.anchor.expand(b, -1, -1, -1)
    moving = corr.align(edges) if aligned else anchor
    centers = moving[:, :, 24].round().long()
    grid = moving[:, :, None] + corr.offsets[None, None, :, None] - centers[:, :, None, None]
    if grid.abs().max() >= RADIUS - 1:
        raise ValueError('Samples exceed the convolution halo')
    first = tiles(images[:-1], anchor[:, :, 24].long())
    second = tiles(images[1:], centers)
    ref = first[..., RADIUS-6:RADIUS+7:2, RADIUS-6:RADIUS+7:2].float().flatten(-2)
    appearance = torch.cat((ref.mean(-1), ref.std(-1, unbiased=False)), 1)
    return first, second, grid / RADIUS, torch.cat((context, appearance), 1)


class LearnedCorrelation(nn.Module):
    def __init__(self, mean, std, scale):
        super().__init__()
        self.head = base.make_head(384)
        self.encoder = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 1, 1))
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)
        for name, value in [('mean', mean), ('std', std), ('scale', scale)]:
            self.register_buffer(name, value)

    def encode(self, image):
        x = image.flatten(0, 1)[:, None].float()
        return x + 255 * self.encoder(x / 255)

    def features(self, first, second, grid, context):
        b, p = first.shape[:2]
        ref = self.encode(first)[:, 0, RADIUS-6:RADIUS+7:2, RADIUS-6:RADIUS+7:2]
        ref = ref.reshape(b, p, 1, 49)
        moving = F.grid_sample(self.encode(second), grid.flatten(0, 1), align_corners=True)
        moving = moving.reshape(b, p, 9, 49)
        ref, moving = ref-ref.mean(-1, keepdim=True), moving-moving.mean(-1, keepdim=True)
        den = ref.norm(dim=-1)*moving.norm(dim=-1)
        volume = (ref*moving).sum(-1) / den.clamp_min(1)
        return torch.cat((context, volume.flatten(1)), 1)

    def forward(self, *data):
        return self.head((self.features(*data)-self.mean)/self.std)


def scan_data(row, corr, aligned):
    training = row['role']=='train'
    with np.load(cb.cache_path(row)) as f:
        index = f['index']
        context = torch.as_tensor(f['dcl_net_obs'][:, :54], device=corr.device)
        edge = f['dcl_net_edges'] if training else compare.image_edges(cb.archived(row, 'dcl_net'))
    np.testing.assert_array_equal(index, cb.train_indices(row) if training else np.arange(row['num_frames']-1))
    batches = []
    with h5py.File(cb.DATA / row['frames_path']) as f:
        for start in range(0, len(index), base.BATCH):
            sl = slice(start, start+base.BATCH)
            ids = index[sl]
            images = torch.from_numpy(f['frames'][ids[0]:ids[-1]+2]).to(corr.device)
            poses = torch.as_tensor(edge[sl], device=corr.device, dtype=torch.float)
            batches.append(inputs(images, poses, context[sl], corr, aligned))
    return index, edge, [torch.cat(parts) for parts in zip(*batches)]


def make_model(variant, seed, device):
    grey = torch.load(base.OUT/variant/f'seed_{seed}.pt', map_location='cpu', weights_only=True)
    torch.manual_seed(seed)
    return LearnedCorrelation(*(grey[k] for k in ('mean','std','scale'))).to(device)


def run(variant):
    folder = OUT / variant
    folder.mkdir(parents=True, exist_ok=True)
    corr = base.Correlator(torch.device('cuda'))
    aligned = variant=='aligned'
    torch.set_num_threads(2)
    models = []
    rows = cb.load_rows(('train',))
    # Compare the zero-residual CNN to the published grayscale feature implementation.
    _, _, original = base.extract(rows[0], corr, aligned)
    _, _, patches = scan_data(rows[0], corr, aligned)
    with torch.no_grad():
        identity = make_model(variant, 0, corr.device).features(*patches).cpu().numpy()
    np.testing.assert_allclose(identity, original, atol=.002, rtol=.0001)
    print('Native image vs tile feature replay passed', flush=True)
    training = None
    for seed in base.SEEDS:
        model = make_model(variant, seed, corr.device)
        path = folder / f'seed_{seed}.pt'
        if path.exists():
            model.load_state_dict(torch.load(path, map_location=corr.device, weights_only=True))
        else:
            if training is None:
                items, labels = [], []
                for row in rows:
                    idx, edge, features = scan_data(row, corr, aligned)
                    target = compare.image_edges(cb.load_scan(row)['truth'])[idx]
                    labels.append(compare.residual(edge, target)[:, base.NORMAL])
                    items.append(features)
                training = [torch.cat(parts) for parts in zip(*items)]
                target = torch.as_tensor(np.concatenate(labels),device=corr.device,dtype=torch.float)
                assert len(target)==3840
                del items
            opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
            rng = np.random.default_rng(seed)
            for epoch in range(20):
                for i in np.array_split(rng.permutation(len(target)), 30):
                    pred = model(*(part[i] for part in training))
                    loss = F.smooth_l1_loss(pred, target[i]/model.scale)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                if (epoch+1)%5==0:
                    print(f'seed {seed}, epoch {epoch+1}/20, loss {loss.item():.5f}',flush=True)
            assert torch.isfinite(loss) and model.encoder[-1].weight.norm().item()>0
            tmp = path.with_suffix('.tmp')
            torch.save(model.state_dict(), tmp)
            tmp.replace(path)
        models.append(model.eval())
    del training
    with torch.inference_mode():
        for n,row in enumerate(cb.load_rows(compare.ROLES),1):
            path = folder / row['role'] / (row['id']+'.json')
            if not path.exists():
                _, edge, features = scan_data(row, corr, aligned)
                updates = []
                for model in models:
                    pred = torch.cat([model(*batch) for batch in zip(*(part.split(base.BATCH) for part in features))])
                    updates.append((pred*model.scale).cpu().numpy())
                records = base.score_updates(row, edge, updates, variant)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix('.tmp')
                cb.write_json(tmp, records)
                tmp.replace(path)
            if n%24==0:
                print(f'{n}/192 scored',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('raw','aligned'))
    run(parser.parse_args().variant)
