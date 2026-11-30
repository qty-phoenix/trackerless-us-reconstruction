"""Train-split-only masked autoencoding for the CAT-Flow ViT encoder."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .models import PatchTransformer


class MAEFrameDataset(torch.utils.data.Dataset):
    """Memory-map individual B-mode frames from FairBench training subjects."""

    def __init__(self, preprocessed, frame_cache, split, size=(224, 224),
                 val_subjects=2, frame_stride=1, max_frames=0):
        rows = [json.loads(line) for line in
                (Path(preprocessed) / 'train.jsonl').read_text().splitlines() if line.strip()]
        subjects = sorted({row['subject'] for row in rows})
        if split not in ('train', 'val') or not 0 < val_subjects < len(subjects):
            raise ValueError('Require train/val split and a nonempty MAE validation subject set')
        selected = set(subjects[-val_subjects:] if split == 'val' else subjects[:-val_subjects])
        self.rows = [row for row in rows if row['subject'] in selected]
        self.frame_cache = Path(frame_cache).resolve()
        metadata = json.loads((self.frame_cache / 'metadata.json').read_text())
        if not metadata.get('complete') or metadata.get('dtype') != 'uint8':
            raise ValueError(f'Incomplete FairBench frame cache: {self.frame_cache}')
        self.source_size = int(metadata['height']), int(metadata['width'])
        self.size = tuple(size)
        self.frame_stride = int(frame_stride)
        if self.frame_stride < 1 or max_frames < 0:
            raise ValueError('Invalid MAE frame limits')
        self._files = {}
        entries = []
        for scan_index, row in enumerate(self.rows):
            entries.extend((scan_index, frame_index)
                           for frame_index in range(0, int(row['num_frames']), self.frame_stride))
        self.entries = entries[:max_frames] if max_frames else entries
        self.epoch = 0

    def __len__(self):
        return len(self.entries)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _frames(self, row):
        key = row['id']
        if key not in self._files:
            value = np.load(self.frame_cache / 'frames' / f'{key}.npy', mmap_mode='r')
            expected = (int(row['num_frames']), *self.source_size)
            if value.shape != expected or value.dtype != np.uint8:
                raise ValueError(f'Invalid cached frames for {key}: {value.shape}, {value.dtype}')
            self._files[key] = value
        return self._files[key]

    def __getitem__(self, index):
        scan_index, frame_index = self.entries[index]
        row = self.rows[scan_index]
        frame = torch.from_numpy(self._frames(row)[frame_index].copy())
        return {'frames': frame, 'frame_index': torch.tensor(index),
                'scan_id': row['id'], 'subject': row['subject']}

    def close(self):
        self._files.clear()

    def __getstate__(self):
        return {**self.__dict__, '_files': {}}


class MaskedAutoencoder(nn.Module):
    """MAE whose encoder state is directly loadable by ``CATFlowModel``."""

    def __init__(self, config):
        super().__init__()
        height, width = int(config['height']), int(config['width'])
        patch = int(config['patch_size'])
        dim = int(config['hidden_dim'])
        self.patch_size = patch
        self.mask_ratio = float(config.get('mask_ratio', .75))
        if not 0 < self.mask_ratio < 1:
            raise ValueError('mask_ratio must be in (0,1)')
        self.encoder = PatchTransformer(height, width, patch, dim,
                                        int(config['heads']), int(config['encoder_depth']))
        decoder_dim = int(config.get('decoder_dim', 512))
        decoder_heads = int(config.get('decoder_heads', 8))
        decoder_depth = int(config.get('decoder_depth', 4))
        self.decoder_embed = nn.Linear(dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        tokens = self.encoder.grid[0] * self.encoder.grid[1]
        self.decoder_position = nn.Parameter(torch.zeros(1, tokens, decoder_dim))
        layer = nn.TransformerEncoderLayer(decoder_dim, decoder_heads, decoder_dim * 4,
                                           dropout=0., activation='gelu', batch_first=True,
                                           norm_first=True)
        self.decoder = nn.TransformerEncoder(layer, decoder_depth,
                                             nn.LayerNorm(decoder_dim))
        self.decoder_prediction = nn.Linear(decoder_dim, patch * patch)
        nn.init.trunc_normal_(self.mask_token, std=.02)
        nn.init.trunc_normal_(self.decoder_position, std=.02)

    def patchify(self, frames):
        patch = self.patch_size
        if frames.ndim != 3 or frames.shape[-2] % patch or frames.shape[-1] % patch:
            raise ValueError('MAE frames must be [B,H,W] and divisible by patch size')
        values = frames.unfold(1, patch, patch).unfold(2, patch, patch)
        return values.contiguous().view(len(frames), -1, patch * patch)

    def forward(self, frames, generator=None):
        if frames.ndim != 3:
            raise ValueError('MAE frames must be [B,H,W]')
        batch = len(frames)
        tokens = self.encoder.patch_tokens(frames[:, None])
        tokens = tokens + self.encoder.position
        count = tokens.shape[1]
        keep = max(1, int(count * (1 - self.mask_ratio)))
        noise = torch.rand(batch, count, device=frames.device, generator=generator)
        shuffled = noise.argsort(dim=1)
        kept_indices = shuffled[:, :keep]
        visible = tokens.gather(1, kept_indices[..., None].expand(-1, -1, tokens.shape[-1]))
        encoded = self.encoder.transformer(visible)
        decoded = self.decoder_embed(encoded)
        full = self.mask_token.to(decoded).expand(batch, count, -1).clone()
        full.scatter_(1, kept_indices[..., None].expand(-1, -1, decoded.shape[-1]), decoded)
        prediction = self.decoder_prediction(
            self.decoder(full + self.decoder_position.to(decoded)))
        target = self.patchify(frames)
        target = (target - target.mean(-1, keepdim=True)) / target.var(
            -1, keepdim=True, unbiased=False).add(1e-6).sqrt()
        masked = torch.ones(batch, count, device=frames.device, dtype=torch.bool)
        masked.scatter_(1, kept_indices, False)
        loss = (prediction - target).square().mean(-1)
        return (loss * masked).sum() / masked.sum(), prediction, target, masked
