"""MoGLo patch search and spatial global-local attention on rectangular input.

The encoder, search radius, channel attention and recurrent heads follow US3D
revision a4dfe6f. The spatial grids are calculated from the cached image size.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.stride = stride
        self.skip = (nn.Conv2d(in_channels, out_channels, 1)
                     if in_channels != out_channels else nn.Identity())
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        skip = self.skip(x)
        if self.stride == 2:
            skip = F.max_pool2d(skip, 2, ceil_mode=True)
        return F.silu(self.body(x) + skip)


@torch.no_grad()
def patch_correlation(left, right, stride=4, radius=8):
    """Cosine volumes for 3x3 patches searched over a (2r-1)-square grid."""
    batch, _, height, width = left.shape
    search = 2 * radius - 1
    gh, gw = math.ceil(height / stride), math.ceil(width / stride)
    dtype = torch.bfloat16 if left.is_cuda else torch.float32
    query = F.normalize(F.unfold(left.to(dtype), 3, padding=1, stride=stride).float(), dim=1)
    dense = F.unfold(right.to(dtype), 3, padding=radius)
    dense = F.normalize(dense.float(), dim=1).to(dtype)
    dense = dense.reshape(batch, -1, height + search - 1, width + search - 1)
    regions = dense.unfold(2, search, stride).unfold(3, search, stride)
    # Pack one query and its candidate patches per spatial anchor.
    regions = regions.permute(0, 2, 3, 4, 5, 1).reshape(-1, search**2, query.shape[1])
    query = query.transpose(1, 2).reshape(-1, query.shape[1], 1).to(dtype)
    score = torch.bmm(regions, query)
    return score.reshape(batch, gh * gw, search, search).to(left.dtype)


class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 16, 1)
        self.score = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.SiLU(),
                                   nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, x):
        return self.score(x.mean((-2, -1), keepdim=True)) + self.score(x.amax((-2, -1), keepdim=True))


class SpatialAttention(nn.Module):
    def __init__(self, channels, global_channels, local_size, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.grid = tuple(math.ceil(length / patch) for length, patch in zip(local_size, patch_size))
        self.patch_count = math.prod(self.grid)
        self.local_weight = ChannelAttention(channels)
        self.global_weight = ChannelAttention(global_channels)
        self.global_spatial = nn.Sequential(nn.Conv2d(2, 1, 3, padding=1, bias=False),
                                            nn.BatchNorm2d(1), nn.Sigmoid())
        self.global_key = nn.Sequential(nn.Conv2d(global_channels, channels, 1, bias=False),
                                        nn.BatchNorm2d(channels), nn.SiLU())
        self.local_mix = nn.Sequential(nn.Conv3d(self.patch_count, global_channels // channels, 1, bias=False),
                                       nn.BatchNorm3d(global_channels // channels), nn.SiLU())

    def forward(self, local, global_map):
        ph, pw = self.patch_size
        gh, gw = self.grid
        pad_h, pad_w = gh * ph - local.shape[-2], gw * pw - local.shape[-1]
        local = F.pad(local, (0, pad_w, 0, pad_h))
        b, c = local.shape[:2]
        patches = local.reshape(b, c, gh, ph, gw, pw).permute(0, 2, 4, 1, 3, 5)
        patches = patches.reshape(b, self.patch_count, c, ph, pw)
        patches = patches * self.local_weight(patches.mean(1)).unsqueeze(1)
        global_map = global_map * self.global_weight(global_map)
        spatial_input = torch.cat((global_map.mean(1, keepdim=True), global_map.amax(1, keepdim=True)), 1)
        global_map = global_map * self.global_spatial(spatial_input)
        key = self.global_key(global_map).flatten(1)
        weights = (F.cosine_similarity(patches.flatten(2), key[:, None], dim=-1) + 1) / 2
        local_map = self.local_mix(patches * weights[:, :, None, None, None]).flatten(1, 2)
        return local_map, global_map, weights


class SpatialMoGLoNet(nn.Module):
    def __init__(self, num_samples=5, size=(120, 160), base=64):
        super().__init__()
        self.num_samples = num_samples
        self.size = tuple(size)
        local_size = tuple(math.ceil(n / 4) for n in size)
        global_size = tuple(max(math.ceil(n / 8) // 2, 1) for n in local_size)
        correlation_channels = math.prod(math.ceil(n / 4) for n in local_size)
        self.patch_size = global_size
        self.shallow = nn.Sequential(
            nn.Conv2d(1, base, 7, stride=2, padding=3, bias=False), nn.BatchNorm2d(base), nn.ReLU(),
            ResidualBlock(base, base), ResidualBlock(base, base), ResidualBlock(base, base, 2),
        )
        self.local = nn.Sequential(*(ResidualBlock(2 * base, 2 * base) for _ in range(4)))
        self.deep = nn.Sequential(
            ResidualBlock(2 * base, 4 * base, 2),
            *(ResidualBlock(4 * base, 4 * base) for _ in range(5)),
            ResidualBlock(4 * base, 4 * base, 2),
        )
        self.global_encoder = nn.Sequential(
            ResidualBlock(4 * base + correlation_channels, 8 * base),
            ResidualBlock(8 * base, 8 * base), ResidualBlock(8 * base, 8 * base, 2),
        )
        self.attention = SpatialAttention(2 * base, 8 * base, local_size, global_size)
        self.local_lstm = nn.LSTM(8 * base, 8 * base, batch_first=True)
        self.global_lstm = nn.LSTM(8 * base, 8 * base, batch_first=True)
        self.local_head = nn.Linear(8 * base, 6)
        self.global_head = nn.Linear(8 * base, 6)

    def forward(self, frames):
        b, count, _, h, w = frames.shape
        if count != self.num_samples or (h, w) != self.size:
            raise ValueError(f"Expected {self.num_samples} frames of size {self.size}")
        shallow = self.shallow(frames.flatten(0, 1)).unflatten(0, (b, count))
        left = shallow[:, :-1].flatten(0, 1)
        right = shallow[:, 1:].flatten(0, 1)
        correlation = patch_correlation(left, right)
        local_map = self.local(torch.cat((left, right), 1))
        features = self.deep(local_map)
        correlation = F.interpolate(correlation, size=features.shape[-2:], mode="bilinear", align_corners=True)
        global_map = self.global_encoder(torch.cat((features, correlation), 1))
        global_map = F.adaptive_avg_pool2d(global_map, self.patch_size)
        local_map, global_map, attention = self.attention(local_map, global_map)
        local = local_map.mean((-2, -1)).unflatten(0, (b, count - 1))
        global_token = global_map.mean((-2, -1)).unflatten(0, (b, count - 1))
        local_motion = self.local_head(self.local_lstm(local)[0])
        global_motion = self.global_head(self.global_lstm(global_token)[0])
        embedding = torch.cat((local_map, global_map), 1).flatten(1).unflatten(0, (b, count - 1))
        return torch.stack((local_motion, global_motion), 1), embedding, attention.unflatten(0, (b, count - 1))
