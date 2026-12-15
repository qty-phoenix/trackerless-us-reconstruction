"""3D ResNeXt-50 with spatial-temporal attention for DC2-Net.

The paper specifies a 3D ResNeXt-50 backbone and an attention map generated
from its final residual feature map.  The authors did not release source code,
so the attention branch below uses the conventional residual sigmoid gating
shown in the paper: a 1x1x1 bottleneck predicts one attention weight per
spatial-temporal location before global pooling and six-DoF regression.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ResNeXtBottleneck3D(nn.Module):
    expansion = 4

    def __init__(self, in_channels, channels, stride=1, groups=32, base_width=4,
                 temporal_stride=1):
        super().__init__()
        width = int(channels * (base_width / 64.0)) * groups
        spatial_stride = (temporal_stride, stride, stride)
        self.body = nn.Sequential(
            nn.Conv3d(in_channels, width, 1, bias=False),
            nn.BatchNorm3d(width), nn.ReLU(inplace=True),
            nn.Conv3d(width, width, 3, spatial_stride, 1, groups=groups, bias=False),
            nn.BatchNorm3d(width), nn.ReLU(inplace=True),
            nn.Conv3d(width, channels * self.expansion, 1, bias=False),
            nn.BatchNorm3d(channels * self.expansion))
        self.skip = (nn.Identity() if spatial_stride == (1, 1, 1) and in_channels == channels * self.expansion
                     else nn.Sequential(
                         nn.Conv3d(in_channels, channels * self.expansion, 1,
                                   spatial_stride, bias=False),
                         nn.BatchNorm3d(channels * self.expansion)))

    def forward(self, value):
        return F.relu(self.body(value) + self.skip(value), inplace=True)


class ResNeXt3D(nn.Module):
    def __init__(self, layers, groups, base_width, temporal_downsample=False):
        super().__init__()
        if len(layers) != 4 or min(layers) < 1:
            raise ValueError('3D ResNeXt requires four nonempty residual stages')
        self.groups, self.base_width = groups, base_width
        self.in_channels = 64
        self.stem = nn.Sequential(
            nn.Conv3d(1, 64, (3, 7, 7), (1, 2, 2), (1, 3, 3), bias=False),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
        self.layer1 = self._stage(64, layers[0], 1)
        temporal_stride = 2 if temporal_downsample else 1
        self.layer2 = self._stage(128, layers[1], 2, temporal_stride)
        self.layer3 = self._stage(256, layers[2], 2, temporal_stride)
        self.layer4 = self._stage(512, layers[3], 2, temporal_stride)

    def _stage(self, channels, blocks, stride, temporal_stride=1):
        result = [ResNeXtBottleneck3D(self.in_channels, channels, stride,
                                      self.groups, self.base_width, temporal_stride)]
        self.in_channels = channels * ResNeXtBottleneck3D.expansion
        result.extend(ResNeXtBottleneck3D(self.in_channels, channels, 1,
                                          self.groups, self.base_width)
                      for _ in range(1, blocks))
        return nn.Sequential(*result)

    def _initialize(self):
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm3d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def features(self, value):
        return self.layer4(self.layer3(self.layer2(self.layer1(self.stem(value)))))


class MotionHead(nn.Module):
    """Matched nonlinear readouts of the pooled DC2 features."""

    def __init__(self, layout):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(2048, 92), nn.GELU())
        if layout == 'joint':
            self.branches = nn.ModuleList([nn.Sequential(nn.Linear(92, 64), nn.GELU(), nn.Linear(64, 6))])
            order = range(6)
        else:
            groups = {'mixed': (0, 2, 3, 1, 4, 5), 'geometric': (0, 1, 5, 2, 3, 4)}
            order = groups[layout]
            # 64*(92+1+6) = 2*33*(92+1+3), including hidden biases.
            self.branches = nn.ModuleList([
                nn.Sequential(nn.Linear(92, 33), nn.GELU(), nn.Linear(33, 3)) for _ in range(2)])
        self.register_buffer('restore_order', torch.tensor(list(order)).argsort(), persistent=False)
        for branch in self.branches:
            nn.init.zeros_(branch[-1].bias)

    def forward(self, embedding):
        hidden = self.shared(embedding)
        return torch.cat([branch(hidden) for branch in self.branches], -1)[..., self.restore_order]


def native_dc2_motion(motion, center_mm):
    """Convert center displacement and native XYZ Euler degrees to image-origin DoF."""
    from baselines.recon.models import dof_to_matrix
    with torch.autocast(device_type=motion.device.type, enabled=False):
        motion = motion.float()
        rotation = dof_to_matrix(torch.cat((motion[..., :3], torch.deg2rad(motion[..., 3:])), -1))[..., :3, :3]
        # (R-I)c avoids subtracting two large, nearly equal center positions.
        delta = (rotation - torch.eye(3, device=motion.device, dtype=motion.dtype)) @ center_mm[:3]
        return torch.cat((motion[..., :3] - delta, motion[..., 3:]), -1)


class DC2Net(ResNeXt3D):
    """Return one mean adjacent motion vector for each input video segment."""

    def __init__(self, layers=(3, 4, 6, 3), groups=32, base_width=4, head_layout='linear'):
        super().__init__(layers, groups, base_width)
        self.attention = nn.Sequential(
            nn.Conv3d(2048, 256, 1, bias=False), nn.BatchNorm3d(256),
            nn.ReLU(inplace=True), nn.Conv3d(256, 1, 1), nn.Sigmoid())
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Linear(2048, 6)
        self._initialize()
        nn.init.zeros_(self.head.bias)
        # Construct the new readout after backbone initialization so all arms
        # start from the same encoder and attention weights for a given seed.
        if head_layout != 'linear':
            self.head = MotionHead(head_layout)

    def forward(self, frames):
        if frames.ndim != 4 or frames.shape[1] < 2:
            raise ValueError('DC2-Net input must be [B,T,H,W] with T >= 2')
        # Per-video intensity normalization follows the paper's normalization
        # objective while avoiding any validation-set statistics.
        value = frames[:, None]
        value = (value - value.mean((-3, -2, -1), keepdim=True)) / (
            value.std((-3, -2, -1), keepdim=True) + 1e-6)
        value = self.features(value)
        attention = self.attention(value)
        embedding = self.pool(value * (1 + attention)).flatten(1)
        return self.head(embedding), embedding, attention
