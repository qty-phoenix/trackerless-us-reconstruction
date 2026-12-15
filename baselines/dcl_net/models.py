"""DCL-Net ResNeXt-50 and attention, adapted from MIT-licensed DIAL-RPI code."""

from torch import nn

from baselines.dc2_net.models import ResNeXt3D


class DCLNet(ResNeXt3D):
    def __init__(self):
        super().__init__((3, 4, 6, 3), 32, 4, temporal_downsample=True)
        self.attention = nn.Sequential(
            nn.BatchNorm3d(2048), nn.Conv3d(2048, 1024, 1), nn.ReLU(inplace=True),
            nn.Conv3d(1024, 1, 1), nn.BatchNorm3d(1), nn.Sigmoid(),
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Linear(2048, 6)
        self._initialize()

    def forward(self, frames):
        value = self.features(frames[:, None])
        attention = self.attention(value)
        embedding = self.pool(value * attention).flatten(1)
        return self.head(embedding), embedding, attention
