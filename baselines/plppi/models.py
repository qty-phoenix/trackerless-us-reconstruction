"""Journal PLPPI stages, using the four-frame architecture in Figure 6."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnext50_32x4d

from baselines.recon.models import dof_to_matrix, matrix_to_dof


def motion_parameters(image_motion):
    """Public PLPPI order is [Rz, Ry, Rx, tx, ty, tz], in radians and mm."""
    dof = matrix_to_dof(image_motion)
    return torch.cat((dof[..., 3:].flip(-1), dof[..., :3]), dim=-1)


def motion_matrices(parameters):
    dof = torch.cat((parameters[..., 3:], parameters[..., :3].flip(-1)), dim=-1)
    return dof_to_matrix(dof)


def correlation_volume(left, right, patch_size):
    """Channel dot products over a centered grid of offsets with zero padding."""
    batch, channels, height, width = left.shape
    patches = F.unfold(right, kernel_size=patch_size, padding=patch_size // 2)
    patches = patches.reshape(batch, channels, patch_size**2, height * width)
    volume = torch.einsum("bcl,bckl->bkl", left.flatten(2), patches)
    return volume.reshape(batch, patch_size**2, height, width)


class JournalPLPPI(nn.Module):
    """Regress three relative poses and expose the embedding used by TRL."""

    def __init__(self, patch_size=21, rotation_scale=1.0):
        super().__init__()
        if patch_size < 1 or patch_size % 2 != 1:
            raise ValueError("PLPPI correlation patch size must be a positive odd number")
        self.patch_size = patch_size
        self.register_buffer("parameter_scale", torch.tensor([rotation_scale] * 3 + [1.0] * 3),
                             persistent=False)
        self.spatial = nn.Conv2d(4, 64, 7, stride=2, padding=3, bias=False)
        self.temporal = nn.Sequential(
            nn.Conv2d(2, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.correlation_projection = nn.Sequential(
            nn.Conv2d(patch_size**2, 221, 1, bias=False),
            nn.BatchNorm2d(221),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(221, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
        )
        backbone = resnext50_32x4d(weights=None)
        self.fusion = nn.Sequential(backbone.bn1, backbone.relu, backbone.maxpool,
                                    backbone.layer1, backbone.layer2,
                                    backbone.layer3, backbone.layer4, backbone.avgpool)
        self.pose_head = nn.Linear(backbone.fc.in_features, 3 * 6)

    def forward(self, frames):
        if frames.ndim != 4 or frames.shape[1] != 4:
            raise ValueError("Journal PLPPI expects [batch, 4, height, width]")
        spatial = self.spatial(frames)
        temporal = self.temporal(torch.cat((frames[:, :2], frames[:, 2:]), dim=0))
        left, right = temporal.chunk(2, dim=0)
        correlation = correlation_volume(left, right, self.patch_size)
        motion = self.correlation_projection(correlation)
        motion = F.interpolate(motion, size=spatial.shape[-2:], mode="bilinear", align_corners=True)
        embedding = self.fusion(spatial + motion).flatten(1)
        motion = self.pose_head(embedding).reshape(-1, 3, 6) / self.parameter_scale
        return motion, embedding


def build_model(config):
    model = config.get("model")
    if model not in ("plppi_journal", "plppi_journal_consecutive") or config.get("num_samples") != 4:
        raise ValueError("Expected the four-frame journal PLPPI configuration")
    if model == "plppi_journal_consecutive" and config.get("sample_range") != 4:
        raise ValueError("The consecutive PLPPI model must be trained with four consecutive frames")
    rotation_scale = config.get("rotation_scale_mm_per_rad", 1.0)
    if rotation_scale <= 0:
        raise ValueError("PLPPI rotation scale must be positive")
    return JournalPLPPI(config["patch_size"], rotation_scale)
