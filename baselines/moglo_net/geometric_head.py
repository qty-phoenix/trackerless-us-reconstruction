"""Geometric motion readouts in calibrated image-center coordinates."""
import torch
from torch import nn

from baselines.nr_rec_fus.models.rigid_pose import se3_from_vec


class GeometricReadout(nn.Module):
    def __init__(self, features, config):
        super().__init__()
        self.conditional = config['motion_readout'] == 'conditional'
        self.plane = nn.Linear(features, 3)
        self.normal = nn.Linear(features, 3)
        self.plane_hidden = nn.Linear(features, 32)
        self.normal_hidden = nn.Linear(features, 32)
        self.plane_residual = nn.Linear(32, 3)
        self.normal_residual = nn.Linear(32, 3)
        for output in (self.plane_residual, self.normal_residual):
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)
        self.refine = None
        if config.get('refine_pose'):
            self.refine = nn.Sequential(nn.Linear(features, 32), nn.GELU(), nn.Linear(32, features))
            nn.init.zeros_(self.refine[-1].weight)
            nn.init.zeros_(self.refine[-1].bias)
        self.register_buffer('scale', torch.tensor(config['motion_scale'], dtype=torch.float32))
        self.register_buffer('center', torch.tensor(config['image_center_mm'], dtype=torch.float32))

    @torch.no_grad()
    def initialize_from(self, weight, bias):
        # The pretrained translation is at the origin. Initialize the center
        # displacement t+(R-I)c with its first-order term t+w cross c.
        mapping = torch.eye(6, device=self.scale.device)
        rotations = torch.eye(3, device=self.scale.device) * self.scale[3:]
        shift = torch.linalg.cross(rotations, self.center.expand_as(rotations))
        mapping[:3, 3:] = shift.T / self.scale[:3, None]
        for layer, indices in ((self.plane,[0,1,5]), (self.normal,[2,3,4])):
            transform = mapping[indices]
            layer.weight.copy_(transform @ weight)
            layer.bias.copy_(transform @ bias)

    def components(self, value):
        if self.refine is not None:
            value = value + self.refine(value)
        plane = self.plane(value) + self.plane_residual(torch.nn.functional.gelu(self.plane_hidden(value)))
        hidden = self.normal_hidden(value)
        if self.conditional:
            # Add to three distinct hidden channels; B and C have identical parameter counts.
            hidden = torch.cat((hidden[..., :3] + plane.detach(), hidden[..., 3:]), dim=-1)
        normal = self.normal(value) + self.normal_residual(torch.nn.functional.gelu(hidden))
        return plane, normal

    def forward(self, value):
        plane, normal = self.components(value)
        with torch.autocast(value.device.type, enabled=False):
            centered = torch.cat((plane[..., :2], normal, plane[..., 2:]), -1).float()*self.scale
            rot = se3_from_vec(centered)[..., :3, :3]
            shift = ((rot-torch.eye(3, device=value.device)) @ self.center)
            return torch.cat((centered[..., :3]-shift, centered[..., 3:]), -1)/self.scale
