"""CAT + Q-Former + flow-matching DiT for trackerless ultrasound pose.

The smoke configuration deliberately uses a small trainable patch transformer
instead of the unavailable ultrasound-MAE ViT-B checkpoint.  The interfaces and
geometry remain suitable for replacing it with the paper-scale frozen encoder.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from models_longterm import pair_samples


def matrix_to_rotation_6d(matrix):
    """Zhou et al. continuous representation using the first two rows."""
    if matrix.shape[-2:] != (3, 3):
        raise ValueError('rotation matrix must end in [3,3]')
    return matrix[..., :2, :].clone().reshape(*matrix.shape[:-2], 6)


def rotation_6d_to_matrix(value, eps=1e-6):
    """Map a continuous 6-D rotation representation to SO(3)."""
    if value.shape[-1] != 6:
        raise ValueError('rotation representation must end in 6')
    first, second = value[..., :3], value[..., 3:]
    first = F.normalize(first, dim=-1, eps=eps)
    second = second - (first * second).sum(-1, keepdim=True) * first
    second = F.normalize(second, dim=-1, eps=eps)
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), -2)


def matrix_to_pose9(matrix, translation_scale_mm=1.):
    """Convert [...,4,4] transforms to rotation-6D plus scaled translation."""
    rotation = matrix_to_rotation_6d(matrix[..., :3, :3])
    translation = matrix[..., :3, 3] / translation_scale_mm
    return torch.cat((rotation, translation), -1)


def pose9_to_matrix(value, translation_scale_mm=1.):
    """Convert rotation-6D plus scaled translation to homogeneous transforms."""
    if value.shape[-1] != 9:
        raise ValueError('pose vector must end in 9')
    result = value.new_zeros(*value.shape[:-1], 4, 4)
    result[..., :3, :3] = rotation_6d_to_matrix(value[..., :6])
    result[..., :3, 3] = value[..., 6:] * translation_scale_mm
    result[..., 3, 3] = 1
    return result


def identity_pose9(*, device=None, dtype=None):
    matrix = torch.eye(4, device=device, dtype=dtype)
    return matrix_to_pose9(matrix)


def chain_pose_deltas(value, translation_scale_mm=1.):
    """Compose an N-entry sequence whose first delta is the identity pivot."""
    matrices = pose9_to_matrix(value, translation_scale_mm)
    identity = torch.eye(4, device=value.device, dtype=value.dtype)
    matrices = matrices.clone()
    matrices[..., 0, :, :] = identity
    current = identity.expand(*matrices.shape[:-3], 4, 4)
    output = [current]
    for index in range(1, matrices.shape[-3]):
        current = current @ matrices[..., index, :, :]
        output.append(current)
    return torch.stack(output, -3)


class PatchTransformer(nn.Module):
    """Small trainable stand-in for the paper's frozen ultrasound ViT-B."""

    def __init__(self, height, width, patch_size, dim, heads, depth):
        super().__init__()
        if min(height, width, patch_size) < 1:
            raise ValueError('Image and patch sizes must be positive')
        self.input_size = height, width
        self.padded_size = (math.ceil(height / patch_size) * patch_size,
                            math.ceil(width / patch_size) * patch_size)
        self.grid = self.padded_size[0] // patch_size, self.padded_size[1] // patch_size
        self.projection = nn.Conv2d(1, dim, patch_size, patch_size)
        self.position = nn.Parameter(torch.zeros(1, self.grid[0] * self.grid[1], dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.,
                                           activation='gelu', batch_first=True,
                                           norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, depth, nn.LayerNorm(dim))
        nn.init.trunc_normal_(self.position, std=.02)

    def patch_tokens(self, frames):
        if frames.ndim != 4:
            raise ValueError('frames must be [B,N,H,W]')
        batch, length, height, width = frames.shape
        if (height, width) != self.input_size:
            raise ValueError(f'Expected input size {self.input_size}, got {(height, width)}')
        frames = F.pad(frames, (0, self.padded_size[1] - width,
                               0, self.padded_size[0] - height))
        tokens = self.projection(frames.reshape(batch * length, 1, *self.padded_size))
        if tuple(tokens.shape[-2:]) != self.grid:
            raise ValueError(f'Unexpected token grid {tuple(tokens.shape[-2:])}')
        return tokens.flatten(2).transpose(1, 2)

    def forward(self, frames):
        batch, length = frames.shape[:2]
        tokens = self.patch_tokens(frames) + self.position
        tokens = self.transformer(tokens)
        return tokens.reshape(batch, length, tokens.shape[1], tokens.shape[2])


class SpatialCNNEncoder(nn.Module):
    """Encode each frame independently on a spatial CAT token grid."""

    def __init__(self, height, width, dim, stride=16):
        super().__init__()
        if min(height, width, dim) < 1:
            raise ValueError('Image and feature sizes must be positive')
        if stride not in (8, 16):
            raise ValueError('CNN encoder stride must be 8 or 16')
        self.input_size = height, width
        self.grid = math.ceil(height / stride), math.ceil(width / stride)
        channels = (1, 32, 64, 96, 128)
        layers = []
        for source, target, step in zip(channels, channels[1:], (2, 2, 2, stride // 8)):
            layers.extend((nn.Conv2d(source, target, 3, stride=step, padding=1, bias=False),
                           nn.GroupNorm(8, target), nn.GELU()))
        self.features = nn.Sequential(*layers, nn.Conv2d(channels[-1], dim, 1))
        self.norm = nn.LayerNorm(dim)

    def forward(self, frames):
        if frames.ndim != 4 or tuple(frames.shape[-2:]) != self.input_size:
            raise ValueError(f'Expected frames [B,N,{self.input_size[0]},{self.input_size[1]}]')
        batch, length = frames.shape[:2]
        grid = self.features(frames.reshape(batch * length, 1, *self.input_size))
        tokens = self.norm(grid.flatten(2).transpose(1, 2))
        return tokens.unflatten(0, (batch, length))


class MAEVisionTransformerEncoder(nn.Module):
    """Facebook-MAE-compatible ViT encoder for external ultrasound weights.

    Unlike :class:`PatchTransformer`, this preserves the three-channel patch
    projection, CLS token, ImageNet normalization, and 1e-6 LayerNorm epsilon
    used by the upstream MAE implementation. The CLS token participates in
    every attention block but is removed from the returned 2-D token grid.
    """

    def __init__(self, height, width, patch_size, dim, heads, depth,
                 image_mean=(.485, .456, .406), image_std=(.229, .224, .225),
                 resize_position=False):
        super().__init__()
        if min(height, width, patch_size) < 1:
            raise ValueError('Image and patch sizes must be positive')
        if (height % patch_size or width % patch_size) and not resize_position:
            raise ValueError('External MAE inputs must be divisible by patch size')
        if len(image_mean) != 3 or len(image_std) != 3 or min(image_std) <= 0:
            raise ValueError('External MAE normalization requires three valid channels')
        self.input_size = int(height), int(width)
        self.resize_position = resize_position
        self.grid = math.ceil(height / patch_size), math.ceil(width / patch_size)
        self.padded_size = tuple(length * patch_size for length in self.grid)
        self.projection = nn.Conv2d(3, dim, patch_size, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.position = nn.Parameter(
            torch.zeros(1, self.grid[0] * self.grid[1] + 1, dim),
            requires_grad=False)
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 4, dropout=0., activation='gelu', batch_first=True,
            norm_first=True, layer_norm_eps=1e-6)
        self.transformer = nn.TransformerEncoder(
            layer, depth, nn.LayerNorm(dim, eps=1e-6), enable_nested_tensor=False)
        self.register_buffer('image_mean', torch.tensor(image_mean).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer('image_std', torch.tensor(image_std).view(1, 3, 1, 1),
                             persistent=False)

    def patch_tokens(self, frames):
        if frames.ndim != 4:
            raise ValueError('frames must be [B,N,H,W]')
        batch, length, height, width = frames.shape
        if (height, width) != self.input_size:
            raise ValueError(f'Expected input size {self.input_size}, got {(height, width)}')
        images = frames.reshape(batch * length, 1, height, width).expand(-1, 3, -1, -1)
        images = (images - self.image_mean.to(images)) / self.image_std.to(images)
        if self.padded_size != self.input_size:
            images = F.pad(images, (0, self.padded_size[1] - width,
                                    0, self.padded_size[0] - height))
        tokens = self.projection(images)
        if tuple(tokens.shape[-2:]) != self.grid:
            raise ValueError(f'Unexpected token grid {tuple(tokens.shape[-2:])}')
        return tokens.flatten(2).transpose(1, 2)

    def forward(self, frames):
        batch, length = frames.shape[:2]
        patches = self.patch_tokens(frames)
        cls = self.cls_token.expand(len(patches), -1, -1)
        tokens = torch.cat((cls, patches), 1) + self.position
        tokens = self.transformer(tokens)[:, 1:]
        return tokens.reshape(batch, length, tokens.shape[1], tokens.shape[2])


def build_cat_flow_encoder(config):
    """Build a single-frame encoder for CAT's spatial token grid."""
    family = config.get('encoder_family', 'native_patch_transformer')
    if family == 'spatial_cnn':
        return SpatialCNNEncoder(int(config['height']), int(config['width']),
                                 int(config['hidden_dim']), int(config.get('encoder_stride', 16)))
    arguments = (int(config['height']), int(config['width']), int(config['patch_size']),
                 int(config['hidden_dim']), int(config['heads']),
                 int(config['encoder_depth']))
    if family == 'native_patch_transformer':
        return PatchTransformer(*arguments)
    if family == 'facebook_mae_vit':
        return MAEVisionTransformerEncoder(
            *arguments,
            image_mean=tuple(config.get('encoder_image_mean', (.485, .456, .406))),
            image_std=tuple(config.get('encoder_image_std', (.229, .224, .225))),
            resize_position=config.get('encoder_resize_position', False))
    raise ValueError(f'Unknown CAT-Flow encoder family: {family}')


def _checkpoint_model_state(checkpoint):
    if not isinstance(checkpoint, dict):
        raise TypeError('Encoder checkpoint must contain a state dictionary')
    state = checkpoint.get('model_ema', checkpoint.get('model',
                           checkpoint.get('state_dict', checkpoint)))
    if not isinstance(state, dict) or not state:
        raise ValueError('Encoder checkpoint has no model state')
    cleaned = {}
    for name, value in state.items():
        while name.startswith(('module.', 'model.')):
            name = name.split('.', 1)[1]
        cleaned[name] = value
    return cleaned


def _facebook_mae_encoder_state(encoder, source):
    if not isinstance(encoder, MAEVisionTransformerEncoder):
        raise TypeError('Facebook MAE weights require MAEVisionTransformerEncoder')
    mapped = {
        'projection.weight': source.get('patch_embed.proj.weight'),
        'projection.bias': source.get('patch_embed.proj.bias'),
        'cls_token': source.get('cls_token'),
        'position': source.get('pos_embed'),
        'transformer.norm.weight': source.get('norm.weight'),
        'transformer.norm.bias': source.get('norm.bias'),
    }
    for index in range(len(encoder.transformer.layers)):
        source_prefix = f'blocks.{index}.'
        target_prefix = f'transformer.layers.{index}.'
        pairs = {
            'norm1.weight': 'norm1.weight',
            'norm1.bias': 'norm1.bias',
            'self_attn.in_proj_weight': 'attn.qkv.weight',
            'self_attn.in_proj_bias': 'attn.qkv.bias',
            'self_attn.out_proj.weight': 'attn.proj.weight',
            'self_attn.out_proj.bias': 'attn.proj.bias',
            'norm2.weight': 'norm2.weight',
            'norm2.bias': 'norm2.bias',
            'linear1.weight': 'mlp.fc1.weight',
            'linear1.bias': 'mlp.fc1.bias',
            'linear2.weight': 'mlp.fc2.weight',
            'linear2.bias': 'mlp.fc2.bias',
        }
        mapped.update({target_prefix + target: source.get(source_prefix + original)
                       for target, original in pairs.items()})
    missing_source = [name for name, value in mapped.items() if value is None]
    if missing_source:
        raise RuntimeError(f'External MAE checkpoint is missing encoder tensors: {missing_source}')
    expected = encoder.state_dict()
    position = mapped['position']
    if encoder.resize_position and position.shape != expected['position'].shape:
        source_grid = math.isqrt(position.shape[1] - 1)
        if source_grid ** 2 != position.shape[1] - 1:
            raise ValueError('Expected a square patch grid in the MAE checkpoint')
        cls_position, patches = position[:, :1], position[:, 1:]
        patches = patches.reshape(1, source_grid, source_grid, -1).permute(0, 3, 1, 2)
        patches = F.interpolate(patches.float(), size=encoder.grid, mode='bicubic',
                                align_corners=False).to(position.dtype)
        patches = patches.flatten(2).transpose(1, 2)
        mapped['position'] = torch.cat((cls_position, patches), dim=1)
    shape_errors = {name: (tuple(value.shape), tuple(expected[name].shape))
                    for name, value in mapped.items()
                    if name not in expected or value.shape != expected[name].shape}
    if shape_errors:
        raise RuntimeError(f'External MAE encoder shape mismatch: {shape_errors}')
    return mapped


def load_cat_flow_encoder_state(encoder, checkpoint, checkpoint_format='auto'):
    """Strictly load a native CAT-Flow or standard Facebook-MAE checkpoint."""
    source = _checkpoint_model_state(checkpoint)
    if checkpoint_format == 'auto':
        checkpoint_format = ('facebook_mae' if 'patch_embed.proj.weight' in source
                             else 'native_cat_flow')
    if checkpoint_format == 'facebook_mae':
        state = _facebook_mae_encoder_state(encoder, source)
        ignored = len(source) - len(state)
    elif checkpoint_format == 'native_cat_flow':
        state = {name.removeprefix('encoder.'): value for name, value in source.items()
                 if name.startswith('encoder.')}
        ignored = len(source) - len(state)
        if not state:
            raise RuntimeError('Native CAT-Flow checkpoint has no encoder tensors')
    else:
        raise ValueError(f'Unknown encoder checkpoint format: {checkpoint_format}')
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f'Encoder checkpoint mismatch: missing={missing}, '
                           f'unexpected={unexpected}')
    return {'checkpoint_format': checkpoint_format, 'encoder_tensors': len(state),
            'ignored_tensors': max(0, ignored)}


class CorrespondenceAwareTokenizer(nn.Module):
    """Equations 3--10: mutual matching, alignment, displacement and entropy."""

    def __init__(self, dim, grid, temperature=1.):
        super().__init__()
        if temperature <= 0:
            raise ValueError('temperature must be positive')
        self.temperature = temperature
        self.displacement = nn.Sequential(nn.Linear(2, dim), nn.GELU(),
                                          nn.Linear(dim, dim))
        self.relation = nn.Sequential(nn.Linear(dim * 3, dim), nn.GELU(),
                                      nn.LayerNorm(dim), nn.Linear(dim, dim))
        y, x = torch.meshgrid(torch.linspace(-1, 1, grid[0]),
                              torch.linspace(-1, 1, grid[1]), indexing='ij')
        self.register_buffer('coordinates', torch.stack((x.flatten(), y.flatten()), -1))

    def forward(self, features, return_diagnostics=False, *, weight_tokens=True,
                match_tokens=True):
        if features.ndim != 4 or features.shape[1] < 2:
            raise ValueError('features must be [B,N,T,C] with N >= 2')
        if not match_tokens:
            displacement = torch.zeros_like(features[:, :-1, :, :2])
            return self.relation(torch.cat((features[:, :-1], features[:, 1:],
                                            self.displacement(displacement)), -1))
        previous = F.normalize(features[:, :-1], dim=-1)
        current = F.normalize(features[:, 1:], dim=-1)
        similarity = previous @ current.transpose(-1, -2) / self.temperature
        forward = similarity.softmax(-1)
        backward = similarity.softmax(-2)
        mutual = forward * backward
        probability = mutual / mutual.sum(-1, keepdim=True).clamp_min(1e-8)
        aligned = probability @ features[:, 1:]
        coordinates = self.coordinates.to(features)
        matched = probability @ coordinates
        displacement = matched - coordinates
        relation = self.relation(torch.cat((features[:, :-1], aligned,
                                            self.displacement(displacement)), -1))
        entropy = -(probability * probability.clamp_min(1e-8).log()).sum(-1)
        confidence = 1 - entropy / math.log(probability.shape[-1])
        tokens = relation * confidence.unsqueeze(-1) if weight_tokens else relation
        if return_diagnostics:
            return tokens, {'probability': probability, 'confidence': confidence,
                              'lattice_displacement': displacement}
        return tokens


class QueryFormerLayer(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True)
        self.output_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(),
                                 nn.Linear(dim * 4, dim))

    def forward(self, query, memory, confidence=None):
        keys = self.memory_norm(memory)
        values = keys if confidence is None else keys * confidence.unsqueeze(-1)
        update, _ = self.attention(self.query_norm(query), keys, values, need_weights=False)
        query = query + update
        return query + self.mlp(self.output_norm(query))


class QueryFormer(nn.Module):
    def __init__(self, dim, heads, queries, depth):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(1, queries, dim))
        self.layers = nn.ModuleList(QueryFormerLayer(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.queries, std=.02)

    def forward(self, relation, confidence=None):
        batch, pairs, tokens, dim = relation.shape
        memory = relation.reshape(batch * pairs, tokens, dim)
        if confidence is not None:
            confidence = confidence.reshape(batch * pairs, tokens)
        query = self.queries.expand(batch * pairs, -1, -1)
        for layer in self.layers:
            query = layer(query, memory, confidence)
        return self.norm(query).reshape(batch, pairs, query.shape[1], dim)


class DiTBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.self_attention = nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True)
        self.cross_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, value, context):
        normalized = self.self_norm(value)
        update, _ = self.self_attention(normalized, normalized, normalized, need_weights=False)
        value = value + update
        update, _ = self.cross_attention(self.cross_norm(value), self.context_norm(context),
                                         self.context_norm(context), need_weights=False)
        value = value + update
        return value + self.mlp(self.mlp_norm(value))


def timestep_embedding(timestep, dim):
    half = dim // 2
    exponent = -math.log(10000) * torch.arange(half, device=timestep.device,
                                               dtype=timestep.dtype) / max(half - 1, 1)
    phase = timestep[:, None] * exponent.exp()[None]
    value = torch.cat((phase.sin(), phase.cos()), -1)
    return F.pad(value, (0, dim - value.shape[-1]))


class FlowDiT(nn.Module):
    def __init__(self, sequence_length, dim, heads, depth):
        super().__init__()
        self.input = nn.Linear(9, dim)
        self.position = nn.Parameter(torch.zeros(1, sequence_length, dim))
        self.time = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))
        self.blocks = nn.ModuleList(DiTBlock(dim, heads) for _ in range(depth))
        self.output = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 9))
        nn.init.trunc_normal_(self.position, std=.02)

    def forward(self, noisy_pose, timestep, context):
        if noisy_pose.shape[1] != self.position.shape[1]:
            raise ValueError(f'Expected {self.position.shape[1]} pose tokens')
        value = (self.input(noisy_pose) + self.position +
                 self.time(timestep_embedding(timestep, self.position.shape[-1]))[:, None])
        for block in self.blocks:
            value = block(value, context)
        return self.output(value)


class LongTermPairHead(nn.Module):
    """Regress every window-relative tool transform in Long-Term pair order."""

    def __init__(self, sequence_length, dim, heads, depth):
        super().__init__()
        self.position = nn.Parameter(torch.empty(1, sequence_length, dim))
        nn.init.trunc_normal_(self.position, std=.02)
        self.blocks = nn.ModuleList(DiTBlock(dim, heads) for _ in range(depth))
        self.output = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, 6))
        nn.init.normal_(self.output[-1].weight, std=1e-4)
        nn.init.zeros_(self.output[-1].bias)
        self.register_buffer('pairs', pair_samples(sequence_length, sequence_length - 1),
                             persistent=False)

    def forward(self, context):
        value = self.position.expand(len(context), -1, -1)
        for block in self.blocks:
            value = block(value, context)
        endpoints = torch.cat((value[:, self.pairs[:, 0]], value[:, self.pairs[:, 1]]), -1)
        return self.output(endpoints)


class SpatialPairReadout(nn.Module):
    """Pool each pair's spatial token grid and apply a shared readout."""

    def __init__(self, dim, grid, outputs, output_std):
        super().__init__()
        self.grid = grid
        self.output = nn.Sequential(nn.Linear(8 * dim, 256), nn.GELU(),
                                    nn.Linear(256, outputs))
        if output_std:
            nn.init.normal_(self.output[-1].weight, std=output_std)
        else:
            nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, relation):
        batch, pairs, _, dim = relation.shape
        grid = relation.flatten(0, 1).transpose(1, 2).reshape(-1, dim, *self.grid)
        pooled = F.adaptive_avg_pool2d(grid, (2, 4)).flatten(1)
        return self.output(pooled).unflatten(0, (batch, pairs))


class LocalPairHead(SpatialPairReadout):
    """Read one tool-frame 6-DoF transform from each pair's CAT token grid."""

    def __init__(self, dim, grid):
        super().__init__(dim, grid, outputs=6, output_std=1e-4)

    def forward(self, relation):
        motion = super().forward(relation)
        # Keep rotation updates comparable to translations at ~100 mm lever arms.
        return torch.cat((motion[..., :3] * .01, motion[..., 3:]), dim=-1)


class CATFlowModel(nn.Module):
    """End-to-end smoke implementation of the paper's load-bearing modules."""

    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        self.sequence_length = int(config['num_samples'])
        dim = int(config['hidden_dim'])
        self.encoder = build_cat_flow_encoder(config)
        self.encoder_trainable = bool(config.get('encoder_trainable', True))
        if not self.encoder_trainable:
            self.encoder.requires_grad_(False)
        self.subtract_constant_features = bool(
            config.get('correspondence_subtract_constant_features', False))
        if self.subtract_constant_features and self.encoder_trainable:
            raise ValueError('Constant-feature subtraction requires a frozen encoder')
        self.register_buffer('_encoder_constant_features', None, persistent=False)
        self.tokenizer = CorrespondenceAwareTokenizer(
            dim, self.encoder.grid, config.get('correspondence_temperature', 1.))
        self.pose_head = config.get('pose_head', 'flow')
        self.match_tokens = bool(config.get('match_tokens', True))
        self.encoder_patch_only = bool(config.get('encoder_patch_only', False))
        if self.encoder_patch_only and (self.encoder_trainable or not isinstance(
                self.encoder, MAEVisionTransformerEncoder)):
            raise ValueError('Patch-only encoding requires a frozen MAE encoder')
        if self.pose_head == 'local_pair':
            self.local_head = LocalPairHead(dim, self.encoder.grid)
            return
        if self.pose_head == 'inplane_residual':
            from baselines.two_frame_cnn.models import TwoFrameCNN

            self.local_head = SpatialPairReadout(dim, self.encoder.grid, outputs=2, output_std=0.)
            self.pose_initializer = TwoFrameCNN(config.get('baseline_dropout', .25),
                                               config['height'], config['width'])
            self.pose_initializer.requires_grad_(False).eval()
            return

        heads = int(config['heads'])
        self.query_former = QueryFormer(dim, heads, config['query_tokens'],
                                       config['query_depth'])
        if self.pose_head in ('flow', 'direct_adjacent'):
            self.dit = FlowDiT(self.sequence_length, dim, heads, config['dit_depth'])
        elif self.pose_head == 'longterm':
            self.dit = LongTermPairHead(self.sequence_length, dim, heads, config['dit_depth'])
        else:
            raise ValueError(f'Unknown CAT pose head: {self.pose_head}')
        self.pair_time_encoding = bool(config.get('pair_time_encoding', False))
        self.confidence_value_gate = bool(config.get('confidence_value_gate', False))
        self.pool_context = bool(config.get('pool_context', False))
        if self.confidence_value_gate and (not self.match_tokens or self.pool_context):
            raise ValueError('Confidence value gating requires matching and Q-Former')

    def _encode_frames(self, frames):
        if self.encoder_trainable:
            return self.encoder(frames)
        with torch.no_grad():
            encode = self.encoder
            if self.encoder_patch_only:
                encode = lambda images: self.encoder.patch_tokens(images).unflatten(
                    0, images.shape[:2])
            features = encode(frames)
            if self.subtract_constant_features:
                if self._encoder_constant_features is None:
                    zeros = frames.new_zeros(1, 1, *frames.shape[-2:])
                    self._encoder_constant_features = encode(zeros)
                features = features - self._encoder_constant_features.to(features)
            return features

    def condition(self, frames, return_diagnostics=False):
        return self.condition_features(self._encode_frames(frames), return_diagnostics)

    def condition_features(self, features, return_diagnostics=False):
        if self.pose_head in ('local_pair', 'inplane_residual'):
            relation = self.tokenizer(features, return_diagnostics and self.match_tokens,
                                      weight_tokens=False, match_tokens=self.match_tokens)
            return (relation, None) if return_diagnostics and not self.match_tokens else relation
        if self.match_tokens:
            relation = self.tokenizer(
                features, return_diagnostics or self.confidence_value_gate,
                weight_tokens=not self.confidence_value_gate)
        else:
            relation = self.tokenizer(features, match_tokens=False)
        diagnostics = None
        if self.match_tokens and (return_diagnostics or self.confidence_value_gate):
            relation, diagnostics = relation
        confidence = diagnostics['confidence'].clamp(0, 1) if self.confidence_value_gate else None
        if self.pool_context:
            batch, pairs, tokens, dim = relation.shape
            memory = relation.reshape(batch * pairs, tokens, dim).transpose(1, 2)
            pooled = F.adaptive_avg_pool1d(memory, self.config['query_tokens']).transpose(1, 2)
            compressed = F.layer_norm(pooled, (dim,)).reshape(batch, pairs, -1, dim)
        else:
            compressed = self.query_former(relation, confidence)
        if self.pair_time_encoding:
            # Share the time index with the pose token predicted for this edge.
            compressed = compressed + self.dit.position[:, 1:, None]
        pivot = compressed.new_zeros(compressed.shape[0], 1, compressed.shape[2],
                                     compressed.shape[3])
        context = torch.cat((pivot, compressed), 1)
        context = context.flatten(1, 2)
        return (context, diagnostics) if return_diagnostics else context

    def train(self, mode=True):
        super().train(mode)
        if not self.encoder_trainable:
            self.encoder.eval()
        if self.pose_head == 'inplane_residual':
            self.pose_initializer.eval()
        return self

    def velocity(self, noisy_pose, timestep, context):
        return self.dit(noisy_pose, timestep, context)

    def forward(self, frames, noisy_pose=None, timestep=None):
        context = self.condition(frames)
        if self.pose_head == 'local_pair':
            return self.local_head(context)
        if self.pose_head == 'inplane_residual':
            from baselines.recon.models import dof_to_matrix

            pairs = torch.stack((frames[:, :-1], frames[:, 1:]), dim=2).flatten(0, 1)
            with torch.no_grad():
                motion = self.pose_initializer(pairs).float()
                motion = torch.cat((motion[:, :3], torch.deg2rad(motion[:, 3:])), dim=-1)
                base = dof_to_matrix(motion).unflatten(0, (frames.shape[0], frames.shape[1] - 1))
            correction = self.local_head(context).float()
            corrected = base.clone()
            corrected[..., :2, 3] = base[..., :2, 3] + correction
            return corrected, base
        if self.pose_head == 'longterm':
            return self.dit(context)
        if self.pose_head == 'direct_adjacent':
            pose = context.new_zeros(len(frames), self.sequence_length, 9)
            timestep = context.new_ones(len(frames))
            identity = identity_pose9(device=pose.device, dtype=pose.dtype)
            return self.velocity(pose, timestep, context) + identity
        return self.velocity(noisy_pose, timestep, context)

    def sample(self, frames, steps=50, generator=None, noise_sigma=1., num_samples=1):
        if self.pose_head == 'direct_adjacent':
            if num_samples != 1:
                raise ValueError('Direct regression returns one deterministic sample')
            return self(frames)
        if self.pose_head != 'flow':
            raise ValueError('ODE sampling requires the flow pose head')
        if steps < 1:
            raise ValueError('ODE steps must be positive')
        if num_samples < 1:
            raise ValueError('Number of ODE samples must be positive')
        context = self.condition(frames)
        batch = frames.shape[0]
        if num_samples > 1:
            context = context[:, None].expand(-1, num_samples, -1, -1)
            context = context.reshape(batch * num_samples, *context.shape[2:])
        value = torch.randn(batch * num_samples, self.sequence_length, 9,
                            device=frames.device, dtype=frames.dtype,
                            generator=generator) * noise_sigma
        step_size = 1. / steps
        for index in range(steps):
            timestep = value.new_full((len(value),), index / steps)
            value = value + step_size * self.velocity(value, timestep, context)
        value = value.clone()
        value[:, 0] = identity_pose9(device=value.device, dtype=value.dtype)
        value = value.reshape(batch, num_samples, self.sequence_length, 9)
        return value[:, 0] if num_samples == 1 else value
