"""Local adaptation of dual-softmax matching and synthetic-warp correspondence supervision."""
import torch
from torch import nn
from torch.nn import functional as F

from .masked_match import LocalMatcher


class DualSoftmaxMatcher(LocalMatcher):
    def match_scores(self, left, right, query, loc):
        # Compete against *all* query pixels within radius two of each target,
        # not just the sparse anchors used by the pose head.
        b, _, h, w = left.shape
        source = left.flatten(2).transpose(1,2)
        dst = right.flatten(2).transpose(1,2)
        source = F.normalize(self.key(source).float(),dim=-1)
        source = source.index_copy(1,loc,F.normalize(self.key(query).float(),dim=-1))
        dst = F.normalize(self.key(dst).float(),dim=-1)
        keys = F.unfold(dst.transpose(1,2).reshape(b,-1,h,w),5,padding=2)
        keys = keys.reshape(b,-1,25,h*w)
        logits = 10*torch.einsum('bnc,bcjn->bjn',source,keys).float()
        # fold accumulates exp scores at each target, dropping padding. Only
        # interior anchors are read out; their 25 candidates are all valid.
        column_sum = F.fold(logits.exp(),(h,w),5,padding=2).flatten(1)
        offsets = self.offsets_yx[:,0]*w+self.offsets_yx[:,1]
        candidate_ids = loc[:,None]+offsets
        row = logits.index_select(2,loc).transpose(1,2)
        # Row-normalized product of the forward and reverse probabilities.
        scores = 2*row-column_sum[:,candidate_ids].log()
        return scores, row

    def distribution(self, left, right, query, candidates, loc):
        scores, _ = self.match_scores(left, right, query, loc)
        weights = scores.softmax(-1)
        return weights,(weights[...,None]*candidates).sum(2)


class CorrespondenceChangeModule(DualSoftmaxMatcher):
    """Encode the local displacement distribution and the aligned feature residual."""
    def __init__(self, channels, use_agreement, offset_cnn=False, change_cnn=False, gate=None, pairs=None):
        super().__init__(channels)
        self.use_agreement = use_agreement
        self.gate = gate
        self.pairs = pairs
        self.correspondence = nn.Sequential(nn.Linear(25, 64), nn.GELU())
        self.change = nn.Sequential(nn.Linear(channels, 64), nn.GELU())
        self.output = nn.Linear(128, 128)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

        self.offset_context = None
        if offset_cnn:
            self.offset_context = nn.Sequential(
                nn.Conv2d(1, 8, 3, padding=1), nn.GELU(), nn.Conv2d(8, 1, 1))
        self.change_context = None
        if change_cnn:
            self.change_context = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                nn.GELU(), nn.Conv2d(channels, channels, 1))

    @torch.no_grad()
    def branch_delta(self, agreement, query, reference, shape):
        # Scale within each pair so gates are independent of batch composition.
        def standardize(x):
            var, mean = torch.var_mean(x, dim=1, unbiased=False, keepdim=True)
            return (x - mean) * torch.rsqrt(var + 1e-6)

        q = query.float()
        magnitude = (q-reference).norm(dim=-1) / (q.norm(dim=-1)+reference.norm(dim=-1)+1e-6)
        if self.gate == 'temporal':
            # Every contiguous group of pairs belongs to a single input window.
            a = agreement.mean(1).reshape(-1, self.pairs)
            r = magnitude.mean(1).reshape_as(a)
            score = (standardize(a)-standardize(r))*0.5
            delta = 0.5 * torch.tanh(score)
            return (delta-delta.mean(1, keepdim=True)).reshape(-1, 1, 1)
        confidence = standardize(agreement)
        change = standardize(magnitude)
        if self.gate == 'confidence':
            score = confidence
        elif self.gate == 'residual':
            score = -change
        elif self.gate in ('joint', 'shifted'):
            score = (confidence-change)*0.5
        else:
            raise ValueError(self.gate)
        delta = 0.5 * torch.tanh(score)
        delta = delta - delta.mean(dim=1, keepdim=True)
        if self.gate == 'shifted':
            # Negative control: preserve the histogram, break spatial alignment.
            delta = delta.reshape(-1,*shape).roll((shape[0]//2,shape[1]//2),(1,2)).flatten(1)
        return delta.unsqueeze(-1)

    def evidence(self, left, right, query, loc):
        scores, row = self.match_scores(left, right, query, loc)
        agreement = (scores.logsumexp(-1) - row.logsumexp(-1)).exp()
        return scores.softmax(-1), agreement

    def forward(self, left, right, auxiliary=False):
        if auxiliary:
            raise ValueError("Correspondence/change module uses pose supervision only")
        query, candidates, loc, shape = self.tokens(left, right)
        weights, agreement = self.evidence(left, right, query, loc)
        reference = (weights.unsqueeze(-1) * candidates).sum(2)
        offset_features = weights
        if self.offset_context is not None:
            # Each 5x5 image is a displacement distribution at one anchor.
            window = weights.reshape(-1, 1, 5, 5)
            offset_features = (window + self.offset_context(window)).reshape_as(weights)
        correspondence = self.correspondence(offset_features)
        if self.use_agreement:
            correspondence = correspondence * (1 + agreement.unsqueeze(-1))
        residual = query.float() - reference
        if self.change_context is not None:
            # Here the two spatial axes index image anchors, not displacements.
            grid = residual.transpose(1, 2).reshape(len(query), -1, *shape)
            residual = (grid + self.change_context(grid)).flatten(2).transpose(1, 2)
        change = self.change(residual)
        if self.gate:
            delta = self.branch_delta(agreement, query, reference, shape)
            correspondence = correspondence * (1 + delta)
            change = change * (1 - delta)
        feature = self.output(torch.cat((correspondence, change), dim=-1))
        return feature.transpose(1, 2).reshape(len(query), 128, *shape), None


def warp_correspondence_loss(model, source):
    """Same-frame translated copy: known location, bilinear probability target."""
    b,_,h,w = source.shape
    device = source.device
    with torch.autocast(device_type=device.type,enabled=False):
        shift = torch.empty(b,2,device=device).uniform_(-6,6)
        y,x = torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
        grid = torch.stack((x,y),-1).float()[None]-shift[:,None,None,:]
        grid = grid*grid.new_tensor([2/(w-1),2/(h-1)])-1
        shifted = F.grid_sample(source.float(),grid,align_corners=True)
    # The auxiliary forward must not update pose-stream BN statistics twice.
    buffers = {name: value.clone() for name,value in model.shallow.named_buffers()}
    features = torch.func.functional_call(model.shallow,buffers,(torch.cat((source,shifted)),))
    left,right = features.chunk(2)
    q,candidates,loc,_ = model.matcher.tokens(left,right)
    weights,_ = model.matcher.distribution(left,right,q,candidates,loc)
    desired = shift.flip(1)/4
    target = (1-(model.matcher.offsets_yx[None]-desired[:,None,:]).abs()).clamp_min(0).prod(-1)
    # Use only visible tissue away from padded boundaries. Background priors
    # do not constitute local correspondence supervision.
    feature_width = left.shape[-1]
    ay,ax=4*(loc//feature_width),4*(loc%feature_width)
    valid=(F.avg_pool2d(source.float(),9,1,4)[:,0,ay,ax]>10/255)&(
        (ay>=16)&(ax>=16)&(ay<h-16)&(ax<w-16))
    ce=-(weights.clamp_min(1e-10).log()*target[:,None]).sum(-1)
    return (ce*valid).sum()/valid.sum().clamp_min(1)
