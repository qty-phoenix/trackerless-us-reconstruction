"""Local matching and post-match changes with optional masked cross-frame supervision."""
import torch
from torch import nn
from torch.nn import functional as F

from .spatial import SpatialMoGLoNet, patch_correlation


class LocalMatcher(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.key = nn.Linear(channels, 32, bias=False)
        offsets = torch.cartesian_prod(torch.arange(-2, 3), torch.arange(-2, 3))
        self.register_buffer('offsets_yx', offsets)

    def tokens(self, left, right):
        b, c, h, w = left.shape
        y, x = torch.meshgrid(torch.arange(2,h-2,4,device=left.device),
                              torch.arange(2,w-2,4,device=left.device),indexing='ij')
        loc = (y*w+x).flatten()
        delta = self.offsets_yx[:,0]*w + self.offsets_yx[:,1]
        query = left.flatten(2).transpose(1,2)[:,loc]
        candidates = right.flatten(2).transpose(1,2)[:,loc[:,None]+delta]
        return query, candidates, loc, y.shape

    def masked_query(self, left, loc, mask):
        # Masked anchor tokens are four feature pixels apart. Zero all selected
        # anchors before gathering context; the decoder sees only reference values.
        flat = left.flatten(2).clone()
        flat[:,:,loc] = flat[:,:,loc] * (~mask[:,None]).to(flat.dtype)
        ctx = F.avg_pool2d(flat.reshape_as(left),3,1,1)*9/8
        return ctx.flatten(2).transpose(1,2)[:,loc]

    def match(self, query, candidates):
        q = F.normalize(self.key(query).float(),dim=-1)
        k = F.normalize(self.key(candidates).float(),dim=-1)
        weights = (10*(q[:,:,None]*k).sum(-1)).softmax(-1)
        value = (weights[:,:,:,None]*candidates).sum(2)
        return weights,value

    def distribution(self, left, right, query, candidates, loc):
        return self.match(query,candidates)

    def sample_mask(self, query):
        b,n = query.shape[:2]
        selected = torch.rand(b,n,device=query.device).argsort(dim=1)[:,:max(1,int(n*.1))]
        return torch.zeros(b,n,device=query.device,dtype=torch.bool).scatter_(1,selected,True)

    def forward(self, left, right, auxiliary):
        q, candidates, loc, shape = self.tokens(left,right)
        weights, recon = self.distribution(left,right,q,candidates,loc)
        feature = torch.cat((weights,q.float()-recon),-1).transpose(1,2).reshape(len(q),-1,*shape)
        loss = None
        if auxiliary:
            mask = self.sample_mask(q)
            ctx = self.masked_query(left,loc,mask)
            _, masked_value = self.match(ctx[mask][:,None],candidates[mask][:,None])
            loss = (1-F.cosine_similarity(masked_value[:,0].float(),q[mask].detach().float(),dim=-1)).mean()
        return feature,loss


class MaskedMatchMoGLo(SpatialMoGLoNet):
    def __init__(self,config):
        super().__init__(config['num_samples'],(config['height'],config['width']))
        if 'correspondence_agreement' in config:
            from .local_matching import CorrespondenceChangeModule
            self.matcher = CorrespondenceChangeModule(
                64, config['correspondence_agreement'],
                offset_cnn=config.get('offset_cnn', False),
                change_cnn=config.get('change_cnn', False),
                gate=config.get('evidence_gate'), pairs=config['num_samples']-1)
            self.fusion = nn.Identity()
        elif config.get('dual_softmax'):
            from .local_matching import DualSoftmaxMatcher
            self.matcher = DualSoftmaxMatcher(64)
        else:
            self.matcher = LocalMatcher(64)
        if 'correspondence_agreement' not in config:
            self.fusion = nn.Conv2d(25+64,128,1)
            nn.init.zeros_(self.fusion.weight)
            nn.init.zeros_(self.fusion.bias)
        if config.get('geometric_pose'):
            from .geometric_head import GeometricReadout
            self.pose = GeometricReadout(1024, dict(config, motion_readout='parallel'))
        else:
            self.pose = nn.Linear(1024,6)
        self.fusion_mode = config.get('fusion_mode')
        if self.fusion_mode == 'learned':
            self.fusion_gain = nn.Parameter(torch.ones(()))
        del self.local_head, self.global_head
        self.use_patch_correlation = config.get('use_patch_correlation', True)
        if not self.use_patch_correlation:
            # Keep the deep-feature columns of both input convolutions. Cropping
            # after construction preserves the RNG sequence of the paired model.
            first = self.global_encoder[0]
            deep_channels = self.deep[-1].body[-1].num_features
            for conv in (first.skip, first.body[0]):
                conv.in_channels = deep_channels
                conv.weight = nn.Parameter(conv.weight[:, :deep_channels].detach().contiguous())

    def warm_start(self, state):
        state = state.copy()
        state['pose.weight'] = torch.cat([state.pop(k+'.weight') for k in ('local_head','global_head')],1)*.5
        state['pose.bias'] = (state.pop('local_head.bias')+state.pop('global_head.bias'))*.5
        if not isinstance(self.pose, nn.Linear):
            self.pose.initialize_from(state.pop('pose.weight'), state.pop('pose.bias'))
            state.update({'pose.'+k:v for k,v in self.pose.state_dict().items()})
        for prefix, module in [('fusion',self.fusion),('matcher',self.matcher)]:
            state.update({prefix+'.'+k:v for k,v in module.state_dict().items()})
        if not self.use_patch_correlation:
            for name in ('global_encoder.0.skip.weight', 'global_encoder.0.body.0.weight'):
                state[name] = state[name][:, :self.global_encoder[0].skip.in_channels]
        if self.fusion_mode == 'learned':
            state['fusion_gain'] = self.fusion_gain.detach()
        self.load_state_dict(state,strict=True)

    def scale_feature(self, local, feature):
        if self.fusion_mode == 'rms':
            # Normalize independently per frame pair. A floor keeps the zero
            # initialization stable and bounds gradients in the first updates.
            def rms(x):
                return x.float().square().mean((1,2,3), keepdim=True).clamp_min(1e-16).sqrt()
            target = 0.01 * rms(local).detach()
            return feature * (target / rms(feature).clamp_min(1e-8)).clamp_max(10.)
        if self.fusion_mode == 'learned':
            return feature * self.fusion_gain
        return feature

    def forward(self,frames,auxiliary=False):
        b,n = frames.shape[:2]
        maps = self.shallow(frames.flatten(0,1)).unflatten(0,(b,n))
        left,right = maps[:,:-1].flatten(0,1),maps[:,1:].flatten(0,1)
        local = self.local(torch.cat((left,right),1))
        feature,aux_loss = self.matcher(left,right,auxiliary)
        feature = F.interpolate(self.fusion(feature),size=local.shape[-2:],mode='bilinear',align_corners=False)
        local = local + self.scale_feature(local, feature)
        deep = self.deep(local)
        if self.use_patch_correlation:
            corr = F.interpolate(patch_correlation(left,right),size=deep.shape[-2:],mode='bilinear',align_corners=True)
            deep = torch.cat((deep,corr),1)
        glob = self.global_encoder(deep)
        local,glob,attention = self.attention(local,F.adaptive_avg_pool2d(glob,self.patch_size))
        pooled = [m.mean((-2,-1)).unflatten(0,(b,n-1)) for m in (local,glob)]
        motion = self.pose(torch.cat((self.local_lstm(pooled[0])[0],self.global_lstm(pooled[1])[0]),-1))
        embedding = torch.cat((local,glob),1).flatten(1).unflatten(0,(b,n-1))
        outputs = (motion[:,None],embedding,attention.unflatten(0,(b,n-1)))
        return (*outputs,aux_loss) if auxiliary else outputs
