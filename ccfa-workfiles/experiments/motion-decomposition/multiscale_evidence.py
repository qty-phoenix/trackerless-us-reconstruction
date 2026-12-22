"""Image-only motion and compensation evidence at three temporal baselines."""
import argparse
import numpy as np
import torch
from torch.nn import functional as F
from motion_context_cache import ROOT, FRAMES, rows

CACHE=ROOT/'evidence_v1'


def pair_features(left,right):
    x=(left+right)*.5
    dt=right-left
    k=x.new_tensor([[1.,0.,-1.],[2.,0.,-2.],[1.,0.,-1.]])/-8.
    gx,gy=F.conv2d(x,torch.stack([k,k.T])[:,None],padding=1).chunk(2,1)
    def mean(z):
        return F.avg_pool2d(z,11,1,5,count_include_pad=False)
    xx,yy,xy,xt,yt,tt,mu,ss=mean(torch.cat([gx*gx,gy*gy,gx*gy,gx*dt,gy*dt,dt*dt,x,x*x],1)).chunk(8,1)
    xx=xx+2e-5
    yy=yy+2e-5
    det=xx*yy-xy.square()
    u=((xy*yt-yy*xt)/det).clamp(-2,2)
    v=((xy*xt-xx*yt)/det).clamp(-2,2)
    # Partition the frame-difference energy into its projection onto the
    # gradient subspace and the residual. Downweight untextured locations.
    matched=(-(u*xt+v*yt)).clamp_min(0)
    residual=(tt-matched).clamp_min(0)
    fraction=matched/(tt+1e-5)
    contrast=(ss-mu.square()).clamp_min(0)
    strength=(contrast/(contrast+.001))
    def grid(z):
        return F.adaptive_avg_pool2d(z,(4,5)).flatten(1)
    return grid(torch.cat([strength*u,strength*v,matched.sqrt(),fraction,
                           residual.sqrt(),(residual/(contrast+.001)).sqrt(),strength*(1-fraction),strength],1))


@torch.inference_mode()
def multiscale(frames):
    start=torch.arange(len(frames)-1,device=frames.device)
    outputs=[]
    for lag in (1,3,7):
        a=(start-lag//2).clamp(0,len(frames)-lag-1)
        outputs.append(torch.cat([pair_features(frames[j],frames[j+lag]) for j in a.split(96)]))
    return torch.stack(outputs,1).reshape(len(start),3,2,80).transpose(1,2).reshape(len(start),480)


def extract(split):
    torch.set_num_threads(2)
    for i,row in enumerate(rows(split)):
        path=CACHE/(row['id']+'.npy')
        if path.exists(): continue
        path.parent.mkdir(parents=True,exist_ok=True)
        x=torch.from_numpy(np.load(FRAMES/'frames'/(row['id']+'.npy'))).cuda().float()[:,None]/255
        result=multiscale(x).cpu().numpy()
        assert np.isfinite(result).all()
        tmp=path.with_suffix('.tmp.npy')
        np.save(tmp,result)
        tmp.replace(path)
        if i%160==0: print(split,i,flush=True)


if __name__=='__main__':
    for split in ('val','train'):
        extract(split)
