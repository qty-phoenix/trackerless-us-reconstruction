"""Frozen five-frame MoGLo features and dense differential correspondence evidence."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from moglo_supervision import RUNS
from score_moglo_supervision import DATA, Predictor, _window_starts

ROOT = RUNS.parent/'motion_context'
FRAMES = DATA/'preprocessed/two_frame_cnn_fairbench_120x160'
CKPT = RUNS/'C2/seed_0/training/best.pt'


def rows(split):
    return [json.loads(line) for line in (DATA/f'preprocessed/fairbench_v1/{split}.jsonl').read_text().splitlines()]


def evidence(x):
    # Linearized brightness constraint on overlapping 9x9 patches, using
    # midpoint gradients. Branch 2 measures the remaining intensity change.
    mid=(x[1:]+x[:-1])*.5
    dt=x[1:]-x[:-1]
    k=x.new_tensor([[1.,0.,-1.],[2.,0.,-2.],[1.,0.,-1.]])/-8.
    gx,gy=F.conv2d(mid,torch.stack([k,k.T])[:,None],padding=1).chunk(2,1)
    xx,yy,xy,xt,yt=F.avg_pool2d(torch.cat((gx*gx,gy*gy,gx*gy,gx*dt,gy*dt),1),9,1,4).chunk(5,1)
    xx=xx+1e-4
    yy=yy+1e-4
    det=xx*yy-xy.square()
    u=((xy*yt-yy*xt)/det).clamp(-2,2)
    v=((xy*xt-xx*yt)/det).clamp(-2,2)
    err=dt+gx*u+gy*v
    cues=torch.cat([u,v,u.abs(),v.abs(),dt.abs(),err.abs(),err.square(),gx.abs()+gy.abs()],1)
    return F.adaptive_avg_pool2d(cues,(4,5)).flatten(1)


@torch.inference_mode()
def encode(pred,frames):
    if len(frames)<5 or frames.shape[1:]!=(1,120,160):
        raise ValueError("Expected at least five 120x160 grayscale frames")
    model=pred.model.eval()
    features=[]
    scale=torch.tensor(pred.config['motion_scale'],device='cuda')
    starts=_window_starts(len(frames),5,4)
    idx=torch.tensor(starts,device='cuda')[:,None]+torch.arange(5,device='cuda')
    hook=model.pose.register_forward_pre_hook(lambda module,args:features.append(args[0].float()))
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y=torch.cat([model(batch)[0] for batch in frames[idx].split(16)])
    finally:
        hook.remove()
    take=torch.arange(len(frames)-1,device='cuda')
    take[take>=4*(len(starts)-1)]+=4*(len(starts)-1)-starts[-1]
    cue=torch.cat([evidence(frames[j:j+97]) for j in range(0,len(frames)-1,96)])
    return dict(motion=(y.float().mean(1)*scale).flatten(0,1)[take].cpu().numpy(),
                context=torch.cat(features).flatten(0,1)[take].half().cpu().numpy(),cue=cue.cpu().numpy())


@torch.inference_mode()
def extract(splits=('val','train')):
    torch.set_num_threads(2)
    pred=Predictor(CKPT,device='cuda',method='moglo_net')
    for split in splits:
        items=rows(split)
        # Interleave subjects for quick pilot fits.
        items=sorted(items,key=lambda r:(r['scan'],r['subject']))
        for i,row in enumerate(items):
            dst=ROOT/'cache'/(row['id']+'.npz')
            if dst.exists():
                continue
            dst.parent.mkdir(exist_ok=True,parents=True)
            frames=torch.from_numpy(np.load(FRAMES/'frames'/(row['id']+'.npy'))).cuda().float()[:,None]/255
            tmp=dst.with_suffix('.tmp.npz')
            np.savez(tmp,**encode(pred,frames))
            tmp.replace(dst)
            if i%40==0: print(split,i,row['id'],flush=True)


if __name__=='__main__':
    extract()
