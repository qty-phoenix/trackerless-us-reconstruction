"""Performance-first scan-context pilots for a frozen MoGLo encoder."""
import argparse
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial.transform import Rotation
from motion_context_cache import ROOT, FRAMES, CKPT, rows
from score_moglo_supervision import compare, image_edges, HERE, write_json
from prepare import BASIS, sha256

SCALE=np.array([.25,.18,.27,.001,.001,.001])
CENTER=np.r_[compare.CENTER_MM,0.]
OUT=HERE/'results/motion_context'


def vectors(t):
    return np.column_stack([t[:,:3,3],Rotation.from_matrix(t[:,:3,:3]).as_rotvec()])


def matrices(x):
    out=np.broadcast_to(np.eye(4),(len(x),4,4)).copy()
    out[:,:3,:3]=Rotation.from_rotvec(x[:,3:]).as_matrix()
    out[:,:3,3]=x[:,:3]
    return out


def load(split,labels=True):
    data=[]
    for row in rows(split):
        name=row['id']+'.npy'
        with np.load(ROOT/'cache'/(row['id']+'.npz')) as f:
            x=f['motion'].astype(float)
            x[:,:3]+=Rotation.from_rotvec(x[:,3:]).apply(CENTER)-CENTER
            cues=f['cue']
            latent=f['context']
        # Labels are used only for training or offline scoring.
        y=vectors(image_edges(np.load(FRAMES/'tforms'/name).astype(float))) if labels else None
        assert len(x)==len(cues)==len(latent)
        data.append((row,x,y,cues,latent))
    return data


def smooth(x,k):
    z=x.transpose(1,2)
    return F.avg_pool1d(F.pad(z,(k//2,k//2),mode='replicate'),k,1).transpose(1,2)


class Context(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.match=nn.Linear(80,32)
        self.change=nn.Linear(80,32)
        if kind in ('latent','wide'):
            self.latent=nn.Sequential(nn.Dropout(.25),nn.Linear(1024,48))
        self.stem=nn.Linear(6*4+64+(48 if kind in ('latent','wide') else 0),96)
        self.blocks=nn.ModuleList(nn.Sequential(
            nn.GroupNorm(8,96),nn.SiLU(),nn.Conv1d(96,96,5,padding=2*d,dilation=d),
            nn.SiLU(),nn.Dropout(.1),nn.Conv1d(96,96,1)) for d in [1,2,4,8,1])
        self.end=nn.Conv1d(96,6,1)
        nn.init.zeros_(self.end.weight)
        nn.init.zeros_(self.end.bias)

    def forward(self,z):
        base=z[...,:6]
        parts=[base,smooth(base,3),smooth(base,9),smooth(base,25),
               self.match(z[...,6:86]),self.change(z[...,86:166])]
        if self.kind in ('latent','wide'):
            parts.append(self.latent(z[...,166:]))
        x=self.stem(torch.cat(parts,-1)).transpose(1,2)
        for layer in self.blocks:
            x=x+layer(x)
        return self.end(x).transpose(1,2)


def pack(data,kind,stats=None):
    lengths=np.array([len(row[1]) for row in data])
    inputs=np.concatenate([np.column_stack([x/SCALE,c,h if kind in ('latent','wide') else c[:,:0]]).astype('float32')
                           for _,x,y,c,h in data])
    inputs=torch.from_numpy(inputs).cuda()
    if stats is None:
        sd,mu=torch.std_mean(inputs,dim=0)
        mu[:6]=0
        sd[:6]=1
        stats=(mu,sd.clamp_min(1e-5))
    inputs.sub_(stats[0]).div_(stats[1]).clamp_(-10,10)
    target=None
    if stats is not None and data[0][2] is not None:
        target=torch.tensor(np.concatenate([v[2] for v in data])/SCALE,dtype=torch.float32,device='cuda')
    return inputs,target,lengths,stats


def chain(edges):
    # Parallel prefix products of centered image transforms.
    t=edges.copy()
    k=1
    while k<len(t):
        t[k:]=t[:-k]@t[k:]
        k*=2
    return t


def proxy(data,outputs):
    pts=np.array([[x,y,0,1] for x in np.linspace(-73.29,73.29,7) for y in np.linspace(-52.92,52.92,5)]).T
    metrics=[]
    for (_,x,y,_,_),p in zip(data,outputs):
        a,b=matrices(p),matrices(y)
        def dist(v):
            return np.linalg.norm(v[:,:3]@pts,axis=1).mean()
        metrics.append([dist(a-b),dist(chain(a)-chain(b))])
    return np.mean(metrics,axis=0)


@torch.inference_mode()
def infer(model,packed):
    inputs,_,lengths,_=packed
    model.eval()
    out=[]
    for scan in inputs.split(lengths.tolist()):
        delta=model(scan[None])[0]
        out.append(delta)
    return out


def combine(data,delta,low,high=1.):
    predictions=[]
    for row,d in zip(data,delta):
        avg=smooth(d[None],25)[0]
        avg=avg+(d-avg).mean(0,keepdim=True)
        corrections=(d-avg)*high+avg*low
        predictions.append(row[1]+corrections.cpu().numpy()*SCALE)
    return predictions


def train(train_data,val,kind,steps):
    torch.manual_seed(0)
    x,y,lengths,stats=pack(train_data,kind)
    test=pack(val,kind,stats)
    model=Context(kind).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    crop=192 if kind in ("wide","long","local") else 96
    starts=torch.tensor(np.cumsum(lengths)-lengths,device='cuda')
    sizes=torch.tensor(lengths,device='cuda')
    assert min(lengths)>=crop
    scale=x.new_tensor(SCALE)*x.new_tensor([1,1,1,31,42,53])/.1
    best=float('inf')
    for step in range(1,steps+1):
        model.train()
        ids=torch.randint(len(lengths),(48,),device='cuda')
        start=starts[ids]+(torch.rand_like(ids,dtype=torch.float)*(sizes[ids]-crop+1)).long()
        ix=start[:,None]+torch.arange(crop,device='cuda')
        z=x[ix]
        error=(model(z)+z[...,:6]-y[ix])*scale
        def loss(e):
            return torch.sqrt(.01+e.square().sum(-1)).mean()
        coarse=loss(error.reshape(48,-1,8,6).mean(2))
        if kind in ('wide','long'):
            drift=loss(error.reshape(48,-1,48,6).mean(2))
            objective=loss(error)+.65*coarse+.7*drift+.35*loss(error.mean(1))
        elif kind=='local':
            objective=loss(error)+.15*coarse
        else:
            objective=loss(error)+.45*coarse+.25*loss(error.mean(1))
        opt.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        sched.step()
        if step in [100,300,700,1400,2500,3600,steps]:
            delta=infer(model,test)
            for low in ([.85,1.] if crop==192 else [0.,.5,1.]):
                metrics=proxy(val,combine(val,delta,low))
                print(kind,step,low,metrics,flush=True)
                score=metrics[0]+.003*metrics[1]
                if score<best:
                    best=score
                    torch.save(dict(model=model.state_dict(),stats=stats,kind=kind,step=step,low=low,
                                    proxy=metrics.tolist()),ROOT/(kind+'.pt'))
    return best


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=True
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=1400)
    parser.add_argument('--kinds',nargs='+',default=['pair','latent'])
    args=parser.parse_args()
    val=load('val')
    print('base',proxy(val,[r[1] for r in val]),flush=True)
    deadline=time.monotonic()+900
    while not all((ROOT/'cache'/(r['id']+'.npz')).exists() for r in rows('train')):
        if time.monotonic()>deadline: raise TimeoutError()
        time.sleep(5)
    data=load('train')
    print('training',len(data),min(len(r[1]) for r in data),flush=True)
    for kind in args.kinds:
        train(data,val,kind,args.steps)
