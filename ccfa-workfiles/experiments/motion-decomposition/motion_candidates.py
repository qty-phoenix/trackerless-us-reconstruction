"""Seed-0 alternatives using the same sampled 192-edge windows as wide."""
import argparse
import time
import torch
from torch import nn
import numpy as np
from motion_context import (ROOT, OUT, Context, SCALE, load, pack, combine, infer, proxy,
                            smooth, write_json)
from multiscale_evidence import CACHE
from motion_context_cache import rows

DEST=OUT.parent/'motion_candidates'
NAMES=('bands','evidence','spatial','balance')
STEPS=4400


def enriched(data):
    return [(r,x,y,np.column_stack([c,np.load(CACHE/(r['id']+'.npy'))]),h) for r,x,y,c,h in data]


class Bands(nn.Module):
    """Separate short-term fluctuations from a low-frequency trajectory update."""
    def __init__(self):
        super().__init__()
        self.match=nn.Linear(80,32)
        self.change=nn.Linear(80,32)
        self.latent=nn.Sequential(nn.Dropout(.25),nn.Linear(1024,48))
        self.stem=nn.Linear(136,96)
        self.layers=nn.ModuleList(nn.Sequential(
            nn.GroupNorm(8,96),nn.SiLU(),nn.Conv1d(96,96,5,padding=2*d,dilation=d),
            nn.SiLU(),nn.Dropout(.1),nn.Conv1d(96,96,1)) for d in (1,2,4,8,16))
        self.fast=nn.Linear(96,6)
        self.slow=nn.Linear(96,6)
        for layer in [self.fast,self.slow]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,z):
        base=z[...,:6]
        parts=[base,smooth(base,3),smooth(base,9),smooth(base,25),
               self.match(z[...,6:86]),self.change(z[...,86:166]),self.latent(z[...,166:])]
        x=self.stem(torch.cat(parts,-1)).transpose(1,2)
        for i,block in enumerate(self.layers):
            x=x+block(x)
            if i==2:
                quick=self.fast(x.transpose(1,2))
        slow=self.slow(x.transpose(1,2))
        return quick-smooth(quick,9)+smooth(slow,9)


class Multi(Context):
    def __init__(self,spatial):
        super().__init__('wide')
        self.spatial=spatial
        if spatial:
            def encoder():
                return nn.Sequential(nn.Conv1d(16,24,1),nn.SiLU(),nn.Conv1d(24,12,1),
                                     nn.Flatten(),nn.Linear(240,32))
            self.match=encoder()
            self.change=encoder()
        else:
            self.match=nn.Linear(320,32)
            self.change=nn.Linear(320,32)

    def forward(self,z):
        b,t,_=z.shape
        base=z[...,:6]
        match=torch.cat([z[...,6:86],z[...,166:406]],-1)
        change=torch.cat([z[...,86:166],z[...,406:646]],-1)
        def branch(block,x):
            if self.spatial:
                return block(x.reshape(b*t,16,20)).reshape(b,t,32)
            return block(x)
        parts=[base,smooth(base,3),smooth(base,9),smooth(base,25),
               branch(self.match,match),branch(self.change,change),self.latent(z[...,646:])]
        x=self.stem(torch.cat(parts,-1)).transpose(1,2)
        for layer in self.blocks:
            x=x+layer(x)
        return self.end(x).transpose(1,2)


def build(name):
    if name=='bands':
        return Bands()
    if name in ('spatial','evidence','balance'):
        return Multi(name=='spatial')
    raise ValueError(name)


def train(train_data,val,name):
    torch.manual_seed(0)
    x,y,lengths,stats=pack(train_data,'wide')
    test=pack(val,'wide',stats)
    model=build(name).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0001)
    crop=192
    starts=torch.tensor(np.cumsum(lengths)-lengths,device='cuda')
    sizes=torch.tensor(lengths,device='cuda')
    scale=x.new_tensor(SCALE)*x.new_tensor([1,1,1,31,42,53])/.1
    def loss(e):
        return torch.sqrt(.01+e.square().sum(-1)).mean()
    best=float('inf')
    history=[]
    for step in range(1,STEPS+1):
        model.train()
        ids=torch.randint(len(lengths),(48,),device='cuda')
        start=starts[ids]+(torch.rand_like(ids,dtype=torch.float)*(sizes[ids]-crop+1)).long()
        ix=start[:,None]+torch.arange(crop,device='cuda')
        z=x[ix]
        error=(model(z)+z[...,:6]-y[ix])*scale
        coarse=loss(error.reshape(48,-1,8,6).mean(2))
        drift=loss(error.reshape(48,-1,48,6).mean(2))
        if name=='balance':
            # Equal leverage for angular errors and less pressure to smooth
            # individual edges when optimizing the trajectory.
            objective=loss(error)+.55*loss(error[...,3:5])+.25*coarse+.2*drift+.15*loss(error.mean(1))
        else:
            objective=loss(error)+.65*coarse+.7*drift+.35*loss(error.mean(1))
        opt.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        sched.step()
        if step in [700,1400,2500,3600,STEPS]:
            delta=infer(model,test)
            for low in [1.,.85]:
                vals=proxy(val,combine(val,delta,low))
                score=float(vals[0]+.003*vals[1])
                record=dict(step=step,low=low,proxy=vals.tolist(),score=score)
                history.append(record)
                print(name,record,flush=True)
                if score<best:
                    best=score
                    torch.save(dict(model=model.state_dict(),stats=stats,kind=name,**record),ROOT/(name+'.pt'))
            write_json(DEST/(name+'.json'),dict(seed=0,history=history))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='+',choices=NAMES)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=True
    DEST.mkdir(parents=True,exist_ok=True)
    multi=False
    data,val=load('train'),load('val')
    for name in args.names:
        if name!='bands' and not multi:
            deadline=time.monotonic()+600
            for row in rows('train')+rows('val'):
                while not (CACHE/(row['id']+'.npy')).exists():
                    if time.monotonic()>deadline: raise TimeoutError(row['id'])
                    time.sleep(2)
            data,val=enriched(data),enriched(val)
            multi=True
        if name=='bands' and multi:
            raise ValueError('Run bands first')
        train(data,val,name)
