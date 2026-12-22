"""Screen on validation; freeze one recipe before checking other splits."""
import json
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import uniform_filter1d
from motion_context import ROOT, OUT, pack, infer, combine, load, write_json, sha256
from motion_candidates import DEST, NAMES, build, enriched
from score_motion_context import predict, evaluate
from multiscale_evidence import extract

BLENDS={'mean':('wide','evidence','balance'),
        'frequency':('wide','evidence','balance','local')}
METRICS=['LPE','GPE','end_GPE','plane_pixel_mm','normal_pixel_mm','tilt_deg',
         'plane_dominant_normal_mm','normal_dominant_normal_mm','mixed_motion_normal_mm']


def individual(data,name):
    if name not in NAMES:
        return predict([(r,x,y,c[:,:160],h) for r,x,y,c,h in data],name)[0]
    ckpt=torch.load(ROOT/(name+'.pt'),map_location='cuda',weights_only=False)
    assert ckpt['kind']==name
    model=build(name).cuda()
    model.load_state_dict(ckpt['model'])
    if name=='bands':
        data=[(r,x,y,c[:,:160],h) for r,x,y,c,h in data]
    elif data[0][3].shape[-1]!=640:
        data=enriched(data)
    corrections=infer(model,pack(data,'wide',ckpt['stats']))
    return combine(data,corrections,ckpt['low'])


def forecast(data,name,memo):
    if name not in memo:
        if name not in BLENDS:
            memo[name]=individual(data,name)
        else:
            members=[forecast(data,v,memo) for v in BLENDS[name]]
            def mix(series):
                if name=='mean':
                    return np.mean(series,axis=0)
                slow=(series[0]+series[1])*.5
                fast=(series[2]+series[3])*.5
                return fast+uniform_filter1d(slow-fast,25,axis=0,mode='nearest')
            memo[name]=[mix(series) for series in zip(*members)]
    return memo[name]


def score(split,names):
    folder=DEST/split
    folder.mkdir(exist_ok=True,parents=True)
    if split!='val' and names!=['bands']:
        extract(split)
    data=load(split,labels=False)
    old=pd.read_csv((OUT if split=='val' else OUT/split)/'per_scan.csv',dtype={'subject':str})
    results={'wide':old[old.model=='wide'].drop(columns='model').set_index(['subject','scan'])}
    assert len(results['wide'])==len(data)
    memo={}
    for name in names:
        results[name]=evaluate(data,forecast(data,name,memo))
        print(split,name,results[name][['LPE','GPE','tilt_deg']].mean().to_dict(),flush=True)
    pd.concat(results,names=['model']).to_csv(folder/'per_scan.csv')
    summary={}
    for k in METRICS:
        frame=pd.DataFrame({n:v[k] for n,v in results.items()})
        assert frame.isna().sum(axis=1).isin([0,len(results)]).all()
        frame=frame.dropna()
        assert np.isfinite(frame.values).all()
        summary[k]=dict(means=frame.mean().to_dict(),scans=len(frame))
        for name in names:
            d=frame[name]-frame.wide
            summary[k][name]=dict(wins=int((d<0).sum()),subjects=d.groupby(level=0).mean().to_dict())
    write_json(folder/'summary.json',summary)
    return summary


def main():
    torch.set_num_threads(2)
    names=[*NAMES,*BLENDS]
    summary=score('val',names)
    def key(n):
        return summary['LPE']['means'][n]+.003*summary['GPE']['means'][n]
    best=min(names,key=key)
    selected=dict(name=best,seed=0,metric='LPE + 0.003 GPE',
                  scores={n:key(n) for n in ['wide',*names]},
                  weights={n:sha256(ROOT/(n+'.pt')) for n in BLENDS.get(best,[best])})
    lock=DEST/'selected.json'
    if lock.exists() and json.loads(lock.read_text())!=selected:
        raise RuntimeError('Selection already locked')
    write_json(lock,selected)
    print('selected',selected,flush=True)
    if key(best)<key('wide'):
        for split in ['internal_test','external_val']:
            score(split,[best])


if __name__=='__main__':
    main()
