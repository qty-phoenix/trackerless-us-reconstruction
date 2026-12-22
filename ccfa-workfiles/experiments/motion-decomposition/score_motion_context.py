"""Full-grid re-evaluation on validation. All inference uses only image-derived inputs."""
import argparse
import h5py
import pandas as pd
from motion_context import (ROOT, OUT, CKPT, combine, load, infer, pack, Context, matrices,
                            chain, compare, image_edges, torch, np, sha256, write_json, CENTER)
from score_moglo_supervision import DATA, interval
from native_pixel_gpu import native_pixels


def evaluate(data, outputs):
    records=[]
    for (row,*_),p in zip(data,outputs):
        with h5py.File(DATA/row['tforms_path']) as file:
            target=image_edges(file['tforms'][:].astype(np.float64))
        edge=matrices(p)
        def distance(diff):
            diff[:,:3,3]-=diff[:,:3,:3]@CENTER
            return native_pixels(diff)
        local=distance(edge-target)
        glob=distance(chain(edge)-chain(target))
        pixels=tuple(native_pixels(m) for m in compare.geometry_terms(edge,target))
        metrics=compare.measures(edge,target,pixels=pixels)
        for name,mask in compare.motion_groups(target).items():
            if mask.sum()>=5:
                metrics[name+'_normal_mm']=float(pixels[1][mask].mean())
        records.append(dict(subject=row['subject'],scan=row['id'],LPE=local.mean(),
                            GPE=glob.mean(),end_GPE=glob[-1],**metrics))
    return pd.DataFrame(records).set_index(['subject','scan'])


def predict(data,name):
    saved=torch.load(ROOT/(name+'.pt'),map_location='cuda',weights_only=False)
    model=Context(saved['kind']).cuda()
    model.load_state_dict(saved['model'])
    delta=infer(model,pack(data,saved['kind'],saved['stats']))
    return combine(data,delta,saved['low']),dict(name=name,step=saved['step'],low=saved['low'],
        parameters=sum(v.numel() for v in model.parameters()),sha256=sha256(ROOT/(name+'.pt')))


def main(names,split="val"):
    out=OUT if split=="val" else OUT/split
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=True)
    data=load(split,labels=False)
    results={}
    base=evaluate(data,[r[1] for r in data])
    assert len(base)==(72 if split=="external_val" else 120) and base.index.is_unique
    results['C2']=base
    audit={'C2':dict(seed=0,sha256=sha256(CKPT))}
    print('C2',base[['LPE','GPE']].mean().to_dict(),flush=True)
    for name in names:
        output,audit[name]=predict(data,name)
        results[name]=evaluate(data,output)
        print(name,results[name][['LPE','GPE']].mean().to_dict(),flush=True)
    summary={}
    for key in ('LPE','GPE','end_GPE','plane_pixel_mm','normal_pixel_mm','plane_dominant_normal_mm',
                'normal_dominant_normal_mm','mixed_motion_normal_mm','tilt_deg'):
        wide=pd.DataFrame({g:t[key] for g,t in results.items()})
        assert wide.isna().sum(axis=1).isin([0,len(results)]).all()
        wide=wide.dropna()
        assert np.isfinite(wide.to_numpy()).all()
        summary[key]=dict(means=wide.mean().to_dict(),scans=len(wide))
        for name in names:
            d=wide[name]-wide['C2']
            summary[key][name]=dict(**interval(d.groupby(level='subject').mean()),
                                    wins=int((d<0).sum()),by_subject=d.groupby(level='subject').mean().to_dict())
    pd.concat(results,names=['model']).to_csv(out/'per_scan.csv')
    write_json(out/'summary.json',summary)
    write_json(out/'models.json',audit)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    main(p.parse_args().names)
