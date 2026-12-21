"""Fixed-epoch sensitivity check, reusing validation predictions for identical weights."""
import json
import time
import pandas as pd
from moglo_fusion import BASES, RUNS
from score_moglo_supervision import evaluate, torch, interval, load_rows, write_json, OUT
from prepare import sha256

DEST = OUT.parent/'moglo_fusion'


def fixed():
    torch.set_num_threads(2)
    records=[]
    rows=load_rows(('val',))
    assert len(rows)==120
    for seed in range(3):
        for base in BASES:
            for epoch,name in [(4,base),(8,'P3_'+base)]:
                folder=RUNS/name/f'seed_{seed}'
                deadline=time.monotonic()+1800
                while not (folder/'audit.json').exists():
                    if time.monotonic()>deadline:
                        raise TimeoutError(folder)
                    time.sleep(10)
                audit=json.loads((folder/'audit.json').read_text())
                hist=json.loads((folder/'training/history.json').read_text())
                assert len(hist)==epoch
                digest=sha256(folder/'training/last.pt')
                if audit['best_sha256']!=digest:
                    evaluate(name,seed,gpu_pixels=True,epochs=epoch,fixed_last=True)
                    folder=folder/'fixed_last'
                for r in rows:
                    rec=json.loads((folder/'validation'/(r['id']+'.json')).read_text())
                    assert (rec['layout'],rec['seed'],rec['scan'])==(name,seed,r['id'])
                    records.append(dict(epoch=epoch,checkpoint=digest,selection=hist[-1]['val_selection_distance_mm'],
                                        window_mm=hist[-1]['val_distance_mm'],**rec))
    df=pd.DataFrame(records)
    df.to_csv(DEST/'fixed_per_scan.csv',index=False)
    results={}
    for metric in ('LPE','GPE','plane_dominant_normal_mm','normal_dominant_normal_mm','window_mm','selection'):
        wide=df.pivot(index=['subject','scan','seed'],columns='layout',values=metric)
        assert wide.isna().sum(axis=1).isin([0,4]).all()
        wide=wide.dropna()
        results[metric]=dict(means=wide.mean().to_dict())
        for base in BASES:
            d=wide['P3_'+base]-wide[base]
            results[metric][base]=dict(by_seed=d.groupby(level='seed').mean().to_dict(),
                                       **interval(d.groupby(level='subject').mean()))
    write_json(DEST/'fixed_summary.json',results)


if __name__=='__main__':
    fixed()
