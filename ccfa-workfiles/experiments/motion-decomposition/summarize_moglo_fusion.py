"""Aggregate matched fusion experiments, including the gate by treatment interaction."""
import argparse
import numpy as np
import pandas as pd
from diagnose_moglo_fusion import BASES, STAGES, GROUPS, DEST, RUNS
from moglo_supervision import options
from summarize_moglo_supervision import METRICS, HERE, read, load_rows, interval, write_json

REPORT = HERE/'FUSION_STRENGTH.md'
PRIMARY = ('LPE','GPE','plane_dominant_normal_mm')


def collect(partial):
    rows = load_rows(('val',))
    assert len(rows)==len({r['id'] for r in rows})==120
    audits,records,features,groups = [],[],[],[]
    for g in GROUPS:
        if not all((DEST/g/f'diagnostic_{s}.json').exists() and
                   all((RUNS/g/f'seed_{s}'/'validation'/(r['id']+'.json')).exists() for r in rows)
                   for s in range(3)):
            if partial:
                continue
            raise RuntimeError('Incomplete '+g)
        groups.append(g)
        stage,_,base = g.rpartition('_')
        for seed in range(3):
            folder = RUNS/g/f'seed_{seed}'
            ref = read(RUNS/'C2'/f'seed_{seed}'/'audit.json')
            audit = read(folder/'audit.json')
            assert audit['initial_sha256']==ref['initial_sha256']
            assert audit.get('first_four_sha256',audit['sample_order_sha256'])==ref['sample_order_sha256']
            assert audit['parameters']==ref['parameters']+int(stage=='P2')
            if stage=='P3':
                paired = read(RUNS/'P3_C2'/f'seed_{seed}'/'audit.json')
                assert paired['sample_order_sha256']==audit['sample_order_sha256']
                assert read(folder/'training/history.json')[:4]==read(RUNS/base/f'seed_{seed}/training/history.json')
            cfg = read(folder/'training/config.json')
            expected = dict(options(base),**STAGES.get(stage,{}))
            assert all(cfg[k]==v for k,v in expected.items())
            assert cfg.get('evidence_gate')==expected.get('evidence_gate')
            assert cfg['epochs']==expected.get('epochs',4)
            diag = read(DEST/g/f'diagnostic_{seed}.json')
            assert diag['checkpoint']==audit['best_sha256']
            audits.append(dict(group=g,seed=seed,lrs=diag['lrs'],**audit))
            features.append(dict(group=g,seed=seed,epoch=audit['selected_epoch'],gain=diag.get('gain'),
                strength=diag['feature_local']['mean'],gate_shift=diag['point_shift_mm']['mean']))
            for r in rows:
                item = read(folder/'validation'/(r['id']+'.json'))
                assert (item['layout'],item['seed'],item['subject'],item['scan'])==(g,seed,r['subject'],r['id'])
                records.append(item)
    assert groups[:2]==list(BASES)
    df = pd.DataFrame(records)
    feat = pd.DataFrame(features)
    df.to_csv(DEST/'per_scan.csv',index=False)
    feat.to_csv(DEST/'features.csv',index=False)
    write_json(DEST/'audits.json',audits)
    return groups,df,feat


def summarize(partial=False):
    groups,df,feat=collect(partial)
    contrasts = {'G1−C2':{'G1':1,'C2':-1}}
    for stage in STAGES:
        c,g = [stage+'_'+base for base in BASES]
        for name,base in zip((c,g),BASES):
            if name in groups:
                contrasts[name+'−'+base]={name:1,base:-1}
        if g in groups and c in groups:
            contrasts[stage+' 门控']={g:1,c:-1}
            contrasts[stage+' 交互']={g:1,c:-1,'G1':-1,'C2':1}
    stats={}
    for metric in METRICS:
        wide=df.pivot(index=['subject','scan','seed'],columns='layout',values=metric)
        assert wide.isna().sum(axis=1).isin([0,len(groups)]).all()
        wide=wide.dropna()
        assert np.isfinite(wide.values).all() and len(wide)==3*wide.index.get_level_values('scan').nunique()
        if 'dominant' not in metric and 'mixed' not in metric:
            assert len(wide)==360
        stats[metric]=dict(means=wide.mean().to_dict(),scans=len(wide)//3)
        for name,terms in contrasts.items():
            d=sum(wide[g]*weight for g,weight in terms.items())
            stats[metric][name]=dict(by_seed=d.groupby(level='seed').mean().to_dict(),
                                     **interval(d.groupby(level='subject').mean()))
    write_json(DEST/'summary.json',stats)
    lines=['## 配对结果','',
           '误差按扫描等权，单位为 mm。末列是每个种子在 120 条扫描中央各取一个五帧窗口，测得融合分支与主干局部特征的 L2 范数比，再对种子取均值。','',
           '| 组别 | LPE | GPE | 面内主导 · 面外 | 面外主导 · 面外 | 终点 GPE | 选模轮次 0/1/2 | 分支强度 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        f=feat[feat.group==g]
        vals=[stats[k]['means'][g] for k in (*PRIMARY,'normal_dominant_normal_mm','end_GPE')]
        lines.append('| '+g+' | '+' | '.join(f'{v:.6f}' for v in vals)+' | '+
                     '/'.join(map(str,f.epoch)) + f' | {100*f.strength.mean():.4f}% |')
    lines+=['','## 分项比较','',
            '先在同种子同扫描上求差，再按受试者等权。负值表示误差下降。区间为 5 名受试者配对重采样 4,000 次的 95% 百分位区间，未做多重比较校正。逐种子差值按扫描等权。门控行代表当前阶段 G1 减 C2，交互行为这个差值减去原始 G1 与 C2 的差值。','']
    for metric in PRIMARY:
        lines+=['| 对照 | '+METRICS[metric]+' 差值 [95% 区间] | 种子 0 / 1 / 2 | 改善人数 |','|---|---:|---:|---:|']
        for name in contrasts:
            d=stats[metric][name]
            seeds=' / '.join(f'{v:+.6f}' for v in d['by_seed'].values())
            lo,hi=d['ci95']
            lines.append(f"| {name} | {d['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}] | {seeds} | {d['negative']}/{d['n']} |")
        lines.append('')
    text=REPORT.read_text()
    start,end='<!-- fusion-results -->','<!-- end-fusion-results -->'
    REPORT.write_text(text.split(start)[0]+start+'\n\n'+'\n'.join(lines)+'\n'+end+text.split(end)[1])
    print('\n'.join(lines[:6+len(groups)]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    summarize(p.parse_args().partial)
