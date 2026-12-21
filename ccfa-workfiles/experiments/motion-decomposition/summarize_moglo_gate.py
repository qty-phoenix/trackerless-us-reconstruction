"""Pair complete three-seed gate runs with the same C2 checkpoints."""
import numpy as np
import pandas as pd
from moglo_supervision import GATES, options
from summarize_moglo_supervision import METRICS, read, OUT, RUNS, HERE, load_rows, interval, write_json

DEST = OUT.parent/'moglo_gate'
REPORT = HERE/'ADAPTIVE_FUSION.md'


def collect():
    rows = load_rows(('val',))
    assert len(rows) == len({r['id'] for r in rows}) == 120
    records, audits, groups = [], [], []
    for group in ['C2', *GATES]:
        if not all((RUNS/group/f'seed_{seed}'/'validation'/(row['id']+'.json')).exists()
                   for seed in range(3) for row in rows):
            continue
        groups.append(group)
        for seed in range(3):
            folder = RUNS/group/f'seed_{seed}'
            ref = read(RUNS/'C2'/f'seed_{seed}'/'audit.json')
            audit = read(folder/'audit.json')
            for key in ['initial_sha256','sample_order_sha256','parameters']:
                assert ref[key] == audit[key], (key, group,seed)
            config = read(folder/'training/config.json')
            assert all(config[k]==v for k,v in options(group).items())
            audits.append(dict(method=group,seed=seed,**audit))
            for row in rows:
                item = read(folder/'validation'/(row['id']+'.json'))
                assert (item['layout'],item['seed'],item['subject'],item['scan']) == (
                    group,seed,row['subject'],row['id'])
                records.append(item)
    assert groups[0]=='C2'
    DEST.mkdir(exist_ok=True,parents=True)
    df = pd.DataFrame(records)
    df.to_csv(DEST/'per_scan.csv',index=False)
    write_json(DEST/'audits.json',audits)
    return df,groups


def summarize():
    df,groups = collect()
    pairs = [(g,'C2') for g in groups[1:]] + [('G1',g) for g in groups if g in ('G2','G3','G4','G5')]
    stats = {}
    lines = ['## 三种子整扫描结果','',
             '仅汇总全部三种子均完成的组。按扫描等权，除角度外均为 mm，越低越好。','',
             '| 指标 | 扫描数 | '+' | '.join(groups)+' |','|---|'+'---:|'*(len(groups)+1)]
    for key,label in METRICS.items():
        wide = df.pivot(index=['subject','scan','seed'],columns='layout',values=key)
        assert wide.isna().sum(axis=1).isin([0,len(groups)]).all()
        wide = wide.dropna()
        assert np.isfinite(wide.values).all() and len(wide)==3*wide.index.get_level_values('scan').nunique()
        if 'dominant' not in key and 'mixed' not in key:
            assert len(wide)==360
        lines.append(f'| {label} | {len(wide)//3} | '+' | '.join(f'{wide[m].mean():.6f}' for m in groups)+' |')
        stats[key] = dict(means=wide.mean().to_dict())
        for a,b in pairs:
            delta = wide[a]-wide[b]
            stats[key][a+'-'+b] = dict(by_seed=delta.groupby(level='seed').mean().to_dict(),
                                        **interval(delta.groupby(level='subject').mean()))
    write_json(DEST/'summary.json',stats)
    lines += ['', '## 配对差值', '',
              '先对同一扫描和种子求差，再按人等权汇总。负值代表误差下降。方括号为 5 人配对重采样 4,000 次的 95% 百分位区间。逐种子差值按扫描等权，按 0、1、2 排列。','']
    for key in ('LPE','GPE','plane_dominant_normal_mm'):
        lines += ['| 比较 | '+METRICS[key]+' 差值 [95% 区间] | 逐种子差值 | 改善人数 |','|---|---:|---:|---:|']
        for a,b in pairs:
            d = stats[key][a+'-'+b]
            seeds = ' / '.join(f'{v:+.6f}' for v in d['by_seed'].values())
            lo,hi = d['ci95']
            lines.append(f"| {a}−{b} | {d['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}] | {seeds} | {d['negative']}/{d['n']} |")
        lines.append('')
    if all((DEST/f'probe_{s}.json').exists() for s in range(3)):
        lines += ['## 帧对级证据检查','',
                  '每条扫描等间隔取 8 个相邻帧对，冻结各自种子的 C2。以切向、法向平均位移 T、N 构造连续目标 (T−N)/(T+N+1e−6)。分别计算一致性均值、归一化残差均值以及二者线性组合与目标的 Spearman 相关。线性系数在 960 条训练扫描拟合，表中报告 120 条选模扫描的 960 个帧对。此检查只衡量帧对级关联。','',
                  '| 种子 | 一致性 | 残差 | 线性组合 |','|---|---:|---:|---:|']
        for s in range(3):
            data = read(DEST/f'probe_{s}.json')
            lines.append(f'| {s} | '+' | '.join(f"{data[k]['rho']:.4f}" for k in ('agreement','residual','linear'))+' |')
    start,end = '<!-- gate-results -->','<!-- end-gate-results -->'
    text = REPORT.read_text()
    REPORT.write_text(text.split(start)[0]+start+'\n\n'+'\n'.join(lines)+'\n\n'+end+text.split(end)[1])
    print('Complete:',groups,len(df))


if __name__=='__main__':
    summarize()
