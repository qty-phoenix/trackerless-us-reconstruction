"""Aggregate complete, paired C0-C11 scans with subject-level intervals."""
import argparse
import json

import numpy as np
import pandas as pd

from score_moglo_supervision import BASE, GROUPS, HERE, OUT, RUNS, interval, load_rows, write_json
from moglo_supervision import options

METRICS = {
    'plane_dominant_normal_mm':'面内主导 · 面外误差',
    'normal_dominant_normal_mm':'面外主导 · 面外误差',
    'mixed_motion_normal_mm':'混合运动 · 面外误差',
    'normal_pixel_mm':'全部 · 面外误差',
    'plane_pixel_mm':'全部 · 面内误差',
    'signed_normal_mm':'中心带符号法向位移 MAE',
    'tilt_deg':'倾转误差（度）',
    'LPE':'LPE',
    'GPE':'GPE',
    'end_GPE':'终点 GPE',
}
PAIRS = [(i,0) for i in range(1,6)] + [(2,1),(4,3),(4,2),(5,4)]


def read(path):
    return json.loads(path.read_text())


def summarize(followup=False):
    groups = GROUPS[:12] if followup else GROUPS[:6]
    pairs = PAIRS.copy()
    if followup:
        pairs += [(6,0),(7,0),(2,6),(2,7),(7,6),(8,2),(8,0),
                  (9,4),(5,10),(10,4),(5,9),(11,4),(11,2)]
    out = OUT.parent/'moglo_followup' if followup else OUT
    rows = load_rows(('val',))
    assert len({r['id'] for r in rows})==120
    records = []
    audits = []
    historical = []
    for seed in range(3):
        original = BASE/f'seed_{seed}'
        reference = read(original/'audit.json')
        for method in groups:
            folder = RUNS/method/f'seed_{seed}'
            audit = read(folder/'audit.json')
            for k in ('initial_sha256','sample_order_sha256'):
                assert audit[k]==reference[k]
            if method != 'C0':
                config = read(folder/'training/config.json')
                assert all(config[k]==v for k,v in options(method).items())
            audits.append(dict(seed=seed,method=method,**audit))
            for row in rows:
                path = 'validation/'+row['id']+'.json'
                item = read(folder/path)
                assert (item['layout'],item['seed'],item['subject'],item['scan']) == (
                    method,seed,row['subject'],row['id'])
                records.append(item)
                if method=='C0':
                    historical.append(read(original/path))
    out.mkdir(exist_ok=True,parents=True)
    df = pd.DataFrame(records)
    df.to_csv(out/'per_scan.csv',index=False)
    write_json(out/'audits.json',audits)
    lines = ['## 三种子配对结果','',
             '所有组统一按每批至多 16 个五帧窗口推理，沿用原生窗口拼接、BF16 前向和原分辨率评分。'
             'C0 复用检查点并按相同批量重评。历史单窗口 C0 的 LPE、GPE 分别为 '
             + '、'.join(f'{pd.DataFrame(historical)[k].mean():.6f}' for k in ('LPE','GPE'))
             + ' mm。下表为扫描等权均值，除倾转外均以 mm 计，数值越低越好。','',
             '| 指标 | 扫描数 | C0 | C1 | C2 | C3 | C4 | C5 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    stats = {}
    for key,label in METRICS.items():
        wide = df.pivot(index=['subject','scan','seed'],columns='layout',values=key)
        assert wide.isna().sum(axis=1).isin([0,len(groups)]).all()
        wide = wide.dropna()
        assert np.isfinite(wide.values).all() and len(wide)==3*wide.index.get_level_values('scan').nunique()
        if 'dominant' not in key and 'mixed' not in key:
            assert len(wide)==360
        if followup:
            if key == 'plane_dominant_normal_mm':
                lines = ['## 全扫描结果','',
                         '每项为扫描等权均值，角度以度计，其他指标均为 mm，越低越好。','',
                         '| 指标 | 扫描数 | C0 | C2 | C4 | C5 | C6 | C7 | C8 | C9 | C10 | C11 |',
                         '|---|'+'---:|'*11]
            columns = [m for m in groups if m not in ('C1','C3')]
        else:
            columns = groups
        lines.append(f'| {label} | {len(wide)//3} | '+' | '.join(f'{wide[m].mean():.6f}' for m in columns)+' |')
        stats[key] = dict(means=wide.mean().to_dict())
        for a,b in pairs:
            delta = wide[f'C{a}']-wide[f'C{b}']
            stats[key][f'C{a}-C{b}'] = dict(by_seed=delta.groupby(level='seed').mean().to_dict(),
                                             **interval(delta.groupby(level='subject').mean()))
    write_json(out/'summary.json',stats)
    lines += ['','### 预定比较','',
              '先对相同扫描和种子求差，再按受试者等权汇总。区间为 5 名受试者 4,000 次配对 bootstrap 的百分位区间，'
              '反映选模集的受试者差异。逐种子差值按扫描等权，负值表示误差下降。','',
              '| 比较 | 面内主导时面外误差差值 [95% 区间] | 逐种子差值（0 / 1 / 2） | LPE 差值 | GPE 差值 |',
              '|---|---:|---:|---:|---:|']
    for a,b in pairs:
        if followup and (a,b) in PAIRS:
            continue
        key = f'C{a}-C{b}'
        d = stats['plane_dominant_normal_mm'][key]
        lo,hi = d['ci95']
        seeds = ' / '.join(f'{v:+.6f}' for v in d['by_seed'].values())
        lines.append(f"| {key} | {d['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}] | {seeds} | "
                     f"{stats['LPE'][key]['mean']:+.6f} | {stats['GPE'][key]['mean']:+.5f} |")
    lines += ['','[逐扫描指标](results/moglo_supervision/per_scan.csv) · '
              '[各指标配对差值和区间](results/moglo_supervision/summary.json) · '
              '[起点、窗口哈希及选模轮次](results/moglo_supervision/audits.json)','']
    path = HERE/'GEOMETRIC_SUPERVISION.md'
    if followup:
        path = HERE/'SUPERVISION_FOLLOWUP.md'
        lines = [line.replace('results/moglo_supervision/', 'results/moglo_followup/') for line in lines]
        lines += ['### 整体指标的稳健性', '',
                  '| 比较 | LPE 差值 [95% 区间] | GPE 差值 [95% 区间] | GPE 逐种子差值 |',
                  '|---|---:|---:|---:|']
        for a,b in pairs[len(PAIRS):]:
            key = f'C{a}-C{b}'
            cells = []
            for metric in ('LPE', 'GPE'):
                d = stats[metric][key]
                lo,hi = d['ci95']
                cells.append(f"{d['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]")
            cells.append(' / '.join(f'{v:+.5f}' for v in d['by_seed'].values()))
            lines.append('| '+key+' | '+' | '.join(cells)+' |')
        lines.append('')
    start = '<!-- paired-results -->'
    end = '<!-- end-paired-results -->'
    content = path.read_text()
    block = start+'\n\n'+'\n'.join(lines)+'\n'+end
    if start in content:
        content = content[:content.index(start)]+block+content[content.index(end)+len(end):]
    else:
        content += '\n'+block+'\n'
    path.write_text(content)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--followup', action='store_true')
    summarize(parser.parse_args().followup)
