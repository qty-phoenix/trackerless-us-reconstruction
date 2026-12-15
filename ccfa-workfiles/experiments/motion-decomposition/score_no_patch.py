"""Paired effects of removing patch correlation and of the two-branch module."""

import pandas as pd

from moglo_correspondence_change import RUNS
from score_correspondence_change import DUAL_RUNS, HERE, METRICS, interval, load_rows, read, write_json

NO_PATCH = RUNS.parent/'moglo_no_patch'
OUT = HERE/'results/moglo_no_patch'
GROUPS = {'dual_on': (DUAL_RUNS, 'dual'), 'module_on': (RUNS, 'agreement'),
          'dual_off': (NO_PATCH, 'dual'), 'module_off': (NO_PATCH, 'agreement')}


def main():
    manifest = load_rows(('val',))
    assert len({r['id'] for r in manifest}) == 120
    scans = []
    for seed in range(3):
        audits = []
        for group, (root, layout) in GROUPS.items():
            folder = root/layout/f'seed_{seed}'
            audits.append(read(folder/'audit.json'))
            config = read(folder/'training/config.json')
            assert config.get('use_patch_correlation', True) == group.endswith('_on')
            for row in manifest:
                filename = row['id']+'.json'
                pose = read(folder/'validation'/filename)
                geometry = read(root/'geometry'/layout/f'seed_{seed}'/filename)
                for record in (pose, geometry):
                    assert (record['scan'],record['subject'],record['seed'],record['layout']) == (
                        row['id'],row['subject'],seed,layout)
                scans.append(pose|geometry|{'group':group})
        for key in ('initial_sha256','sample_order_sha256'):
            assert len({audit[key] for audit in audits}) == 1
        assert audits[0]['parameters']-audits[2]['parameters'] == audits[1]['parameters']-audits[3]['parameters'] == 409600
    OUT.mkdir(exist_ok=True,parents=True)
    frame = pd.DataFrame(scans)
    frame.to_csv(OUT/'per_scan.csv',index=False)
    lines = ['# 关闭 MoGLo 的 patch 相关性','',
             '使用同种子原版 MoGLo 权重初始化，裁去全局编码器中读取 patch 相关性的 80 个输入通道。'
             '关闭组在训练和推理中都跳过相关性计算。保留直接拼接、局部双向匹配、空间注意力、LSTM 和统一六维头。'
             '从带 patch 的归档起点微调 4 轮，每轮覆盖 960 条训练扫描。每组用 3 个种子，在 5 名选模受试者的 120 条完整扫描上评估。','',
             '| 指标（误差越低越好） | 有 patch 普通双向 | 有 patch 两路模块 | 无 patch 普通双向 | 无 patch 两路模块 |',
             '|---|---:|---:|---:|---:|']
    stats = {}
    metrics = METRICS | {'masked_shift_epe':'遮挡查询平移 EPE（px）','end_GPE':'终点 GPE（mm）'}
    for key,label in metrics.items():
        w = frame.pivot(index=['subject','scan','seed'],columns='group',values=key)
        assert w.isna().sum(axis=1).isin([0,4]).all()
        w = w.dropna()
        stats[key] = dict(means=w.mean().to_dict(),scan_seed_pairs=len(w))
        lines.append('| '+label+' | '+' | '.join(f'{w[g].mean():.5f}' for g in GROUPS)+' |')
        for group,ref in [('module_off','dual_off'),('module_off','module_on'),('dual_off','dual_on')]:
            diff = w[group]-w[ref]
            stats[key][group+' minus '+ref] = interval(diff.groupby(level='subject').mean()) | {
                'by_seed':diff.groupby(level='seed').mean().to_dict()}
    write_json(OUT/'summary.json',stats)
    lines += ['','自然位移参考来自探头跟踪位姿的刚性投影。逐种子差值均为前一组减后一组。','',
              '[逐扫描结果](per_scan.csv) · [配对差值与受试者区间](summary.json)']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
