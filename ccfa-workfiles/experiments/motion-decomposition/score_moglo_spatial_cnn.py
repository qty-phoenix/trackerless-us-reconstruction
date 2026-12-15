"""Compare the no-patch two-branch model with and without spatial convolutions."""
import pandas as pd

from score_no_patch import NO_PATCH, HERE, METRICS, interval, load_rows, read, write_json


def report():
    rows = []
    manifest = load_rows(('val',))
    assert len({r['id'] for r in manifest}) == 120
    for seed in range(3):
        audits = []
        for layout in ('agreement','agreement_cnn'):
            directory = NO_PATCH/layout/f'seed_{seed}'
            audits.append(read(directory/'audit.json'))
            cfg = read(directory/'training/config.json')
            assert cfg['use_patch_correlation'] is False and cfg['correspondence_agreement']
            assert all(cfg.get(flag, False) == (layout=='agreement_cnn') for flag in ('offset_cnn','change_cnn'))
            for scan in manifest:
                path = scan['id']+'.json'
                pose = read(directory/'validation'/path)
                geometry = read(NO_PATCH/'geometry'/layout/f'seed_{seed}'/path)
                for record in (pose,geometry):
                    assert (record['subject'],record['scan'],record['seed'],record['layout']) == (
                        scan['subject'],scan['id'],seed,layout)
                rows.append(pose|geometry)
        for k in ('initial_sha256','sample_order_sha256'):
            assert audits[0][k] == audits[1][k]
        assert audits[1]['parameters']-audits[0]['parameters'] == 4889
    df = pd.DataFrame(rows)
    out = HERE/'results/moglo_spatial_cnn'
    out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/'per_scan.csv',index=False)
    stats = {}
    lines = ['# 无 patch 两路模块的 CNN 编码实验','',
             '两个版本均使用往返概率加权和统一六维头。CNN 版在候选偏移窗口和匹配后残差网格分别加入卷积，'
             '共增加 4,889 个参数。同种子使用同一原版 MoGLo 初始检查点与相同训练窗口，'
             '每轮覆盖 960 条训练扫描，微调 4 轮。以下为 5 名选模受试者、120 条扫描的评估。','',
             '| 指标（误差越低越好） | 逐点编码 | 双路 CNN | CNN 减逐点 | 三个种子的差值（0 / 1 / 2） |',
             '|---|---:|---:|---:|---|']
    for key, label in (METRICS|{'masked_shift_epe':'遮挡查询平移 EPE（px）','end_GPE':'终点 GPE（mm）'}).items():
        w = df.pivot(index=['subject','scan','seed'],columns='layout',values=key)
        assert w.isna().sum(axis=1).isin([0,2]).all()
        w = w.dropna()
        delta = w.agreement_cnn-w.agreement
        seeds = delta.groupby(level='seed').mean()
        stats[key] = dict(means=w.mean().to_dict(), by_seed=seeds.to_dict(),
                          paired_subject_interval=interval(delta.groupby(level='subject').mean()), scan_seed_pairs=len(w))
        lines.append(f'| {label} | {w.agreement.mean():.6f} | {w.agreement_cnn.mean():.6f} | {delta.mean():+.6f} | '
                     + ' / '.join(f'{v:+.6f}' for v in seeds)+' |')
    lines += ['','自然对应误差以跟踪位姿的刚性投影为参考。','',
              '[受试者配对区间](summary.json) · [逐扫描数据](per_scan.csv)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write_json(out/'summary.json',stats)


if __name__ == '__main__':
    report()
