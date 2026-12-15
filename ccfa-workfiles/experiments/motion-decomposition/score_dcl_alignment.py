"""Report paired scan scores for the DCL alignment ablation."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dcl_alignment import OUT, SEEDS, cb, compare
from summarize import interval


def collect():
    records = []
    for name in ('test_per_scan', 'motion_subgroups'):
        with (cb.OUTPUT / (name+'.csv')).open() as file:
            for row in csv.DictReader(file):
                if row['backbone'] == 'dcl_net' and row['layout'] == 'frozen':
                    for seed in SEEDS:
                        records.append(row | dict(layout='DCL', seed=seed, subset=row.get('subset','all')))
    for row in cb.load_rows(compare.ROLES):
        for layout in ('raw', 'aligned'):
            path = OUT / layout / row['role'] / (row['id']+'.json')
            batch = json.loads(path.read_text())
            assert all(r['role']==row['role'] and r['scan']==row['id'] and r['layout']==layout for r in batch)
            assert sorted(r['seed'] for r in batch if r['subset']=='all') == list(SEEDS)
            records.extend(batch)
    return pd.DataFrame.from_records(records)


def main():
    data = collect()
    lines = ['## DCL 面内对齐与局部相关体积', '',
             '固定 FairBench seed 0 的五帧 DCL，使用相同的相邻边位姿及其前后各四条边作上下文。'
             '每对原始 480×640 图像保留 30 个扇形位置，每处用 7×7 个采样点和 3×3 个候选偏移计算归一化相关。'
             '两组共享第一帧局部亮度、对比度和 DCL 运动上下文；唯一干预是按 DCL 预测的面内位姿将第二帧采样位置反向变换。'
             '输出只校正中心法向平移和两轴旋转残差；旋转通过左乘复合。', '',
             '训练使用 10 名受试者、120 条扫描、3,840 个帧对；固定 20 轮、每轮 30 次更新，'
             '两组各 3 个配对残差头种子，均为 384→64→3 的 MLP。原版 DCL 复用同一检查点的归档预测。'
             '两个评估划分均已用于既往研究。内部测试 5 人 120 条扫描，外部验证 3 人 72 条扫描。', '',
             '表中先在扫描内汇总、再对种子与扫描取平均。差值区间按受试者等权配对重采样 4,000 次。'
             '符号正确率仅统计真值法向位移绝对值达到 0.02 mm 的帧对，按扫描汇总。', '',
             '| 划分 | 运动条件与指标 | 原版 DCL | 未对齐 | 已对齐 | 对齐减未对齐，受试者均值 [95% 区间] |',
             '|---|---|---:|---:|---:|---:|']
    all_stats = []
    for role, label in [('internal_test','内部'),('external_val','外部')]:
        for subset, metric, name in [
            ('plane_dominant','normal_pixel_mm','面内主导 · 面外像素误差 mm'),
            ('normal_dominant','normal_pixel_mm','面外主导 · 面外像素误差 mm'),
            ('normal_dominant','amplitude_mm','面外主导 · 法向幅值 MAE mm'),
            ('normal_dominant','sign_fraction','面外主导 · 法向符号正确率'),
            ('normal_dominant','tilt_deg','面外主导 · 倾转误差 °'),
            ('all','plane_pixel_mm','全扫描 · 面内像素误差 mm'),
            ('all','LPE','全扫描 · LPE mm'),('all','GPE','全扫描 · GPE mm')]:
            frame = data.query('role == @role and subset == @subset').copy()
            frame[metric] = pd.to_numeric(frame[metric])
            if metric == 'sign_fraction':
                frame = frame[pd.to_numeric(frame.sign_count)>0]
            wide = frame.pivot(index=['subject','scan','seed'], columns='layout', values=metric)
            assert not wide.isna().any().any()
            assert np.isfinite(wide).all().all()
            if subset=='all':
                assert len(wide)==3*({'internal_test':120,'external_val':72}[role])
            diff = wide.aligned-wide.raw
            effect = interval(diff.groupby(level='subject').mean().to_numpy())
            all_stats.append(dict(role=role,subset=subset,metric=metric, scans=len(wide)//3,
                                  means=wide.mean().to_dict(), paired=effect,
                                  by_seed=diff.groupby(level='seed').mean().to_dict()))
            lo, hi = effect['ci95']
            lines.append(f"| {label} | {name} | {wide.DCL.mean():.5f} | {wide.raw.mean():.5f} | "
                         f"{wide.aligned.mean():.5f} | {effect['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}] |")
    cb.write_json(OUT / 'summary.json',all_stats)
    data.to_csv(OUT/'per_scan.csv',index=False)
    lines.extend(['', '在面内主导帧对上，面内对齐相对未对齐的内部与外部效应方向相反，两个受试者区间均跨零。'
                  '面外主导时，外部的倾转误差和面外像素误差相对未对齐略低，内部的法向幅值误差也较低；'
                  '与原版 DCL 比较，两种残差模块在两个划分的目标子集误差、LPE 和 GPE 均更高。'
                  '本轮未观察到这一固定骨干与残差训练规程下的重建收益。', '',
                  '[逐扫描与种子](results/dcl_alignment/paired/per_scan.csv) · '
                  '[配对区间与逐种子差值](results/dcl_alignment/paired/summary.json) · '
                  '[训练与评分实现](dcl_alignment.py)', ''])
    start, end = '<!-- dcl-align:start -->', '<!-- dcl-align:end -->'
    path = Path(__file__).with_name('REPORT.md')
    text = path.read_text()
    block = start+'\n\n'+'\n'.join(lines)+'\n'+end
    if start in text:
        text = text[:text.index(start)]+block+text[text.index(end)+len(end):]
    else:
        text = text.replace('## 数据与对照',block+'\n\n## 数据与对照',1)
    assert block in text
    path.write_text(text)


if __name__=='__main__':
    main()
