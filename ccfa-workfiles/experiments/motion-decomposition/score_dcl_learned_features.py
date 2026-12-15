"""Pair learned versus grayscale features at fixed alignment and seed."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dcl_learned_features import OUT, cb, compare
from score_dcl_alignment import collect
from summarize import interval


def main():
    old = collect()
    old['method'] = old.layout.map({'DCL':'DCL','aligned':'gray_aligned','raw':'gray_raw'})
    records = []
    for row in cb.load_rows(compare.ROLES):
        for layout in ('raw','aligned'):
            path = OUT/layout/row['role']/(row['id']+'.json')
            batch = json.loads(path.read_text())
            assert all(x['layout']==layout and x['scan']==row['id'] and x['role']==row['role'] for x in batch)
            records.extend(dict(x,method='cnn_'+layout) for x in batch)
    df = pd.concat([old, pd.DataFrame(records)],ignore_index=True)
    all_stats = []
    lines = ['## DCL 灰度相关与学习特征相关', '',
             '复用同一冻结 DCL 骨干、3,840 个训练帧对、三个配对种子和两套整扫描评分。'
             '在归一化相关前为两帧共享一个单通道残差描述器（3×3 卷积升至 4 通道、ReLU、1×1 卷积降至 1 通道，增加 45 个参数）。'
             '最后一层初始化为零，初始描述等于原始灰度。训练时描述器与原规格的 384→64→3 校正头共同更新。'
             '图块位置、采样偏移、对齐坐标、上下文、头部初值、训练数据归一化、优化器和更新数沿用配对灰度组。'
             '正式训练前以同一条训练扫描的 32 个帧对检验了原始采样与加边缘图块采样的一致性。', '',
             '表中是先在扫描内、再对扫描和种子平均的误差及符号正确率。', '',
             '| 划分 | 条件与指标 | 原版 DCL | 灰度未对齐 | CNN 未对齐 | 灰度已对齐 | CNN 已对齐 |',
             '|---|---|---:|---:|---:|---:|---:|']
    methods = ['DCL','gray_raw','cnn_raw','gray_aligned','cnn_aligned']
    for role, label in zip(compare.ROLES, ('内部','外部'),strict=True):
        for subset,metric,name in [
                ('plane_dominant','normal_pixel_mm','面内主导 · 面外误差 mm'),
                ('normal_dominant','normal_pixel_mm','面外主导 · 面外误差 mm'),
                ('normal_dominant','amplitude_mm','面外主导 · 法向幅值 MAE mm'),
                ('normal_dominant','sign_fraction','面外主导 · 法向符号正确率'),
                ('normal_dominant','tilt_deg','面外主导 · 倾转误差 °'),
                ('all','LPE','全扫描 · LPE mm'),('all','GPE','全扫描 · GPE mm')]:
            part=df.query('role==@role and subset==@subset').copy()
            if metric=='sign_fraction':
                part=part[pd.to_numeric(part.sign_count)>0]
            part[metric]=pd.to_numeric(part[metric])
            wide=part.pivot(index=['subject','scan','seed'],columns='method',values=metric)[methods]
            assert np.isfinite(wide).all().all()
            assert set(wide.index.get_level_values('seed'))=={0,1,2}
            if subset=='all':
                assert len(wide)==3*({'internal_test':120,'external_val':72}[role])
            stats=dict(role=role,subset=subset,metric=metric,means=wide.mean().to_dict(),paired={})
            for left,right in [('cnn_raw','gray_raw'),('cnn_aligned','gray_aligned'),
                               ('cnn_aligned','cnn_raw'),('cnn_aligned','DCL')]:
                delta=wide[left]-wide[right]
                stats['paired'][left+' minus '+right]=dict(
                    **interval(delta.groupby(level='subject').mean().to_numpy()),
                    seed_scan_means=delta.groupby(level='seed').mean().to_dict())
            all_stats.append(stats)
            values=' | '.join(f'{wide[col].mean():.5f}' for col in methods)
            lines.append(f'| {label} | {name} | {values} |')
    lines.extend(['','面内主导帧对的面外误差，CNN 减灰度的受试者等权配对差值（mm，95% 重采样区间）如下。',''])
    for stat in all_stats:
        if stat['subset']!='plane_dominant':
            continue
        results=[]
        for variant,name in [('raw','未对齐'),('aligned','已对齐')]:
            eff=stat['paired'][f'cnn_{variant} minus gray_{variant}']
            lo,hi=eff['ci95']
            results.append(f"{name} {eff['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        lines.append('- '+{'internal_test':'内部','external_val':'外部'}[stat['role']]+'，'+'，'.join(results)+'。')
    lines.extend(['', '在面内主导帧对上，对齐后的共享 CNN 在内部略低于灰度组，在外部略高，两个配对区间均跨零。'
                  '未对齐 CNN 的外部误差高于未对齐灰度组。两种 CNN 组的全扫描 GPE 均高于原版 DCL。'
                  '这组数据没有显示冻结 DCL 后加入该浅层描述器能稳定改善重建；'
                  '内部和外部分别只有 5 和 3 名受试者，且三个种子共享同一骨干。', '',
                  '[逐扫描与种子](results/dcl_alignment/learned/per_scan.csv) · '
                  '[全部配对比较](results/dcl_alignment/learned/summary.json) · '
                  '[共享特征模型](dcl_learned_features.py)', ''])
    cb.write_json(OUT/'summary.json',all_stats)
    df.to_csv(OUT/'per_scan.csv',index=False)
    path=Path(__file__).with_name('REPORT.md')
    text=path.read_text()
    start,end='<!-- dcl-learned:start -->','<!-- dcl-learned:end -->'
    block=start+'\n\n'+'\n'.join(lines)+'\n'+end
    if start in text:
        text=text[:text.index(start)]+block+text[text.index(end)+len(end):]
    else:
        text=text.replace('## 数据与对照',block+'\n\n## 数据与对照',1)
    assert block in text
    path.write_text(text)


if __name__=='__main__':
    main()
