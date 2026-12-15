"""Aggregate matched scans after all three paired seeds finish."""
import json

import pandas as pd

from moglo_correspondence_change import RUNS
from score_local_match import RUNS as DUAL_RUNS, HERE, interval, load_rows, write_json

OUT = HERE/'results/moglo_correspondence_change'
METHODS = ('dual', 'split', 'agreement')
METRICS = {
    'expectation':'自然投影期望 EPE（px）', 'argmax':'自然投影峰值 EPE（px）',
    'stationary':'零位移 EPE（px）', 'clean_shift_epe':'人工平移峰位移 EPE（px）',
    'GPE':'整扫描 GPE（mm）', 'LPE':'相邻 LPE（mm）',
    'plane_dominant_normal_mm':'面内主导组面外误差（mm）',
    'normal_dominant_normal_mm':'面外主导组面外误差（mm）'}


def read(path):
    return json.loads(path.read_text())


def report():
    records = []
    manifest = load_rows(('val',))
    assert len(manifest) == 120
    for seed in range(3):
        audits = []
        for layout in METHODS:
            root = DUAL_RUNS if layout=='dual' else RUNS
            directory = root/layout/f'seed_{seed}'
            audits.append(read(directory/'audit.json'))
            for row in manifest:
                scan = row['id']+'.json'
                pose = read(directory/'validation'/scan)
                geometry = read(root/'geometry'/layout/f'seed_{seed}'/scan)
                for record in (pose, geometry):
                    assert (record['scan'],record['subject'],record['seed'],record['layout']) == (
                        row['id'],row['subject'],seed,layout)
                records.append(pose|geometry)
        for key in ('initial_sha256','sample_order_sha256'):
            assert len({audit[key] for audit in audits}) == 1
        assert audits[1]['parameters'] == audits[2]['parameters']
    OUT.mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame(records)
    df.to_csv(OUT/'per_scan.csv',index=False)
    lines = ['# 相邻帧对应与变化模块的配对消融','',
             '## 模块结构','',
             '相邻帧共享浅层编码器，每个查询在下一帧的 5×5 邻域内计算双向匹配。'
             '正向概率 A 在候选目标中归一化，反向概率 B 在同一目标的所有局部源位置中归一化。'
             '往返概率 cᵢ = Σⱼ Aᵢⱼ Bⱼᵢ，条件匹配权重 wᵢⱼ = Aᵢⱼ Bⱼᵢ / cᵢ。'
             '双向归一化借鉴 [LoFTR](https://openaccess.thecvf.com/content/CVPR2021/html/Sun_LoFTR_Detector-Free_Local_Feature_Matching_With_Transformers_CVPR_2021_paper.html)。','',
             '对应路对按偏移排列的 25 维 w 做 Linear→GELU；变化路对查询与加权参考特征的有符号差值'
             '做独立的 Linear→GELU。两路各输出 64 通道。一致性版本将对应路乘以 1+cᵢ，'
             '保留变化路原值；分路对照的乘数恒为 1。拼接后经零初始化的 128 通道投影，'
             '插值后加到 MoGLo 局部特征图，再经原有空间注意力、时序编码和统一六维头预测位姿。'
             '变化路可包含切面变化、噪声及误匹配，往返概率刻画匹配互惠程度。','',
             '```mermaid','flowchart LR',
             '    F["相邻帧浅层特征"] --> W["局部双向匹配 w, c"]',
             '    W --> C["编码 25 个偏移权重"]',
             '    W --> R["按 w 对齐参考特征，与查询求差"]',
             '    F --> R','    R --> D["编码对齐后残差"]',
             '    C --> G["对应路可选乘以 1+c"]',
             '    G --> U["拼接、投影、上采样"]','    D --> U',
             '    U --> L["加到 MoGLo 局部特征图"]',
             '    L --> P["原空间与时序编码 → 统一六维位姿"]','```','',
             '## 选模集结果','',
             '同种子共享原版 MoGLo 起点、训练窗口顺序和选模规则。每轮覆盖 960 条训练扫描，'
             '微调 4 轮。以下为 5 名选模受试者的 120 条扫描和 3 个种子的扫描均值。'
             '自然投影使用每扫描 16 个相邻帧对，仅统计面内主导帧对的组织区域。','',
             '| 指标（越低越好） | 普通双向 | 分路编码 | 分路＋一致性 |',
             '|---|---:|---:|---:|']
    stats = {}
    for key, label in METRICS.items():
        w = df.pivot(index=['subject','scan','seed'],columns='layout',values=key)
        assert w.isna().sum(axis=1).isin([0,3]).all()
        w = w.dropna()
        lines.append('| '+label+' | '+' | '.join(f'{w[m].mean():.5f}' for m in METHODS)+' |')
        stats[key] = {'means':w.mean().to_dict(),'scan_seed_pairs':len(w)}
        for variant,ref in [('split','dual'),('agreement','split'),('agreement','dual')]:
            d = w[variant] - w[ref]
            stats[key][variant+'-'+ref] = interval(d.groupby(level='subject').mean()) | {
                'by_seed':d.groupby(level='seed').mean().to_dict()}
    lines.extend(['','每个扫描内按往返概率排序，下面给出最低和最高四分位锚点的扫描均值。'
                  '两组锚点的纹理和自然位移可能不同，该比较只描述关联。','',
                  '| 模块 | 低组概率 | 高组概率 | 低组 EPE（px） | 高组 EPE（px） |','|---|---:|---:|---:|---:|'])
    for m in METHODS[1:]:
        means = df[df.layout==m][['low_agreement','high_agreement','low_epe','high_epe']].mean()
        lines.append('| '+m+' | '+' | '.join(f'{v:.5f}' for v in means)+' |')
    lines.extend(['','自然投影依据跟踪位姿和刚性切面几何，组织点对应缺少独立真值。'
                  '普通双向到分路编码同时增加 10,816 个可训练参数。两种分路结构的参数量相同。','',
                  '[逐扫描数据](per_scan.csv) · [逐种子差值与受试者配对区间](summary.json)'])
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write_json(OUT/'summary.json',stats)


if __name__ == '__main__':
    report()
