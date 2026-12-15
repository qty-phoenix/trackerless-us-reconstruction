"""Score completed end-to-end DC2 experiments on matched scans and update the report."""
import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path

import h5py
import numpy as np
import numba

from compare import ROLES, component_pixels, motion_groups, summarize
from prepare import CALIB, DATA, image_edges, load_rows, sha256
from run import write_csv, write_json
from run_dc2_heads import BASE, HERE, LAYOUTS, ROOT, RUNS, SEEDS


RESULTS = HERE / 'results/dc2_end_to_end'
ORIGINAL = ROOT / 'runs/fairbench_v1_dc2_dcl'
NAMES = {'original': '归档线性头', 'joint': 'A 联合头', 'mixed': 'B 混合双头', 'geometric': 'C 几何双头'}
ROLE_NAMES = {'internal_test': '内部测试', 'external_val': '外部公开验证'}
SUBSETS = {'plane_dominant': '面内主导', 'mixed_motion': '混合运动', 'normal_dominant': '面外主导'}
CONTRASTS = [('geometric', ref) for ref in ('joint', 'mixed', 'original')]
METRICS = ('GPE', 'GLE', 'LPE', 'LLE')
START = '<!-- dc2-end-to-end:start -->'
END = '<!-- dc2-end-to-end:end -->'


def read(path):
    return json.loads(path.read_text())


def score_zero_motion(rows):
    """Measure the target subgroup's error scale when no inter-frame motion is predicted."""
    records = []
    for row in rows:
        with h5py.File(DATA / row['tforms_path']) as f:
            truth = image_edges(f['tforms'][:])
        identity = np.broadcast_to(np.eye(4), truth.shape)
        _, normal = component_pixels(identity, truth)
        for subset, use in motion_groups(truth).items():
            if use.sum() >= 5:
                records.append(dict(role=row['role'], subject=row['subject'], scan=row['id'],
                                    subset=subset, edges=int(use.sum()), normal_pixel_mm=float(normal[use].mean())))
    write_csv(RESULTS / 'zero_motion_per_scan.csv', records)
    estimates = {}
    for role in ROLES:
        estimates[role] = {}
        for subset in SUBSETS:
            values = [r['normal_pixel_mm'] for r in records if (r['role'], r['subset']) == (role, subset)]
            estimates[role][subset] = dict(scans=len(values), normal_pixel_mm=float(np.mean(values)))
    write_json(RESULTS / 'zero_motion.json', estimates)
    return estimates


def zero_motion_note():
    data = read(RESULTS / 'zero_motion.json')
    values = [data[r]['plane_dominant']['normal_pixel_mm'] for r in ROLES]
    return (f'事后核对中，令所有相邻帧的预测变换为单位阵，面内主导帧对的面外误差为 '
            f'{values[0]:.5f} / {values[1]:.5f} mm（内部／外部）。此参考值包含真实法向平移和倾转对像素的影响。'
            '它和扫描内预测位移的标准差一起，用于判断低误差是否也可以由近乎静止的预测取得。'
            ' [各运动条件](results/dc2_end_to_end/zero_motion.json) · [逐扫描记录](results/dc2_end_to_end/zero_motion_per_scan.csv)')


def score_run(layout, seed, rows, roles=ROLES, interim=False):
    root = ORIGINAL / f'seed_{seed}/dc2_net' if layout == 'original' else RUNS / layout / f'seed_{seed}'
    folder = root / 'dc2_net'
    checkpoint = folder / 'training/best.pt'
    expected = read(BASE) | {'seed': seed}
    history = read(folder / 'training/history.json')
    assert len(history) == 450 and all((v['epoch'], v['optimizer_steps'], v['train_windows']) ==
                                       (i, 120, 960) for i, v in enumerate(history))
    digest = sha256(checkpoint)
    if not interim:
        assert read(root / 'status.json')['experiment']['state'] == 'complete'
        assert read(root / 'artifacts_sha256.json')['dc2_net/training/best.pt'] == digest
    best_epoch = min((v for v in history if 'val_selection_distance_mm' in v),
                     key=lambda v: v['val_selection_distance_mm'])
    provenance = {'checkpoint': str(checkpoint.relative_to(ROOT)), 'sha256': digest, 'evaluations': {},
                  'best_epoch': best_epoch['epoch'] + 1, 'val_COR_at_best': best_epoch['val_COR'],
                  'zero_train_COR_epochs': sum(v['train_COR'] == 0 for v in history)}
    full, groups = [], []
    for role in roles:
        source = folder / role
        meta = read(source / 'metrics.json')
        config = meta['checkpoint_config']
        assert meta['method'] == 'dc2_net' and not meta['partial'] and Path(meta['checkpoint']) == checkpoint
        assert meta['split'] == role and Path(meta['manifest']) == DATA / 'preprocessed/fairbench_v1' / f'{role}.jsonl'
        assert all(config[k] == v for k, v in expected.items() if k != 'output')
        assert config.get('dc2_head_layout', 'linear') == ('linear' if layout == 'original' else layout)
        assert config['trainable_parameters'] == (26346567 if layout == 'original' else 26529123)
        stored = [json.loads(line) for line in (source / 'per_scan.jsonl').read_text().splitlines()]
        by_id = {v['scan_id']: v for v in stored}
        selected = [r for r in rows if r['role'] == role]
        assert len(stored) == meta['scan_count'] == len(selected) and set(by_id) == {r['id'] for r in selected}
        provenance['evaluations'][role] = sha256(source / 'per_scan.jsonl')
        for row in selected:
            scan = source / row['id']
            with np.load(scan / 'prediction.npz') as pred, np.load(scan / 'reference.npz') as ref:
                np.testing.assert_array_equal(pred['pixel_to_mm'], CALIB['pixel_to_mm'])
                np.testing.assert_array_equal(pred['image_mm_to_tool'], CALIB['image_mm_to_tool'])
                with h5py.File(DATA / row['tforms_path']) as f:
                    np.testing.assert_array_equal(ref['tool_to_world'], f['tforms'][:])
                truth = image_edges(ref['tool_to_world'])
                estimate = image_edges(pred['tool_global'])
            assert truth.shape == estimate.shape == (row['num_frames'] - 1, 4, 4)
            plane, normal = component_pixels(estimate, truth)
            assert np.isfinite(plane).all() and np.isfinite(normal).all()
            info = dict(role=role, scan=row['id'], subject=row['subject'], layout=layout, seed=seed)
            official = {k: by_id[row['id']][k] for k in METRICS}
            full.append(info | dict(plane_pixel_mm=plane.mean(), normal_pixel_mm=normal.mean(),
                                    pred_tz_scan_sd_mm=estimate[:, 2, 3].std(),
                                    true_tz_scan_sd_mm=truth[:, 2, 3].std()) | official)
            for name, use in motion_groups(truth).items():
                if use.sum() >= 5:
                    groups.append(info | dict(subset=name, edges=int(use.sum()),
                                              plane_pixel_mm=plane[use].mean(), normal_pixel_mm=normal[use].mean()))
        for key in METRICS:
            np.testing.assert_allclose(np.mean([v[key] for v in stored]), meta['mean'][key], rtol=1e-8)
    return dict(full=full, groups=groups, provenance=provenance)


def report(full, groups, group_rows, provenance):
    lines = ['### DC²-Net 端到端三组对照结果', '',
             '三组使用相同的法向监督、选模规则和训练预算，每组完成三个骨干种子。各值先按扫描等权汇总，再对种子取均值。单位为 mm。', '',
             '| 划分 | 模型 | 全扫描面内误差 | 全扫描面外误差 | LPE | GPE |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for role in ROLES:
        for layout, name in NAMES.items():
            m = next(v['mean'] for v in full['summary'] if v['role'] == role and v['layout'] == layout)
            lines.append(f"| {ROLE_NAMES[role]} | {name} | {m['plane_pixel_mm']:.5f} | {m['normal_pixel_mm']:.5f} | {m['LPE']:.5f} | {m['GPE']:.3f} |")
    lines += ['', '下表为面外像素误差的受试者配对差，负值表示几何双头误差较低。括号内是受试者重采样的 95% 区间。', '',
              '| 划分 | 真实运动 | C−A | C−B | C−归档线性头 |',
              '| --- | --- | ---: | ---: | ---: |']
    for role in ROLES:
        for subset, label in SUBSETS.items():
            cells = []
            for _, ref in CONTRASTS:
                p = next(v['paired']['normal_pixel_mm'] for v in groups['contrasts'] if
                         (v['role'], v['subset'], v['reference']) == (role, subset, ref))
                lo, hi = p['ci95']
                cells.append(f"{p['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}]")
            lines.append('| ' + ' | '.join([ROLE_NAMES[role], label, *cells]) + ' |')
    lines += ['', zero_motion_note()]
    lines += ['', '面内主导帧对上的几何分组效应如下。']
    for _, ref in CONTRASTS:
        parts = []
        for role in ROLES:
            v = next(row['paired']['normal_pixel_mm'] for row in groups['contrasts']
                     if (row['role'], row['subset'], row['reference']) == (role, 'plane_dominant', ref))
            lo, hi = v['ci95']
            direction = '降低' if v['mean'] < 0 else '增加'
            uncertainty = '区间跨零' if lo <= 0 <= hi else '区间完全低于零' if hi < 0 else '区间完全高于零'
            parts.append(f"{ROLE_NAMES[role]}平均{direction} {abs(v['mean']):.5f} mm（{uncertainty}）")
        lines += ['', f"相对{NAMES[ref]}，" + '，'.join(parts) + '。']
    lines += ['', '全扫描局部和全局误差采用同一批扫描配对，两项均以 mm 计。', '',
              '| 划分 | 几何双头减去对照 | LPE 差及 95% 区间 | GPE 差及 95% 区间 |',
              '| --- | --- | ---: | ---: |']
    for role in ROLES:
        for _, ref in CONTRASTS:
            paired = next(v['paired'] for v in full['contrasts'] if
                          (v['role'], v['reference']) == (role, ref))
            values = []
            for k, places in [('LPE', 5), ('GPE', 3)]:
                v = paired[k]
                lo, hi = v['ci95']
                values.append(f"{v['mean']:+.{places}f} [{lo:+.{places}f}, {hi:+.{places}f}]")
            lines.append('| ' + ' | '.join([ROLE_NAMES[role], NAMES[ref], *values]) + ' |')
    lines += ['', '主要比较的各训练种子结果如下。差值先在同一受试者的面内主导帧对所属扫描上配对，再对受试者等权平均。', '',
              '| 划分 | 几何双头减去对照 | seed 0 | seed 1 | seed 2 |', '| --- | --- | ---: | ---: | ---: |']
    subjects = defaultdict(list)
    for v in group_rows:
        if v['subset'] == 'plane_dominant':
            subjects[v['role'], v['layout'], v['seed'], v['subject']].append(v['normal_pixel_mm'])
    for role in ROLES:
        ids = sorted({s for r, _, _, s in subjects if r == role})
        for _, ref in CONTRASTS[:2]:
            deltas = [np.mean([np.mean(subjects[role, 'geometric', seed, s]) -
                               np.mean(subjects[role, ref, seed, s]) for s in ids]) for seed in SEEDS]
            lines.append('| ' + ' | '.join([ROLE_NAMES[role], NAMES[ref], *(f'{n:+.5f}' for n in deltas)]) + ' |')
    lines += ['', '为检查不同种子是否都学到了扫描内运动变化，另核对预测法向平移的扫描内标准差。每条扫描沿相邻边计算一次，再在内部测试的 120 条扫描上取均值。训练中 COR 项会屏蔽预测或目标方差过低的分量，单独的零 COR 损失不足以说明预测与真值高度相关。这个诊断在观察到部分训练曲线的 COR 项连续为零后加入，只用于解释误差。', '',
              '| 模型 | 种子 | 选中轮次 | 训练 COR 为零的轮数（共 450） | 预测法向平移标准差 mm | 真实法向平移标准差 mm |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for layout in NAMES:
        internal = next(v for v in full['summary'] if (v['role'], v['layout']) == ('internal_test', layout))
        for v in internal['per_seed']:
            seed = v['seed']
            meta = provenance[f'{layout}/{seed}']
            lines.append(f"| {NAMES[layout]} | {seed} | {meta['best_epoch']} | {meta['zero_train_COR_epochs']} | {v['pred_tz_scan_sd_mm']:.6f} | {v['true_tz_scan_sd_mm']:.6f} |")
    lines += ['', '[逐扫描全局与局部评分](results/dc2_end_to_end/full_per_scan.csv) · [分层与逐种子记录](results/dc2_end_to_end/subgroups_per_scan.csv) · [全扫描配对区间](results/dc2_end_to_end/full.json) · [分层配对区间](results/dc2_end_to_end/subgroups.json) · [权重及评分来源](results/dc2_end_to_end/provenance.json)']
    return '\n'.join(lines)


def update_report(section, interim=False):
    path = HERE / 'REPORT.md'
    with (RUNS / 'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if interim and (RESULTS / 'provenance.json').exists():
            return
        existing = path.read_text()
        assert existing.count(START) == existing.count(END) == 1
        before, mid = existing.split(START)
        _, after = mid.split(END)
        updated = before + START + '\n\n' + section + '\n\n' + END + after
        temp = path.with_suffix('.md.tmp')
        temp.write_text(updated)
        temp.replace(path)


def report_available(rows):
    if (RESULTS / 'provenance.json').exists():
        return
    lines = ['### 已完成的端到端评估', '',
             '每行是一组完成全部 450 轮的检查点在一个完整划分上的结果。面内主导帧对的面外误差按符合条件的扫描等权计算，LPE 和 GPE 按全部扫描等权计算，单位为 mm。训练预算与超参数在查看这些数值之前已固定。', '',
             '| 模型 | 种子 | 划分 | 面内主导时的面外误差 | 全扫描 LPE | 全扫描 GPE | 预测／真实法向位移的扫描内标准差 |',
             '| --- | ---: | --- | ---: | ---: | ---: | ---: |']
    diagnostics = []
    completed_groups = {}
    for layout in LAYOUTS:
        for seed in SEEDS:
            folder = RUNS / layout / f'seed_{seed}' / 'dc2_net'
            roles = [role for role in ROLES if (folder / role / 'metrics.json').is_file()]
            if not roles:
                continue
            result = score_run(layout, seed, rows, roles, interim=True)
            hist_link = (folder / 'training/history.json').relative_to(ROOT)
            meta = result['provenance']
            diagnostics.append(f"| {NAMES[layout]} | {seed} | {meta['best_epoch']} | {meta['zero_train_COR_epochs']} | [训练记录](../../../{hist_link}) |")
            for role in roles:
                subgroup = [v for v in result['groups'] if v['role'] == role and v['subset'] == 'plane_dominant']
                completed_groups[role, seed, layout] = subgroup
                normal = np.mean([v['normal_pixel_mm'] for v in subgroup])
                scans = [v for v in result['full'] if v['role'] == role]
                lpe, gpe = [np.mean([v[k] for v in scans]) for k in ('LPE', 'GPE')]
                psd, tsd = [np.mean([v[k] for v in scans]) for k in ('pred_tz_scan_sd_mm', 'true_tz_scan_sd_mm')]
                link = (folder / role / 'metrics.json').relative_to(ROOT)
                lines.append(f'| {NAMES[layout]} | {seed} | [{ROLE_NAMES[role]}](../../../{link}) | {normal:.5f} | {lpe:.5f} | {gpe:.3f} | {psd:.5f} / {tsd:.5f} |')
    lines += ['', '扫描内标准差衡量模型对一条扫描内法向运动变化的响应。训练中的 COR 项会屏蔽预测或目标方差过低的分量，零损失也可能出现在预测接近常量时。下表是事后训练诊断。', '',
              '| 模型 | 种子 | 选中轮次 | 训练 COR 为零的轮数（共 450） | 来源 |',
              '| --- | ---: | ---: | ---: | --- |', *diagnostics]
    lines += ['', '归档线性头三个种子平均的面内主导面外误差为 0.09368 / 0.08980 mm（内部／外部）。头部结构的主比较使用同种子的配对差值，最终由全部九个检查点汇总。 [归档线性头分层评分](results/dc2_end_to_end/original_subgroups.json)']
    paired_rows = []
    for (role, seed, layout), candidate in completed_groups.items():
        if layout != 'geometric':
            continue
        for _, ref in CONTRASTS[:2]:
            control = completed_groups.get((role, seed, ref))
            if control is None:
                continue
            assert {(v['scan'], v['edges']) for v in candidate} == {(v['scan'], v['edges']) for v in control}
            result = summarize(candidate + control, ('role', 'subset', 'layout'), [('geometric', ref)])
            effect = result['contrasts'][0]['paired']['normal_pixel_mm']
            lo, hi = effect['ci95']
            paired_rows.append(f"| {seed} | {ROLE_NAMES[role]} | {NAMES[ref]} | {effect['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}] |")
    if paired_rows:
        lines += ['', '已完成的同种子主比较。负值表示几何双头的面外误差更低。区间仅反映该划分的受试者差异。', '',
                  '| 种子 | 划分 | 几何双头减去对照 | 面内主导时面外误差差值及 95% 区间（mm） |',
                  '| ---: | --- | --- | ---: |', *paired_rows]
    lines += ['', zero_motion_note()]
    update_report('\n'.join(lines), interim=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--archive-only', action='store_true')
    mode.add_argument('--available', action='store_true', help='Report each completed evaluation split.')
    args = parser.parse_args()
    numba.set_num_threads(min(4, numba.get_num_threads()))
    RESULTS.mkdir(exist_ok=True)
    rows = load_rows(ROLES)
    if not args.archive_only and not (RESULTS / 'zero_motion.json').is_file():
        score_zero_motion(rows)
    if args.available:
        report_available(rows)
        return
    full_rows, group_rows, provenance = [], [], {}
    for layout in ('original', *(() if args.archive_only else LAYOUTS)):
        for seed in SEEDS:
            print(f'Scoring {layout} seed {seed}', flush=True)
            result = score_run(layout, seed, rows)
            full_rows.extend(result['full'])
            group_rows.extend(result['groups'])
            provenance[f'{layout}/{seed}'] = result['provenance']
    if args.archive_only:
        write_json(RESULTS / 'original.json', summarize(full_rows, ('role', 'layout')))
        write_json(RESULTS / 'original_subgroups.json', summarize(group_rows, ('role', 'subset', 'layout')))
        return
    # Every model/seed must have identical subject, scan and edge membership.
    keys = lambda r: (r['role'], r['scan'], r['subject'], r['subset'], r['edges'])
    reference = {keys(r) for r in group_rows if r['layout'] == 'original' and r['seed'] == 0}
    for layout in NAMES:
        for seed in SEEDS:
            assert {keys(r) for r in group_rows if (r['layout'], r['seed']) == (layout, seed)} == reference
    full = summarize(full_rows, ('role', 'layout'), CONTRASTS)
    groups = summarize(group_rows, ('role', 'subset', 'layout'), CONTRASTS)
    write_csv(RESULTS / 'full_per_scan.csv', full_rows)
    write_csv(RESULTS / 'subgroups_per_scan.csv', group_rows)
    write_json(RESULTS / 'full.json', full)
    write_json(RESULTS / 'subgroups.json', groups)
    write_json(RESULTS / 'provenance.json', provenance)
    update_report(report(full, groups, group_rows, provenance))


if __name__ == '__main__':
    main()
