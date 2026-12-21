"""Score MoGLo using native inference and the full-resolution rigid evaluator."""
import argparse
import json
import hashlib

import h5py
import numpy as np
import pandas as pd
import torch

from moglo_conditional import HERE, RUNS, LAYOUTS, archive, compare
from prepare import DATA, load_rows, image_edges, sha256
from inference import Predictor
from run import scorer_for, verify_archived_score, write_json
from summarize import interval
from scoring import pixel_distances

RESULTS = HERE/'results/moglo_conditional'


def audit_training(folder, seed, epochs=4):
    manifest = DATA/'preprocessed/fairbench_v1'
    train_ids = {json.loads(line)['id'] for line in (manifest/'train.jsonl').read_text().splitlines()}
    val_ids = {json.loads(line)['id'] for line in (manifest/'val.jsonl').read_text().splitlines()}
    assert len(train_ids)==960 and len(val_ids)==120 and train_ids.isdisjoint(val_ids)
    hist = json.loads((folder/'training/history.json').read_text())
    assert len(hist)==epochs and all(row['optimizer_steps']==120 and row['train_windows']==960 for row in hist)
    assert [r['epoch'] for r in hist if 'val_selection_distance_mm' in r]==list(range(1,epochs,2))
    scans = {}
    digest = hashlib.sha256()
    prefix = hashlib.sha256()
    with (folder/'training/steps.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            if 'split' not in r:
                continue
            k = (r['epoch'], r['split'])
            scans.setdefault(k, []).extend(r['scan_ids'])
            record = json.dumps([k,r['scan_ids'],r['frame_indices']]).encode()
            digest.update(record)
            if k[0]<4:
                prefix.update(record)
    assert len(scans)==epochs+epochs//2
    for (_,split), ids in scans.items():
        expected = train_ids if split=='train' else val_ids
        assert set(ids)==expected and len(ids)==len(expected)*(1 if split=='train' else 16)
    cfg = json.loads((folder/'training/config.json').read_text())
    assert cfg['seed']==seed and cfg['lr']==1e-5
    return dict(first_four_sha256=prefix.hexdigest(),sample_order_sha256=digest.hexdigest(), parameters=cfg['trainable_parameters'],
                selected_epoch=1+min((r for r in hist if 'val_selection_distance_mm' in r),
                                     key=lambda r:r['val_selection_distance_mm'])['epoch'],
                best_sha256=sha256(folder/'training/best.pt'),initial_sha256=sha256(archive(seed)/'training/best.pt'))


def evaluate(layout,seed):
    torch.set_num_threads(2)
    folder = RUNS/layout/f'seed_{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    baseline = layout=='archive'
    if baseline:
        refs = {role:{r['scan_id']:r for r in map(json.loads,(archive(seed)/role/'per_scan.jsonl').read_text().splitlines())}
                for role in compare.ROLES}
    else:
        write_json(folder/'audit.json',audit_training(folder,seed))
        predictor = Predictor(folder/'training/best.pt',device='cuda',method='moglo_net')
    for i,row in enumerate(load_rows(compare.ROLES),1):
        out = folder/'scores'/row['role']/(row['id']+'.json')
        if out.exists():
            continue
        if baseline:
            with np.load(archive(seed)/row['role']/row['id']/'prediction.npz') as data:
                pose = data['tool_global']
        else:
            with h5py.File(DATA/row['frames_path']) as f:
                pose = predictor.predict_scan(f['frames'][:], DATA/'calib_matrix.csv').tool_global.cpu().numpy()
        with h5py.File(DATA/row['tforms_path']) as f:
            truth_pose = f['tforms'][:].astype(np.float64)
        edges, truth = image_edges(pose), image_edges(truth_pose)
        pixels = compare.component_pixels(edges,truth)
        scorer = scorer_for(row,{'truth':truth_pose})
        metric = scorer.metrics(pose)
        # The MoGLo float32 window conjugation can leave a small non-unit
        # homogeneous last row. Match the official displacement implementation.
        def local_displacements(tool):
            g = scorer.prediction(tool).image_global()
            return (torch.linalg.inv(g[:-1])[:, :3, :3] @ (g[1:]-g[:-1])[:, :3]).numpy()
        diff = local_displacements(torch.from_numpy(pose))-local_displacements(scorer.truth)
        metric['LPE'] = pixel_distances(diff,480,640).mean()
        if baseline:
            verify_archived_score(row,metric,refs)
        common = dict(layout=layout,seed=seed,role=row['role'],scan=row['id'],subject=row['subject'])
        records = [dict(**common,subset='all',**metric,**compare.measures(edges,truth,pixels=pixels))]
        records += compare.subgroup_records(row,layout,seed,edges,truth,pixels=pixels)
        out.parent.mkdir(parents=True,exist_ok=True)
        tmp = out.with_suffix('.tmp')
        write_json(tmp,records)
        tmp.replace(out)
        if i%24==0:
            print(f'{layout} seed {seed} {i}/192',flush=True)


def summarize():
    rows = load_rows(compare.ROLES)
    records, audits = [], {}
    for seed in range(3):
        for layout in ('archive',*LAYOUTS):
            folder = RUNS/layout/f'seed_{seed}'
            if layout!='archive':
                audits[seed,layout]=json.loads((folder/'audit.json').read_text())
            for r in rows:
                piece = json.loads((folder/'scores'/r['role']/(r['id']+'.json')).read_text())
                assert all(x['seed']==seed and x['layout']==layout and x['scan']==r['id'] for x in piece)
                records.extend(piece)
        assert len({audits[seed,k]['sample_order_sha256'] for k in LAYOUTS})==1
        assert len({audits[seed,k]['initial_sha256'] for k in LAYOUTS})==1
        assert audits[seed,'parallel']['parameters']==audits[seed,'conditional']['parameters']
    RESULTS.mkdir(parents=True,exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(RESULTS/'per_scan.csv',index=False)
    lines = ['## MoGLo 条件几何分解（全量扫描微调）','',
             'A 保留原版局部与全局六维读出。B、C 在两条时序支路各自的末端从同一特征独立读出中心面内与面外分量。'
             'C 在面外 MLP 的三个隐通道上加入停止梯度的标准化面内预测。两组均使用原回归系数的一阶中心换算作为线性初始化，加零初始化的非线性残差；正式前向用精确旋转将中心位移换回原点位移。'
             'B 和 C 的可训练参数量相等。原损失、五帧窗口拼接、双头平均及选模规则共用。','',
             '三个种子各自使用相应的已复现权重。每组端到端微调 4 轮，每轮 960 条训练扫描各采一个五帧窗口，'
             '每次运行共 480 次 Adam 更新，学习率 1e-5。第 2、4 轮各在 120 条验证扫描的 16 个固定窗口选模，指标为首边四角点误差。'
             '已核对同种子三组训练/验证帧索引和样本顺序；原始未微调结果由归档轨迹重新评分。','',
             '| 划分 | 指标 | 未微调 | A 原版微调 | B 并行 | C 条件 | C−B 受试者配对均值 [95% 区间] |',
             '|---|---|---:|---:|---:|---:|---:|']
    stats = []
    for role,label in zip(compare.ROLES,('内部','外部'),strict=True):
        for subset,key,title in [('all','GPE','整扫描 GPE mm'),('all','LPE','整扫描 LPE mm'),
                                 ('plane_dominant','normal_pixel_mm','面内主导时面外像素误差 mm'),
                                 ('normal_dominant','normal_pixel_mm','面外主导时面外像素误差 mm'),
                                 ('normal_dominant','amplitude_mm','面外主导时法向幅值 MAE mm'),
                                 ('normal_dominant','tilt_deg','面外主导时倾转误差 °'),
                                 ('normal_dominant','sign_fraction','面外主导时符号正确率')]:
            part=df.query('role==@role and subset==@subset')
            if key=='sign_fraction':
                part=part[part.sign_count>0]
            wide=part.pivot(index=['subject','scan','seed'],columns='layout',values=key)
            assert np.isfinite(wide).all().all()
            if subset=='all':
                assert len(wide)==(120 if role=='internal_test' else 72)*3
            result=dict(role=role,subset=subset,key=key,scans=len(wide)//3,means=wide.mean().to_dict(),contrasts={})
            for test,ref in [('conditional','parallel'),('conditional','original'),('parallel','original'),('conditional','archive')]:
                diff=wide[test]-wide[ref]
                effect=interval(diff.groupby(level='subject').mean().to_numpy())
                result['contrasts'][test+' minus '+ref]=dict(**effect,by_seed=diff.groupby(level='seed').mean().to_dict())
            stats.append(result)
            effect=result['contrasts']['conditional minus parallel']
            lo,hi=effect['ci95']
            means=' | '.join(f'{wide[k].mean():.5f}' for k in ('archive',*LAYOUTS))
            lines.append(f"| {label} | {title} | {means} | {effect['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}] |")
    write_json(RESULTS/'summary.json',stats)
    write_json(RESULTS/'provenance.json',[dict(seed=k[0],layout=k[1],**v) for k,v in audits.items()])
    lines.extend(['','### 条件输入相对原版的增量','',
                  '表中为 C 减去对照的扫描等权平均差值，单位 mm。种子列为每个种子上 C 减 B 的差值。','',
                  '| 划分 | 指标 | C−B | C−A | C−未微调 | C−B 种子 0 / 1 / 2 |',
                  '|---|---|---:|---:|---:|---:|'])
    for r in stats:
        if (r['subset'],r['key']) not in {('plane_dominant','normal_pixel_mm'),('all','LPE'),('all','GPE')}:
            continue
        means=r['means']
        versus=[means['conditional']-means[k] for k in ('parallel','original','archive')]
        by_seed=r['contrasts']['conditional minus parallel']['by_seed']
        numbers=' | '.join(f'{v:+.5f}' for v in versus)
        per_seed=' / '.join(f'{by_seed[k]:+.5f}' for k in range(3))
        label={'internal_test':'内部','external_val':'外部'}[r['role']]
        key='面内主导 · 面外像素误差' if r['subset']=='plane_dominant' else r['key']
        lines.append(f'| {label} | {key} | {numbers} | {per_seed} |')
    lines.extend(['','原版微调 A 在两个划分上均取得最低的三种子平均 GPE。'
                  'C 相对 B 的全局误差在内部略降、外部略升；在预先关注的面内主导帧对上，两个划分的面外像素误差均略升。'
                  '面外主导时 C 相比 B 的法向幅值 MAE 在两个划分都略低，差值约 0.00005 mm。'
                  '在这次四轮配对微调中，条件连接没有带来预期的目标子集与整段重建收益。','',
                  '表中先按扫描与种子取均值，区间按受试者配对重采样；内部 5 人、外部 3 人。'
                  '两个划分已用于过往实验。各指标相对 A 和未微调原版的区间、逐种子差值见配对数据。','',
                  '[逐扫描结果](results/moglo_conditional/per_scan.csv) · [配对差值](results/moglo_conditional/summary.json) · '
                  '[检查点与训练审计](results/moglo_conditional/provenance.json)',''])
    report=HERE/'REPORT.md'
    txt=report.read_text()
    start,end='<!-- moglo-conditional:start -->','<!-- moglo-conditional:end -->'
    block=start+'\n\n'+'\n'.join(lines)+'\n'+end
    if start in txt:
        txt=txt[:txt.index(start)]+block+txt[txt.index(end)+len(end):]
    else:
        txt=txt.replace('## 数据与对照',block+'\n\n## 数据与对照',1)
    assert block in txt
    report.write_text(txt)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('archive','report'))
    args=parser.parse_args()
    if args.stage=='report':
        summarize()
    else:
        for seed in range(3):
            evaluate('archive',seed)
