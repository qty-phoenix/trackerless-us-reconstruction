"""Natural-motion correspondence diagnostics and paired validation report."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from moglo_conditional import HERE, compare
from moglo_mask_probe import RUNS as PREVIOUS
from moglo_local_match import RUNS, VARIANTS
from inference import Predictor
from prepare import CALIB, DATA, image_edges, load_rows
from run import write_json
from summarize import interval

METHODS=('pose','masked',*VARIANTS)
NAMES=dict(pose='无辅助',masked='遮挡',dual='双向',warp='平移监督',dual_warp='双向＋平移')
OUTPUT=HERE/'results/moglo_local_match'


def folder(layout,seed):
    return (PREVIOUS if layout in ('pose','masked') else RUNS)/layout/f'seed_{seed}'


@torch.inference_mode()
def natural(layout,seed, *, runs=None):
    directory=folder(layout,seed) if runs is None else runs/layout/f'seed_{seed}'
    predictor=Predictor(directory/'training/best.pt',device='cuda',method='moglo_net')
    model=predictor.model.eval()
    cache=Path(predictor.config['frame_cache'])/'frames'
    pixel=CALIB['pixel_to_mm'].diagonal()[:2]
    spatial=CALIB['image_mm_to_tool']
    for row in load_rows(('val',)):
        out=(runs or RUNS)/'geometry'/layout/f'seed_{seed}'/(row['id']+'.json')
        if out.exists():
            continue
        images=np.load(cache/(row['id']+'.npy'),mmap_mode='r')
        ids=np.linspace(0,len(images)-2,16).round().astype(int)
        frames=torch.from_numpy(images[(ids[:,None]+[0,1]).flatten()]).cuda().float()[:,None]/255
        fmap=model.shallow(frames)
        left,right=fmap[::2],fmap[1::2]
        matcher=model.matcher
        query,values,loc,_=matcher.tokens(left,right)
        agreement = None
        if hasattr(matcher, 'evidence'):
            weights, agreement = matcher.evidence(left,right,query,loc)
            agreement = agreement.cpu().numpy()
        else:
            weights,_=matcher.distribution(left,right,query,values,loc)
        offsets=matcher.offsets_yx.flip(-1).float()*4
        expected=(weights@offsets).cpu().numpy()
        peak=offsets[weights.argmax(-1)].cpu().numpy()
        x,y=4*(loc%left.shape[-1]),4*(loc//left.shape[-1])
        h,w=frames.shape[-2:]
        tissue=((F.avg_pool2d(frames[::2],9,1,4)[:,0,y,x]>10/255)
                &(y>=16)&(x>=16)&(y<h-16)&(x<w-16)).cpu().numpy()
        with h5py.File(DATA/row['tforms_path']) as f:
            poses=f['tforms'][:].astype(np.float64)
        groups=compare.motion_groups(image_edges(poses)[ids])
        xy=torch.stack((x,y),1).cpu().numpy()
        xy_mm=((xy+.5)*4+.5)*pixel
        pts=np.column_stack((xy_mm,np.zeros(len(xy)),np.ones(len(xy))))
        relative=np.linalg.solve(poses[ids+1]@spatial,poses[ids]@spatial)
        # Orthogonal projection into next image plane, measured in resized input pixels.
        delta=((relative@pts.T).transpose(0,2,1)[:,:,:2]-xy_mm)/(pixel*4)
        record=dict(scan=row['id'],subject=row['subject'],seed=seed,layout=layout)
        take=tissue & groups['plane_dominant'][:,None]
        record['tokens']=int(take.sum())
        if take.any() and agreement is not None:
            error = np.linalg.norm(delta[take]-expected[take], axis=-1)
            confidence = agreement[take]
            order = confidence.argsort()
            count = max(1, len(order)//4)
            for name, indices in [('low',order[:count]), ('high',order[-count:])]:
                record[name+'_agreement'] = float(confidence[indices].mean())
                record[name+'_epe'] = float(error[indices].mean())
        if take.any():
            for label,prediction in [('expectation',expected),('argmax',peak),('stationary',0.)]:
                record[label]=float(np.linalg.norm(delta[take]-(prediction[take] if isinstance(prediction,np.ndarray) else prediction),axis=-1).mean())
        out.parent.mkdir(exist_ok=True,parents=True)
        tmp=out.with_suffix('.tmp')
        write_json(tmp,record)
        tmp.replace(out)
    print(f'Geometry probe complete for {layout} seed {seed}',flush=True)


def report():
    rows=load_rows(('val',))
    records=[]
    audits={}
    for seed in range(3):
        for layout in METHODS:
            directory=folder(layout,seed)
            audits[seed,layout]=json.loads((directory/'audit.json').read_text())
            for row in rows:
                geom=json.loads((RUNS/'geometry'/layout/f'seed_{seed}'/(row['id']+'.json')).read_text())
                raw=json.loads((directory/'validation'/(row['id']+'.json')).read_text())
                for field in ['seed','layout','scan','subject']:
                    assert geom[field]==raw[field]
                assert raw['scan']==row['id'] and raw['layout']==layout and raw['seed']==seed
                records.append(raw|geom)
        for field in ('parameters','sample_order_sha256','initial_sha256'):
            assert len({audits[seed,k][field] for k in METHODS})==1
    OUTPUT.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(records)
    df.to_csv(OUTPUT/'per_scan.csv',index=False)
    stats={}
    lines=['## MoGLo 局部对应分支：双向匹配与合成平移监督','',
           '在同一 5×5 候选邻域、共享投影、匹配后变化特征和统一六维头上做 2×2 对照，遮挡复原组作额外参照。'
           '双向组对每个源位置算候选概率，同时让每个候选在其邻域内的所有源位置之间竞争；两向概率相乘，再按候选归一化。'
           '平移组从每个训练窗口取第一帧，生成水平与垂直分量各均匀分布于 ±6 输入像素的已知平移副本；'
           '在有效组织内以双线性软标签和交叉熵监督 25 个偏移概率，损失权重 0.1。合成副本只参加辅助任务，原五帧轨迹标签保持有效。'
           '全部模型共用三个起点、全量训练划分（960 条扫描，每轮一窗口/扫描）、4 轮微调与相同选模规则。'
           '参考思路：[LoFTR 的 dual-softmax](https://openaccess.thecvf.com/content/CVPR2021/html/Sun_LoFTR_Detector-Free_Local_Feature_Matching_With_Transformers_CVPR_2021_paper.html) · '
           '[合成几何变换监督](https://openaccess.thecvf.com/content_cvpr_2017/html/Rocco_Convolutional_Neural_Network_CVPR_2017_paper.html)。','',
           '所有数字来自选模集的 5 名受试者、120 条完整扫描，均对 3 个种子取均值。'
           '合成跟随测试在真实相邻参考帧上施加 ±4 像素轴向平移，比较扰动前后峰位移。'
           '自然扫查诊断使用每扫描 16 个均匀抽取的相邻帧对，仅统计面内主导帧对的有效组织锚点。'
           '参考位移由标定位姿将当前点变换到下一切面后作正交投影，单位为 120×160 图像的像素；这是刚性投影代理，缺少组织点的真实逐点对应。'
           '期望位移保留亚像素信息，argmax 输出的网格步长为 4 像素。位姿分数在完整扫描上计算。','',
           '| 指标 | 无辅助 | 遮挡 | 双向 | 平移监督 | 双向＋平移 |','|---|---:|---:|---:|---:|---:|']
    for key,label in [('GPE','整扫描 GPE mm ↓'),('LPE','相邻 LPE mm ↓'),
                      ('plane_dominant_normal_mm','面内主导 · 面外误差 mm ↓'),
                      ('normal_dominant_normal_mm','面外主导 · 面外误差 mm ↓'),
                      ('clean_shift_epe','人工平移峰位移 EPE px ↓'),('clean_shift_exact','人工平移峰位移完全正确率 ↑'),
                      ('expectation','自然投影位移 EPE（期望）px ↓'),('argmax','自然投影位移 EPE（峰值）px ↓'),
                      ('stationary','自然投影位移 EPE（零位移）px ↓'),
                      ('fixed_shuffle_gap','遮挡查询正确减错配余弦 ↑')]:
        w=df.pivot(index=['subject','scan','seed'],columns='layout',values=key)
        assert (w.isna().sum(axis=1).isin([0,len(METHODS)])).all()
        w=w.dropna()
        if key not in ['expectation','argmax','stationary','plane_dominant_normal_mm','normal_dominant_normal_mm']:
            assert len(w)==360
        result=dict(means=w.mean().to_dict(),scans=len(w)//3,comparisons={})
        for layout,ref in [('masked','pose'),('dual','pose'),('warp','pose'),('dual_warp','pose'),
                           ('dual_warp','dual'),('dual_warp','warp'),('dual_warp','masked')]:
            delta=w[layout]-w[ref]
            result['comparisons'][layout+' minus '+ref]=dict(
                **interval(delta.groupby(level='subject').mean().to_numpy()),
                by_seed=delta.groupby(level='seed').mean().to_dict())
        stats[key]=result
        lines.append('| '+label+' | '+' | '.join(f'{w[k].mean():.5f}' for k in METHODS)+' |')
    write_json(OUTPUT/'summary.json',stats)
    write_json(OUTPUT/'provenance.json',[dict(seed=s,layout=k,**audit) for (s,k),audit in audits.items()])
    lines+=['','平移监督在三个种子上均降低人工平移峰位移误差，和双向匹配组合后，'
            '自然投影位移的期望误差也在三个种子均低于无辅助组。自然位移按零位移预测时误差仅 0.343 像素，'
            '现有最优组合仍为 1.040 像素。这个量级差提示下一轮应检验小位移的亚像素定位。'
            '三种新增方法的平均 GPE 和 LPE 均未低于无辅助组。单用双向匹配的 GPE 差值仅 +0.0023 mm；'
            '平移监督与组合分别增加约 0.608 和 0.438 mm。本次结果支持匹配分布对已知位移更敏感，'
            '尚未支持整扫描重建收益。','',
            '[逐扫描数据](results/moglo_local_match/per_scan.csv) · [受试者配对区间与逐种子差值](results/moglo_local_match/summary.json) · [匹配与平移监督实现](../../../baselines/moglo_net/local_matching.py)','']
    path=HERE/'REPORT.md'
    text=path.read_text()
    start,end='<!-- moglo-local:start -->','<!-- moglo-local:end -->'
    block=start+'\n\n'+'\n'.join(lines)+'\n'+end
    if start in text:
        text=text[:text.index(start)]+block+text[text.index(end)+len(end):]
    else:
        text=text.replace('## 数据与对照',block+'\n\n## 数据与对照',1)
    assert block in text
    path.write_text(text)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('geometry','report'))
    p.add_argument('--lane',type=int,choices=(0,1))
    args=p.parse_args()
    if args.stage=='report':
        report()
    else:
        torch.set_num_threads(2)
        jobs=[(layout,seed) for seed in range(3) for layout in METHODS]
        for layout,seed in jobs[args.lane::2]:
            natural(layout,seed)
