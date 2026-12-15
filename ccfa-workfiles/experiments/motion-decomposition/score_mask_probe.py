"""Paired reference shuffling, known reference shifts, and unmasked validation poses."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from moglo_mask_probe import RUNS, archive
from moglo_conditional import HERE, compare
from score_moglo_conditional import audit_training
from prepare import DATA, load_rows, image_edges
from run import scorer_for, write_json
from inference import Predictor
from summarize import interval
from scoring import pixel_distances


def shift_image(image, dy, dx):
    result = torch.zeros_like(image)
    h,w=image.shape[-2:]
    result[...,max(dy,0):min(h,h+dy),max(dx,0):min(w,w+dx)] = image[
        ...,max(-dy,0):min(h,h-dy),max(-dx,0):min(w,w-dx)]
    return result


def similarity(value, target):
    return F.cosine_similarity(value.float(),target.float(),dim=-1)


@torch.inference_mode()
def probe(model, teacher, images, key):
    matcher = model.matcher
    first, ref = images[::2], images[1::2]
    left = model.shallow(first)
    right = model.shallow(ref)
    q,candidates,loc,_ = matcher.tokens(left,right)
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],'little')
    rng = torch.Generator(device='cpu').manual_seed(seed)
    order = torch.rand(q.shape[:2],generator=rng).argsort(1)[:,:int(q.shape[1]*.1)]
    mask = torch.zeros(q.shape[:2],dtype=torch.bool).scatter_(1,order,True).to(q.device)
    ctx = matcher.masked_query(left,loc,mask)
    h,w=first.shape[-2:]
    y,x=(loc//left.shape[-1])*4,(loc%left.shape[-1])*4
    # Restrict diagnostics to bright tissue patches and avoid synthetic image borders.
    brightness=F.avg_pool2d(first,9,1,4)[:,0,y,x]
    valid=(brightness>10/255)&(y>=16)&(x>=16)&(y<h-16)&(x<w-16)
    chosen=mask & valid
    if not chosen.any():
        raise ValueError(f'No evaluable mask for {key}')
    masked_query=torch.where(mask[...,None],ctx,q)
    weights,val=matcher.distribution(left,right,masked_query,candidates,loc)
    distant=right.roll(len(right)//2,0)
    _,other,_,_=matcher.tokens(left,distant)
    shuffled,other_val=matcher.distribution(left,distant,masked_query,other,loc)
    # Use an identical frozen target space for A and B within each seed.
    tl,tr=teacher(first),teacher(ref)
    fixed,real,_,_=matcher.tokens(tl,tr)
    wrong=real.roll(len(right)//2,0)
    ts=(weights[...,None]*real).sum(2)
    ss=(shuffled[...,None]*wrong).sum(2)

    def avg(x,which):
        return x[which].float().mean().item()

    direct=similarity(val,q)
    perm=similarity(other_val,q)
    clean_w,_=matcher.distribution(left,right,q,candidates,loc)
    result=dict(masked_tokens=int(chosen.sum()), real_cos=avg(direct,chosen),
                shuffled_cos=avg(perm,chosen),shuffle_gap=avg(direct-perm,chosen),
                fixed_real_cos=avg(similarity(ts,fixed),chosen),
                fixed_shuffled_cos=avg(similarity(ss,fixed),chosen),
                fixed_copy_cos=avg(similarity(real[:,:,12],fixed),chosen))
    result['fixed_shuffle_gap']=result['fixed_real_cos']-result['fixed_shuffled_cos']
    result['fixed_match_gain']=result['fixed_real_cos']-result['fixed_copy_cos']
    # Perturb the actual adjacent reference before feature extraction. One feature
    # step is four input pixels. Constant index bounds stay identical in every run.
    errors={'masked':[],'clean':[]}
    hits={'masked':[],'clean':[]}
    for dy,dx in ((0,4),(0,-4),(4,0),(-4,0)):
        shifted=model.shallow(shift_image(ref,dy,dx))
        _,cand,_,_=matcher.tokens(left,shifted)
        displacement=q.new_tensor([dy,dx])
        for tag,query,base_w,take in [('masked',masked_query,weights,chosen),('clean',q,clean_w,valid)]:
            new_w,_=matcher.distribution(left,shifted,query,cand,loc)
            delta=4*(matcher.offsets_yx[new_w.argmax(-1)]-matcher.offsets_yx[base_w.argmax(-1)])
            error=torch.linalg.vector_norm(delta-displacement,dim=-1)
            errors[tag].append(avg(error,take))
            hits[tag].append(avg(error==0,take))
    for tag in errors:
        result[tag+'_shift_epe']=float(np.mean(errors[tag]))
        result[tag+'_shift_exact']=float(np.mean(hits[tag]))
    return result


def evaluate(layout,seed, *, runs=RUNS):
    torch.set_num_threads(2)
    folder=runs/layout/f'seed_{seed}'
    write_json(folder/'audit.json',audit_training(folder,seed))
    predictor=Predictor(folder/'training/best.pt',device='cuda',method='moglo_net')
    teacher=Predictor(archive(seed)/'training/best.pt',device='cuda',method='moglo_net').model.shallow.eval()
    cache=Path(predictor.config['frame_cache'])/'frames'
    for i,row in enumerate(load_rows(('val',)),1):
        path=folder/'validation'/(row['id']+'.json')
        if path.exists():
            continue
        reduced=np.load(cache/(row['id']+'.npy'),mmap_mode='r')
        ids=np.linspace(0,len(reduced)-2,16).round().astype(int)
        idx=(ids[:,None]+[0,1]).flatten()
        images=torch.from_numpy(reduced[idx]).cuda().float().unsqueeze(1)/255
        rec=probe(predictor.model,teacher,images,row['id'])
        with h5py.File(DATA/row['frames_path']) as f:
            pose=predictor.predict_scan(f['frames'][:],DATA/'calib_matrix.csv').tool_global.cpu().numpy()
        with h5py.File(DATA/row['tforms_path']) as f:
            target=f['tforms'][:].astype(np.float64)
        scorer=scorer_for(row,{'truth':target})
        metric=scorer.metrics(pose)
        def local(tool):
            g=scorer.prediction(tool).image_global()
            return (torch.linalg.inv(g[:-1])[:,:3,:3]@(g[1:]-g[:-1])[:,:3]).numpy()
        metric['LPE']=pixel_distances(local(torch.from_numpy(pose))-local(scorer.truth),480,640).mean()
        truth=image_edges(target)
        pred=image_edges(pose)
        groups=compare.motion_groups(truth)
        _,normal=compare.component_pixels(pred,truth)
        for name,which in groups.items():
            if which.sum()>=5:
                metric[name+'_normal_mm']=float(normal[which].mean())
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp')
        write_json(tmp,dict(scan=row['id'],subject=row['subject'],seed=seed,layout=layout,**rec,**metric))
        tmp.replace(path)
        if i%24==0:
            print(f'{layout} {seed} validation {i}/120',flush=True)


def report():
    out=HERE/'results/moglo_mask_probe'
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    for seed in range(3):
        audits=[]
        for layout in ('pose','masked'):
            folder=RUNS/layout/f'seed_{seed}'
            audits.append(json.loads((folder/'audit.json').read_text()))
            for row in load_rows(('val',)):
                record=json.loads((folder/'validation'/(row['id']+'.json')).read_text())
                assert (record['scan'],record['seed'],record['layout'])==(row['id'],seed,layout)
                records.append(record)
        for key in ['parameters','sample_order_sha256','initial_sha256']:
            assert audits[0][key]==audits[1][key]
    df=pd.DataFrame(records)
    df.to_csv(out/'per_scan.csv',index=False)
    stats={}
    lines=['## MoGLo 跨帧遮挡复原验证','',
           '同种子从同一 MoGLo 检查点初始化；局部、全局 LSTM 输出拼接后共用一个六维线性头，初值对应原双头平均。'
           '同一可微匹配器在共享浅层特征上按 5×5 邻域计算 25 个候选权重，拼接其加权参考特征与查询特征的差值，'
           '经零初始化的投影加入原空间前端。训练与推理的位姿路径均使用完整图像。仅 B 组额外遮挡每帧 63 个查询锚点中的 6 个，'
           '从周围可见特征形成查询，只用参考帧候选值复原被遮挡的特征；干净目标停止梯度。余弦损失权重 0.1。','',
           '全量训练划分每轮 960 个五帧窗口，微调 4 轮，种子 0、1、2。按第 2、4 轮首边四角点误差选模。'
           '在同一选模划分 5 名受试者、120 条完整扫描评估，不作独立泛化结论。每条扫描均匀取 16 个真实相邻帧对，'
           '错配参考取同一扫描采样序列循环错开 8 个位置。平移施加在 120×160 输入图像上，每个方向 4 像素；'
           '统计内区有亮度的查询位置，掩码检查使用两组同一随机位置。EPE 为预测匹配峰移动量与已知平移的欧氏距离；'
           '峰始终不动的 EPE 为 4 像素。固定特征指标使用同种子原版冻结浅层特征作为共同目标和值。','',
           '| 选模集指标 | A 无辅助 | B 有辅助 | B−A 受试者均值 [95% 区间] |','|---|---:|---:|---:|']
    for k,label in [('fixed_real_cos','正确参考复原余弦，固定特征'),('fixed_shuffled_cos','错配参考复原余弦，固定特征'),
                    ('fixed_shuffle_gap','正确减错配余弦，固定特征'),('fixed_match_gain','正确参考匹配减同坐标复制，固定特征'),
                    ('shuffle_gap','正确减错配余弦，各自特征'),('masked_shift_epe','遮挡查询平移 EPE，像素'),
                    ('masked_shift_exact','遮挡查询峰位移完全正确率'),('clean_shift_epe','推理查询平移 EPE，像素'),
                    ('clean_shift_exact','推理查询峰位移完全正确率'),('GPE','整扫描 GPE，mm'),('LPE','整扫描 LPE，mm'),
                    ('plane_dominant_normal_mm','面内主导时面外误差，mm'),('normal_dominant_normal_mm','面外主导时面外误差，mm')]:
        wide=df.pivot(index=['subject','scan','seed'],columns='layout',values=k)
        assert (wide.isna().pose==wide.isna().masked).all()
        wide=wide.dropna()
        if k not in ['plane_dominant_normal_mm','normal_dominant_normal_mm']:
            assert len(wide)==360
        d=wide.masked-wide.pose
        e=interval(d.groupby(level='subject').mean().to_numpy())
        stats[k]=dict(means=wide.mean().to_dict(),paired=e,by_seed=d.groupby(level='seed').mean().to_dict())
        lo,hi=e['ci95']
        lines.append(f"| {label} | {wide.pose.mean():.6f} | {wide.masked.mean():.6f} | {e['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}] |")
    write_json(out/'summary.json',stats)
    lines+=['','三个种子的无掩码平移 EPE 都下降，合并均值下降 0.051 像素。遮挡位置的平移 EPE 未改善。'
              '在固定特征空间中，B 对正确与错配参考的复原余弦均上升；正确相对错配的额外优势只有 0.000864。'
              '直接取相邻帧同坐标特征的余弦约 0.8885，高于两组的遮挡复原结果。'
              '因此已知平移下的匹配峰跟随能力有小幅改善；自然帧对中的真实逐点对应仍未知。'
              '完整扫描 GPE 与 LPE 的配对区间均跨零，当前结果不能支持重建精度提升。','',
              '[逐扫描数据](results/moglo_mask_probe/per_scan.csv) · [配对差异](results/moglo_mask_probe/summary.json) · [实现](../../../baselines/moglo_net/masked_match.py)','']
    start,end='<!-- moglo-mask:start -->','<!-- moglo-mask:end -->'
    block=start+'\n\n'+'\n'.join(lines)+'\n'+end
    path=HERE/'REPORT.md'
    text=path.read_text()
    if start in text:
        text=text[:text.index(start)]+block+text[text.index(end)+len(end):]
    else:
        text=text.replace('## 数据与对照',block+'\n\n## 数据与对照',1)
    assert block in text
    path.write_text(text)


if __name__=='__main__':
    report()
