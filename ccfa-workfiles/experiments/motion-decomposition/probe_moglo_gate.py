"""Measure whether C2 matching evidence is predictive of relative motion on held-out scans."""
import json
import numpy as np
import torch
from scipy.stats import spearmanr
from score_moglo_supervision import DATA, OUT, RUNS, Predictor, compare, image_edges, write_json

DEST = OUT.parent/'moglo_gate'
CACHE = DATA/'preprocessed/two_frame_cnn_fairbench_120x160'


@torch.inference_mode()
def collect(seed, split):
    path = DEST/f'{split}_{seed}.npz'
    if path.exists():
        return np.load(path)['pairs']
    model = Predictor(RUNS/f'C2/seed_{seed}/training/best.pt',device='cpu',method='moglo_net').model.eval()
    matcher = model.matcher
    rows = []
    manifest = DATA/f'preprocessed/fairbench_v1/{split}.jsonl'
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        file = row['id']+'.npy'
        x = np.load(CACHE/'frames'/file,mmap_mode='r')
        y = np.load(CACHE/'tforms'/file)
        idx = np.linspace(0,len(x)-2,8,dtype=int)
        pairs = torch.from_numpy(x[np.stack([idx,idx+1],axis=1)]).float()/255.
        left,right = model.shallow(pairs.reshape(-1,1,120,160)).unflatten(0,(8,2)).unbind(1)
        q,c,loc,_ = matcher.tokens(left,right)
        w,a = matcher.evidence(left,right,q,loc)
        ref = (w.unsqueeze(-1)*c).sum(2)
        residual = (q-ref).norm(dim=-1)/(q.norm(dim=-1)+ref.norm(dim=-1)+1e-6)
        edge = image_edges(y.astype(np.float64))[idx]
        t,n = compare.component_pixels(np.broadcast_to(np.eye(4),edge.shape),edge,native=False)
        rows.append(np.column_stack([a.mean(1),residual.mean(1),t,n,np.full(len(idx),int(row['subject']))]))
    pairs = np.concatenate(rows)
    np.savez_compressed(path,pairs=pairs)
    return pairs


def probe(seed):
    train = collect(seed,'train')
    val = collect(seed,'val')
    def ratio(x):
        return (x[:,2]-x[:,3])/(x[:,2]+x[:,3]+1e-6)
    coef = np.linalg.lstsq(np.column_stack([train[:,:2],np.ones(len(train))]),ratio(train),rcond=None)[0]
    score = val[:,:2]@coef[:2]+coef[-1]
    target = ratio(val)
    stats = dict(coef=coef.tolist(),train=len(train),val=len(val),
                 train_mean=train[:,:2].mean(0).tolist(),train_sd=train[:,:2].std(0).tolist())
    for name,values in [('agreement',val[:,0]),('residual',val[:,1]),('linear',score)]:
        stats[name] = dict(rho=float(spearmanr(values,target).statistic),
                           by_subject=[float(spearmanr(values[val[:,4]==i],target[val[:,4]==i]).statistic)
                                       for i in np.unique(val[:,4])])
    write_json(DEST/f'probe_{seed}.json',stats)
    print(seed,stats,flush=True)


if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    for seed in range(3):
        probe(seed)
