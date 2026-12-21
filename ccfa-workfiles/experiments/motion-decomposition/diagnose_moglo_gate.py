"""Measure the feature injection and the effect of disabling G1 during inference."""
from probe_moglo_gate import CACHE, DEST
from score_moglo_supervision import Predictor, RUNS, load_rows, torch, np, write_json
from baselines.nr_rec_fus.models.rigid_pose import se3_from_vec
from torch.nn import functional as F


@torch.inference_mode()
def diagnose(seed, group='G1', dest=DEST):
    predictor = Predictor(RUNS/f'{group}/seed_{seed}/training/best.pt',device='cpu',method='moglo_net')
    model = predictor.model.eval()
    cfg = predictor.config
    scale = torch.tensor(cfg['motion_scale'])
    center = torch.tensor(cfg['image_center_mm'])
    extent = torch.tensor(cfg['image_half_extent_mm'])
    signs = torch.tensor([-1.,0.,1.])
    points = (F.pad(torch.cartesian_prod(signs,signs),(0,1))*extent+center).T
    store = {}
    def save(key):
        def capture(module,args,output):
            store[key] = output
        return capture
    model.local.register_forward_hook(save('local'))
    model.fusion.register_forward_hook(save('feature'))
    def norm(x):
        return x.flatten(1).norm(dim=1)
    def run(x, mode):
        model.matcher.gate = mode
        motion = model(x)[0].mean(1)*scale
        pose = se3_from_vec(motion)
        warped = pose[...,:3,:3]@points+pose[...,:3,3:4]
        local = store['local']
        feature = F.interpolate(store['feature'],size=local.shape[-2:],mode='bilinear',align_corners=False)
        return warped,local,model.scale_feature(local,feature)
    ratios = []
    rows = load_rows(('val',))
    for start in range(0,len(rows),4):
        inputs = []
        for row in rows[start:start+4]:
            movie = np.load(CACHE/'frames'/(row['id']+'.npy'),mmap_mode='r')
            i = (len(movie)-5)//2
            inputs.append(movie[i:i+5])
        x = torch.from_numpy(np.stack(inputs)).float()[:,:,None]/255
        on,local,feature = run(x,cfg.get('evidence_gate'))
        if cfg.get('evidence_gate'):
            off,_,plain = run(x,None)
        else:
            off,plain = on,feature
        ratios.append(torch.stack([norm(feature)/norm(local),norm(feature-plain)/norm(feature),
                                   norm(feature-plain)/norm(local),(on-off).norm(dim=-2).mean(-1).flatten()],1))
    data = torch.cat(ratios).numpy()
    assert data.shape==(480,4) and np.isfinite(data).all()
    result = {k:dict(mean=float(v.mean()),median=float(np.median(v)),p95=float(np.quantile(v,.95)))
              for k,v in zip(['feature_local','delta_feature','delta_local','point_shift_mm'],data.T)}
    if hasattr(model,'fusion_gain'):
        result['gain'] = model.fusion_gain.item()
    write_json(dest/f'diagnostic_{seed}.json',result)
    print(group,seed,result['feature_local']['mean'],flush=True)


if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    for seed in range(3):
        diagnose(seed)
