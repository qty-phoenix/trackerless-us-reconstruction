"""Offline image-only reconstruction from a TUS-REC scan, in first-frame tool coordinates."""
import argparse
import h5py
from motion_context_cache import encode, Predictor
from motion_context import ROOT, CKPT, CENTER, BASIS, matrices, chain, torch, np, Rotation
from score_motion_context import predict
from inference import read_window


@torch.inference_mode()
def reconstruct(frames, name):
    pred=Predictor(CKPT,device='cuda',method='moglo_net')
    video=read_window(frames,0,len(frames),(120,160),'cuda',quantize=True)
    features=encode(pred,video[:,None])
    x=features['motion'].astype(float)
    x[:,:3]+=Rotation.from_rotvec(x[:,3:]).apply(CENTER)-CENTER
    data=[(None,x,None,features['cue'],features['context'])]
    from screen_motion_candidates import BLENDS, NAMES, forecast
    if name in NAMES or name in BLENDS:
        if name!='bands':
            from multiscale_evidence import multiscale
            cue=np.column_stack([features['cue'],multiscale(video[:,None]).cpu().numpy()])
            data=[(None,x,None,cue,features['context'])]
        outputs=forecast(data,name,{})
    else:
        outputs,_=predict(data,name)
    tool=BASIS@chain(matrices(outputs[0]))@np.linalg.inv(BASIS)
    return np.concatenate([np.eye(4)[None],tool])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--name',default='wide')
    args=p.parse_args()
    with h5py.File(args.input) as f:
        np.save(args.output,reconstruct(f['frames'],args.name))
