"""Reconstruct one validation scan directly from images and verify the cached trajectory."""
import json
import h5py
import numpy as np
import torch
from motion_context import load, BASIS, chain, matrices
from motion_candidates import DEST, NAMES
from screen_motion_candidates import forecast, evaluate, write_json
from score_moglo_supervision import DATA
from predict_motion_context import reconstruct


if __name__=='__main__':
    torch.set_num_threads(2)
    selection=json.loads((DEST/'selected.json').read_text())
    single=min(NAMES,key=selection['scores'].get)
    name=selection['name']
    write_json(DEST/'single.json',dict(name=single,selection='minimum validation score among individual candidates'))
    print('single',single,flush=True)
    sample=load('val',labels=False)[:1]
    row=sample[0][0]
    y=forecast(sample,name,{})[0]
    expected=BASIS@chain(matrices(y))@np.linalg.inv(BASIS)
    with h5py.File(DATA/row['frames_path']) as f:
        result=reconstruct(f['frames'],name)
    print(name,row['id'],np.max(np.abs(expected-result[1:])))
    np.testing.assert_allclose(expected,result[1:],atol=.001,rtol=1e-5)

    for role in ['internal_test','external_val']:
        import time
        deadline=time.monotonic()+240
        while not (DEST/role/'summary.json').exists():
            if time.monotonic()>deadline:
                raise TimeoutError(role)
            time.sleep(3)
        data=load(role,labels=False)
        scores=evaluate(data,forecast(data,single,{}))
        scores.to_csv(DEST/role/'single_per_scan.csv')
        print(role,single,scores[['LPE','GPE','tilt_deg']].mean().to_dict(),flush=True)
