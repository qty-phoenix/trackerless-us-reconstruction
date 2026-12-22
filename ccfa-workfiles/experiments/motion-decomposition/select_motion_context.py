"""Lock one candidate on validation before scoring the two remaining splits."""
from motion_context_cache import extract, rows
from score_motion_context import main, OUT, write_json, torch, predict, load, chain, matrices, DATA, np, h5py
from predict_motion_context import reconstruct, BASIS
import json


def select():
    names=['pair','latent','long','wide','local']
    main(names)
    results=json.loads((OUT/'summary.json').read_text())
    def score(n):
        return results['LPE']['means'][n]+.003*results['GPE']['means'][n]
    best=min(names,key=score)
    lock=OUT/'selected.json'
    selected=dict(name=best,model=json.loads((OUT/'models.json').read_text())[best],
                  metric='LPE + 0.003 GPE')
    if lock.exists() and json.loads(lock.read_text())!=selected:
        raise RuntimeError('Selection already locked')
    write_json(lock,selected)
    print('locked',selected,flush=True)
    subjects=set()
    for split in ('train','val','internal_test','external_val'):
        group={r['subject'] for r in rows(split)}
        assert subjects.isdisjoint(group)
        subjects.update(group)
    sample=load('val',labels=False)[:1]
    x=predict(sample,best)[0][0]
    expected=BASIS@chain(matrices(x))@np.linalg.inv(BASIS)
    with h5py.File(DATA/sample[0][0]['frames_path']) as f:
        predicted=reconstruct(f['frames'],best)
    print('image only verification',np.abs(expected-predicted[1:]).max(),flush=True)
    np.testing.assert_allclose(expected,predicted[1:],atol=.001,rtol=1e-5)
    for split in ('internal_test','external_val'):
        extract((split,))
        main([best],split)


if __name__=='__main__':
    select()
