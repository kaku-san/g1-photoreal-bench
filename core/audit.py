"""Offline audit. No controller calls, privileged task scores or model outputs."""
import csv,json,importlib
from pathlib import Path
import numpy as np
from core.record import sha,dump

def score(folder,write=False):
    folder=Path(folder)
    paths=['trajectories.npz','meta.json']
    paths += [x for x in ('observations.jsonl','observations.zip','decisions.jsonl') if (folder/x).exists()]
    hashes={f:sha(folder/f) for f in paths}
    result=folder/'results.json'
    if result.exists() and json.loads(result.read_text())['hashes']!=hashes: raise ValueError(f'evidence changed in {folder}')
    meta=json.loads((folder/'meta.json').read_text())
    assert meta['world'] in ('cafe','warehouse','server_rack','mystery')
    assert meta['equality_count']==0 and meta['hz']==600
    with np.load(folder/'trajectories.npz',allow_pickle=False) as a:
        n=len(a['watch_xpos'])
        assert n>0 and len(a['time'])==(n+9)//10 and np.allclose(np.diff(a['time']),1/60)
        for name in ('xpos','xquat','contacts','sensors','qpos','qvel','ctrl','watch_xpos','watch_xquat','watch_wrench'):
            assert np.isfinite(a[name]).all(),name
        c=a['contacts']
        assert not len(c) or (c[:,0].min()>=0 and c[:,0].max()<n and (np.diff(c[:,0])>=0).all())
        mod=importlib.import_module('worlds.'+meta['world']+'.audit')
        verdict=mod.audit_trial(a,meta)
        out=dict(verdict,world=meta['world'],mode=meta['mode'],seed=meta['seed'],steps=n,
          sha256=hashes['trajectories.npz'],hashes=hashes)
    assert isinstance(out['verified'],(bool,np.bool_))
    if write:
        dump(result,out)
        with (folder/'audit.csv').open('w') as f:
            row={k:v for k,v in out.items() if not isinstance(v,(list,dict))}
            w=csv.DictWriter(f,list(row),lineterminator='\n')
            w.writeheader();w.writerow(row)
    return out
if __name__=='__main__':
    import sys
    for path in sys.argv[1:]:
        print(path,score(path,write=True)['verified'])
