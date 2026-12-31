"""Independently check the nine follow-up trials. Never merge them into the main table."""
import hashlib,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import cv2
from core.audit import score
from core.leaderboard import write,rows,local,PAIRS
from core.record import sha
from policies.astra_vision import DEADLINE
from policies.contact_review import WINDOWS

def check(folder):
    result=score(folder)
    world=result['world']
    solo=local(world,PAIRS[world][0],result['seed'],True)
    base=score(solo)
    with np.load(solo/'trajectories.npz') as a, np.load(folder/'trajectories.npz') as b:
        assert np.array_equal(a['qpos'][0],b['qpos'][0])
        delta=np.flatnonzero(np.max(abs(a['ctrl']-b['ctrl']),axis=1)>1e-8)
    log=rows(folder/'decisions.jsonl')
    assert len(log)==4
    summary=dict(world=world,seed=result['seed'],solo=base['verified'],two_reviews=result['verified'],
                first_change_s=round(delta[0]/60,4) if len(delta) else '',trajectory=result['sha256'],
                observations=sha(folder/'observations.zip'),decisions=sha(folder/'decisions.jsonl'))
    observed=rows(folder/'observations.jsonl')
    assert [r['step'] for r in observed]==list(range(0,result['steps'],30))
    with ZipFile(folder/'observations.zip') as z:
        for r in observed:
            for k,h in r['sha256'].items():
                assert hashlib.sha256(z.read(f"{r['step']:05}/{k}.png")).hexdigest()==h
        earliest=None
        for i,name in enumerate(('prompt','contact')):
            request,reply=log[2*i:2*i+2]
            assert request['id']==reply['id'] and request['event']=='request'
            start,deadline=WINDOWS[world] if i else (0,DEADLINE[world])
            step=request['step']
            assert step==round(600*start)
            assert request['sha256']==sha(folder/(name+'.png'))
            def camera(k):return cv2.imdecode(np.frombuffer(z.read(f'{step:05}/{k}.png'),np.uint8),1)
            tile=np.vstack([camera('head'),np.hstack([camera('left_wrist'),camera('right_wrist')])])
            assert np.array_equal(tile,cv2.imread(str(folder/(name+'.png'))))
            assert request['sensor_L_R_force_torque_touch']==observed[step//30]['sensors'][-18:]
            if reply['event']=='accepted':
                assert max(reply['step']/600, start+reply['latency_s'] if i else reply['wall'])<deadline
                for k,v in reply['action'].items():
                    lo,hi=request['allowed'][k]
                    assert lo<=v<=hi
                if earliest is None:earliest=reply['step']
            summary[name+'_sha256']=request['sha256']
            summary[name+'_start_s']=start
            summary[name+'_event']=reply['event']
            summary[name+'_latency_s']=reply.get('latency_s','')
            summary[name+'_choice']=json.dumps(reply.get('action',{}),sort_keys=True)
            summary[name+'_applied_s']=reply['step']/600 if reply['event']=='accepted' else ''
    assert not len(delta) or (earliest is not None and delta[0]*10>=earliest)
    return summary

if __name__=='__main__':
    rows_out=[check(Path('runs/worldbench')/world/'contact/astra_vision'/str(s)) for world in PAIRS for s in range(100,103)]
    write(Path('results/worldbench_contact.csv'),rows_out)
    for row in rows_out:print(*(row[k] for k in ['world','seed','solo','two_reviews','prompt_event','contact_event','first_change_s']))
