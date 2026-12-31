"""Build reproducible scorecards from recordings. No selection of the best attempts."""
import csv,json,hashlib,zipfile,argparse
from pathlib import Path
from collections import defaultdict
from statistics import median
import numpy as np
from core.audit import score
from core.limits import speed_summary
from core.record import sha,encode,dump

ROOT=Path('runs/worldbench')
GROUPS={
    'cafe':{'oracle':100,'vision':100,'heuristic':100,'astra_vision':20},
    'warehouse':{'oracle':10,'heuristic':10,'astra_vision':10},
    'server_rack':{'oracle':10,'heuristic':10,'bimanual':10,'astra_vision':10},
}
PAIRS={'cafe':('vision',20),'warehouse':('tactile',10),'server_rack':('heuristic',10)}

def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def local(world,mode,i,matched=False):
    path=ROOT/world
    if mode!='bimanual':
        path/= ('matched_1s' if world=='cafe' else 'matched') if matched and world!='server_rack' else 'held'
    return path/mode/f'{i:03}'

def observe(folder,record):
    o=rows(folder/'observations.jsonl')
    assert [r['step'] for r in o]==list(range(0,record['steps'],30))
    with zipfile.ZipFile(folder/'observations.zip') as z:
        assert len(z.namelist())==len(o)*4
        for r in o:
            assert set(r['sha256'])=={'head','left_wrist','right_wrist','depth'}
            for name,h in r['sha256'].items():
                assert hashlib.sha256(z.read(f"{r['step']:05}/{name}.png")).hexdigest()==h
    if record['mode']!='astra_vision':return {}
    request,reply=rows(folder/'decisions.jsonl')
    assert request['event']=='request' and reply['id']==request['id']
    assert request['sha256']==sha(folder/'prompt.png')
    assert reply['event'] in ('accepted','timeout','late','invalid')
    from policies.astra_vision import DEADLINE
    if reply['event']=='accepted':
        assert max(reply['step']/600,reply['wall']) < DEADLINE[record['world']]
        assert 0<=reply['latency_s']<=reply['wall']
        for k,v in reply['action'].items():
            lo,hi=request['allowed'][k]
            assert lo<=v<=hi
    return dict(reply=reply['event'],accepted=reply['event']=='accepted',latency_s=reply.get('latency_s',''),
                action=json.dumps(reply.get('action',{}),sort_keys=True),prompt_sha256=request['sha256'],
                applied_step=reply.get('step','') if reply['event']=='accepted' else '')

def check(folder):
    record=json.loads((folder/'results.json').read_text())
    recomputed=score(folder)
    assert record['verified']==recomputed['verified'],folder
    # Historical rows may lack a later diagnostic. All common metrics must agree.
    for k in record.keys() & recomputed.keys():
        x,y=record[k],recomputed[k]
        if isinstance(x,float):assert np.isclose(x,y,atol=1e-8), (folder,k,x,y)
        else:assert x==y,(folder,k,x,y)
    if (folder/'observations.jsonl').exists():
        record.update(observe(folder,record))
    with np.load(folder/'trajectories.npz') as a:
        record.update(speed_summary(a['qvel'],json.loads((folder/'meta.json').read_text())))
        record['wall_s']=round(float(a['wall'][-1]),4)
        record['sim_s']=record['steps']/600
        record['state0']=hashlib.sha256(a['qpos'][0].tobytes()).hexdigest()
    record['evidence']='rechecked'
    return record

def write(path,items):
    fields=list(dict.fromkeys(k for r in items for k in r))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fields,lineterminator='\n');writer.writeheader();writer.writerows(items)

def flatten(record):
    return {k:v for k,v in record.items() if not isinstance(v,(dict,list))}|{'metadata_sha256':record['hashes']['meta.json'],
        'images_sha256':record['hashes'].get('observations.zip',''),'decisions_sha256':record['hashes'].get('decisions.jsonl','')}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--progress',action='store_true',help='Include partial runs and remote scorecards. Write only to .cache.')
    parser.add_argument('--fresh',action='store_true',help='Bypass the incremental local evidence cache.')
    a=parser.parse_args()
    dst=Path('.cache') if a.progress else Path('results')
    cache=Path('.cache/rechecked');cache.mkdir(parents=True,exist_ok=True)
    summaries=[];detail=[];paired=[];matching=[]
    remote={}
    if a.progress:
        for name in ['pair02','force01']:
            f=Path('.cache')/(name+'.json')
            if f.exists():
                for row in json.loads(f.read_text()).values():
                    for r in row['runs']:remote[r['mode'],r['seed']]=r
    def read(folder):
        fingerprint=[(f.name,f.stat().st_mtime_ns,f.stat().st_size) for f in sorted(folder.iterdir()) if f.is_file()]
        version=[sha(p) for p in [Path(__file__),Path('core/audit.py'),Path('worlds')/folder.parts[2]/'audit.py']]
        key=hashlib.sha256(str((folder,fingerprint,version)).encode()).hexdigest()
        f=cache/(key+'.json')
        if not f.exists() or a.fresh:dump(f,check(folder))
        return json.loads(f.read_text())
    for world,groups in GROUPS.items():
        for mode,n in groups.items():
            group=[]
            for seed in range(100,100+n):
                folder=local(world,mode,seed)
                if (folder/'audit.csv').exists():
                    row=read(folder)
                elif world=='cafe' and (mode,seed) in remote:
                    row=dict(remote[mode,seed],evidence='worker')
                elif a.progress:continue
                else:raise FileNotFoundError(folder)
                assert (row['world'],row['mode'],row['seed'])==(world,mode,seed)
                group.append(row);detail.append(flatten(row))
            if not group:continue
            success=sum(r['verified'] for r in group)
            summaries.append(dict(world=world,mode=mode,trials=len(group),verified=success,rate=round(success/len(group),4),
                accepted=sum(r.get('accepted',False) for r in group) if mode=='astra_vision' else '',
                rechecked=sum(r['evidence']=='rechecked' for r in group)))
        base,count=PAIRS[world]
        for seed in range(100,100+count):
            f=local(world,base,seed,True);g=local(world,'astra_vision',seed)
            if a.progress and (not (f/'audit.csv').exists() or not (g/'audit.csv').exists()):continue
            left,right=read(f),read(g)
            assert left['state0']==right['state0'],(world,seed)
            with np.load(f/'trajectories.npz') as t0,np.load(g/'trajectories.npz') as t1:
                u=t0['ctrl'];v=t1['ctrl']
                assert u.shape==v.shape
                changed=np.flatnonzero(np.max(abs(u-v),axis=1)>1e-8)
                if right['reply']!='accepted':assert not len(changed),(world,seed)
                if len(changed):assert changed[0]*10>=right['applied_step'],(world,seed)
            paired.append(dict(world=world,seed=seed,baseline=base,solo=left['verified'],supervised=right['verified'],
                               reply=right['reply'],latency_s=right['latency_s'],action=right['action'],
                               first_changed_command_s=round(changed[0]/60,4) if len(changed) else '',
                               elapsed_s=right['wall_s'],sim_seconds=right['sim_s'],solo_sha256=left['sha256'],supervised_sha256=right['sha256']))
            matching.append(flatten(left))
    write(dst/'worldbench_leaderboard.csv',summaries)
    write(dst/'worldbench_trials.csv',detail)
    write(dst/'worldbench_paired.csv',paired)
    write(dst/'worldbench_controls.csv',matching)
    print((dst/'worldbench_leaderboard.csv').read_text())
    for world in GROUPS:
        rows=[p for p in paired if p['world']==world]
        if rows:print(world,len(rows),'paired, solo',sum(p['solo'] for p in rows),'live',sum(p['supervised'] for p in rows),'changed',sum(p['first_changed_command_s']!='' for p in rows))
if __name__=='__main__':main()
