"""Sealed, paired oracle/vision trials with checkpointed evidence. Run as a module."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import os,time,json,sys,zipfile,hashlib
from pathlib import Path

def pair(seed):
    from worlds.cafe.physics import run
    folder=Path('held')
    results=[]
    archive=Path(f'seed-{seed}.zip')
    with zipfile.ZipFile(archive,'w') as z:
        for mode in os.getenv('CONDITIONS','oracle vision').split():
            out=folder/mode/f'{seed:03}'
            r=run(out,seed,mode)
            results.append(r)
            for p in sorted(out.iterdir()):
                if p.is_file():z.write(p,p.relative_to(folder).as_posix())
    return seed,results,str(archive),hashlib.sha256(archive.read_bytes()).hexdigest()

def upload(files,rows):
    from huggingface_hub import HfApi,CommitOperationAdd
    api=HfApi()
    prefix=os.environ['PREFIX']
    for attempt in range(4):
        try:
            operations=[CommitOperationAdd(path_in_repo=prefix+'/'+p,path_or_fileobj=p) for p in files]
            operations.append(CommitOperationAdd(path_in_repo=prefix+'/scores.json',path_or_fileobj=json.dumps(rows,indent=2).encode()))
            api.create_commit(repo_id=os.environ['REPO'],repo_type='dataset',operations=operations,commit_message=f'{prefix} • {len(rows)} starts archived')
            print('archived',len(rows),flush=True)
            return
        except Exception as e:
            if attempt==3: raise
            print(type(e).__name__,'retrying',flush=True);time.sleep(5*(attempt+1))

if __name__=='__main__':
    import multiprocessing as mp
    start=time.monotonic()
    rows={};files=[]
    seeds=list(map(int,os.environ['SEEDS'].split(',')))
    with ProcessPoolExecutor(int(os.getenv('WORKERS','6')),mp_context=mp.get_context('spawn')) as pool:
        jobs=[pool.submit(pair,seed) for seed in seeds]
        for job in as_completed(jobs):
            seed,r,p,h=job.result()
            print(seed,[x['verified'] for x in r],round(time.monotonic()-start,1),flush=True)
            rows[str(seed)]={'runs':r,'file':p,'sha256':h}
            files.append(p)
            if len(files)>=5 or len(rows)==1 or len(rows)==len(seeds):
                upload(files,rows);files=[]
