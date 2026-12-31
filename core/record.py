"""Store unfiltered world kinematics at 60 Hz and watched-body evidence at 600 Hz."""
import hashlib,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import mujoco as mj

def encode(obj):
    if isinstance(obj,np.ndarray): return obj.tolist()
    if isinstance(obj,np.generic): return obj.item()
    if isinstance(obj,Path): return str(obj)
    raise TypeError(type(obj))

def dump(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,default=encode,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)

def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

class Recorder:
    def __init__(self,m,out,world,seed,mode,meta=None,watch=()):
        self.out=Path(out)
        self.out.mkdir(parents=True,exist_ok=True)
        if (self.out/'trajectories.npz').exists(): raise FileExistsError(self.out)
        self.m=m
        self.idx=np.array([m.body(n).id for n in watch],int)
        self.pelvis=m.body('pelvis').id
        self.watched=np.isin(m.geom_bodyid,self.idx)
        self.rows=defaultdict(list)
        self.k=0
        self.contacts=[]
        self.f=np.empty(6)
        self.start=time.monotonic()
        assert abs(m.opt.timestep-1/600)<1.e-10 and not m.neq
        self.meta=dict(meta or {})
        self.meta.update(world=world,seed=seed,mode=mode,hz=600,watch=list(watch),
          body_names=[m.body(i).name for i in range(m.nbody)],
          geom_names=[m.geom(i).name for i in range(m.ngeom)],
          sensor_names=[m.sensor(i).name for i in range(m.nsensor)],
          sensor_adr=m.sensor_adr.copy(),geom_bodyid=m.geom_bodyid.copy(),geom_type=m.geom_type.copy(),
          geom_size=m.geom_size.copy(),geom_pos=m.geom_pos.copy(),geom_quat=m.geom_quat.copy(),
          geom_rgba=m.geom_rgba.copy(),geom_group=m.geom_group.copy(),geom_dataid=m.geom_dataid.copy(),
          mesh_names=[m.mesh(i).name for i in range(m.nmesh)],joint_names=[m.joint(i).name for i in range(m.njnt)],
          joint_type=m.jnt_type.copy(),body_gravcomp=m.body_gravcomp.copy(),body_mass=m.body_mass.copy(),
          equality_count=m.neq, mujoco=mj.__version__)
        sources=[p for folder in ('core','policies','worlds/'+world) for p in Path(folder).glob('*.py')]
        self.meta['sources']={str(p):sha(p) for p in sources}
        dump(self.out/'meta.json',self.meta)
    def capture(self,d,phase):
        r=self.rows
        for k,f in [('watch_xpos',d.xpos),('watch_xquat',d.xquat),('watch_wrench',d.xfrc_applied),('watch_com',d.subtree_com)]:
            r[k].append(f[self.idx])
        c=d.contact
        if len(c):
            ij=c.geom
            for i in np.flatnonzero(self.watched[ij[:,0]]|self.watched[ij[:,1]]):
                mj.mj_contactForce(self.m,d,i,self.f)
                self.contacts.append((self.k,*ij[i],*c.pos[i],*c.frame[i,:3],self.f[0],np.hypot(*self.f[1:3])))
        if self.k%10==0:
            for name in ['xpos','xquat','qpos','qvel','ctrl','actuator_force','qfrc_applied']:
                r[name].append(getattr(d,name).copy())
            r['sensors'].append(d.sensordata.copy())
            r['com'].append(d.subtree_com[self.pelvis].copy())
            r['phase'].append(str(phase))
            r['time'].append(float(d.time))
            r['wall'].append(time.monotonic()-self.start)
        self.k+=1
    def finish(self):
        path=self.out/'trajectories.npz'
        with path.with_suffix('.partial').open('wb') as f:
            np.savez_compressed(f,contacts=np.asarray(self.contacts,dtype=float).reshape(-1,11),**self.rows)
        path.with_suffix('.partial').replace(path)
        from core.audit import score
        return score(self.out,write=True)
