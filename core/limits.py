"""Sampled speed diagnostics against the published Unitree G1 29-DOF + Dex3 URDF."""
import json
from pathlib import Path
import numpy as np
LIMITS=json.loads(Path(__file__).with_name('velocity.json').read_text())

def speed_summary(qvel,meta):
    columns=[];names=[];dof=0
    for name,kind in zip(meta['joint_names'],meta['joint_type'],strict=True):
        if name in LIMITS:
            names.append(name);columns.append(dof)
        dof+= (6,3,1,1)[kind]
    assert len(names)==(43 if meta['world']=='warehouse' else 31) and dof==qvel.shape[1]
    ratios=np.abs(qvel[:,columns])/np.array([LIMITS[n] for n in names])
    i,j=np.unravel_index(ratios.argmax(),ratios.shape)
    return dict(peak_speed_ratio=round(float(ratios[i,j]),6),limiting_joint=names[j],
                speed_over_frames=int(np.sum(np.any(ratios>1.000001,axis=1))))
