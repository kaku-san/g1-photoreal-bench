"""Reconstruct measured poses for the studio. No controllers are run during export."""

import csv
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .scene import BASE, OUT, ROBOT, UP, setup, trial

CACHE = BASE / ".cache/cross-bounded"
CACHE.mkdir(exist_ok=True)
source = UP / "robots" / ("g1_replay" if ROBOT == "unitree_g1" else ROBOT) / "model.xml"
visual = mj.MjModel.from_xml_path(str(source))
base = setup()
sim, d, _, _ = trial(base, 300, "sliding_load")
models = []
payload = {}
# Sample extreme vertices along a spherical lattice for the diagnostic wire pass.
k = np.arange(72) + 0.5
z = 1 - 2 * k / len(k)
a = k * np.pi * (3 - np.sqrt(5))
directions = np.stack(
    [np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1
)
for g in range(visual.ngeom):
    if visual.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
        continue
    i = visual.geom_dataid[g]
    body = visual.body(visual.geom_bodyid[g]).name
    idx = sim.body(body).id
    assert np.allclose(visual.body(body).pos, sim.body(body).pos, atol=0.0001)
    x = visual.mesh_vertadr[i]
    y = visual.mesh_faceadr[i]
    v = visual.mesh_vert[x : x + visual.mesh_vertnum[i]]
    f = visual.mesh_face[y : y + visual.mesh_facenum[i]]
    name = Path(visual.paths[visual.mesh_pathadr[i] :].split(b"\0")[0].decode()).stem
    key = str(len(models))
    R = Rotation.from_quat(visual.geom_quat[g], scalar_first=True).as_matrix()
    v = (v @ R.T + visual.geom_pos[g]).astype("f")
    payload[key + "v"] = v
    payload[key + "f"] = f
    sample = v[:: max(1, len(v) // 3000)]
    hull = sample[np.unique((sample @ directions.T).argmax(0))]
    payload[key + "wire"] = hull[ConvexHull(hull).simplices]
    models.append([key, name, idx])
print(
    ROBOT,
    len(models),
    "meshes",
    sum(len(payload[k + "f"]) for k, _, _ in models),
    "triangles",
    flush=True,
)
pads = []
for side in (0, 1):
    ids = [sim.geom(f"pad{side}_{i}").id for i in range(4)]
    pads.append(
        [
            int(sim.geom_bodyid[ids[0]]),
            sim.geom_pos[ids].tolist(),
            float(sim.geom_size[ids[0], 0]),
        ]
    )
np.savez(
    CACHE / (ROBOT + ".npz"),
    meta=json.dumps(models),
    pads=json.dumps(pads),
    half=base[4],
    box=sim.body("carton").id,
    **payload,
)
with (OUT / "stops/paired.csv").open() as fp:
    for row in csv.DictReader(fp):
        if row["robot"] != ROBOT or row["condition"] != "sliding_load":
            continue
        if not (
            (row["seed"] == "300" and row["controller"] == "residual")
            or (row["seed"] == "306" and ROBOT == "unitree_h1_2")
        ):
            continue
        p = OUT / row["trajectory"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"]
        with np.load(p) as tr:
            frames = np.rint(np.arange(192) * 200 / 30).astype(int)
            pos = []
            quat = []
            for tick in frames:
                d.qpos[:] = tr["qpos"][tick]
                mj.mj_kinematics(sim, d)
                pos.append(d.xpos.copy())
                quat.append(d.xquat.copy())
            assert (
                row["seed"] == "300"
                or row["controller"] == "stock"
                or row["pass_strict"] == "True"
            )
            np.savez(
                CACHE / p.name,
                pos=pos,
                quat=quat,
                tick=frames,
                meta=json.dumps(row),
                **{
                    n: tr[n][frames]
                    for n in ["forces", "centers", "com", "metrics", "normals"]
                },
            )
