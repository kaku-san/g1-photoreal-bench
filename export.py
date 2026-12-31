"""Export the compiled visual geometry, preserving MuJoCo mesh frames."""

from scene import model
import numpy as np
import sys, json


def export(kind):
    m = model(kind)
    meshes = {}
    meta = {}
    for i in range(m.ngeom):
        g = m.geom(i)
        if g.group[0] != 2 or g.dataid[0] < 0:
            continue
        mi = int(g.dataid[0])
        mid = m.mesh(mi).name
        n = m.mesh_vertadr[mi]
        f = m.mesh_faceadr[mi]
        meshes[mid + "_v"] = m.mesh_vert[n : n + m.mesh_vertnum[mi]]
        meshes[mid + "_f"] = m.mesh_face[f : f + m.mesh_facenum[mi]]
        meta[mid] = [int(g.bodyid[0]), g.pos.tolist(), g.quat.tolist(), int(g.matid[0])]
    meshes.update(names=[m.body(i).name for i in range(m.nbody)], meta=json.dumps(meta))
    np.savez(".cache/" + kind + ".npz", **meshes)


if __name__ == "__main__":
    export(sys.argv[1] if len(sys.argv) > 1 else "coffee")
