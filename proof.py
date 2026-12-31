"""Camera-matched wire pass. Draw the MuJoCo convex contacts, independent of Blender."""

from scene import W, model
from pathlib import Path
import numpy as np
import mujoco as mj
import cv2, json
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

EYE = np.array([1.24, 0.43, 1.29])
AIM = np.array([0.19, -0.118, 1.026])


def unit(x):
    return x / np.linalg.norm(x)


F = unit(AIM - EYE)
R = unit(np.cross(F, [0, 0, 1]))
U = np.cross(R, F)


def project(p, w):
    xy = p - EYE
    return np.int32(
        w
        * (
            xy @ np.stack((R, -U)).T * 35 / 36 / np.maximum(xy @ F, 0.02)[..., None]
            + [0.5, 0.28125]
        )
    )


def rings(r, h):
    a = np.arange(25) * np.pi / 12
    v = np.stack([np.cos(a) * r, np.sin(a) * r, np.zeros_like(a)], axis=1)
    return [v, v + [0, 0, h]] + [np.array([p, p + [0, 0, h]]) for p in v[::3]]


def edges(a, b, c):
    points = np.array([[x, y, z] for x in [-a, a] for y in [-b, b] for z in [-c, c]])
    return [
        points[[i, i ^ mask]] for i in range(8) for mask in (1, 2, 4) if i & mask == 0
    ]


class Proof:
    def __init__(self, run):
        self.kind = json.loads((Path(run) / "results.json").read_text())["kind"]
        self.m = m = model(self.kind)
        with np.load(Path(run) / "trajectories.npz") as a:
            self.data = {
                k: a[k]
                for k in [
                    "xpos",
                    "xquat",
                    "contacts",
                    "phase",
                    "spill",
                    "digits",
                    "tilt",
                    "time",
                ]
            }
        self.names = [m.body(i).name for i in range(m.nbody)]
        self.item = m.body("item").id
        self.grp = []
        for k in range(m.ngeom):
            g = m.geom(k)
            b = int(g.bodyid[0])
            n = self.names[b]
            if g.group[0] == 2 and g.dataid[0] >= 0:
                idx = int(g.dataid[0])
                start = m.mesh_vertadr[idx]
                v = m.mesh_vert[start : start + m.mesh_vertnum[idx]]
                v = v[:: max(1, len(v) // 900)]
                h = ConvexHull(v)
                tris = v[h.simplices]
                col = (191, 143, 63) if n.startswith("right_hand") else (123, 101, 61)
            elif n in ("source", "dest") or (n == "item" and g.contype[0]):
                if g.type[0] == mj.mjtGeom.mjGEOM_BOX:
                    tris = edges(*g.size)
                else:
                    tris = [
                        t - [0, 0, g.size[1]] for t in rings(g.size[0], g.size[1] * 2)
                    ]
                col = (198, 223, 231) if n == "item" else (102, 101, 83)
            else:
                continue
            mat = Rotation.from_quat(g.quat, scalar_first=True).as_matrix()
            self.grp.append((b, [p @ mat.T + g.pos for p in tris], col))

    def contacts(self, i):
        c = self.data["contacts"]
        c = c[c[:, 0] == i]
        bi = self.m.geom_bodyid[c[:, 1:3].astype(int)]
        others = np.where(bi[:, 0] == self.item, bi[:, 1], bi[:, 0])
        return c[
            (bi == self.item).any(axis=1)
            & np.isin(
                others,
                [
                    j
                    for j, n in enumerate(self.names)
                    if n.startswith("right_hand") or n == W
                ],
            )
            & (c[:, 9] > 0)
        ]

    def frame(self, i, w):
        x = self.data["xpos"][i]
        rot = Rotation.from_quat(self.data["xquat"][i], scalar_first=True).as_matrix()
        frame = np.full((round(w * 9 / 16), w, 3), [29, 24, 17], np.uint8)
        for b, g, col in self.grp:
            sizes = [len(k) for k in g]
            points = project(np.concatenate(g) @ rot[b].T + x[b], w)
            paths = np.split(points, np.cumsum(sizes)[:-1])
            cv2.polylines(frame, paths, True, col, 1, cv2.LINE_AA)
        for j in range(self.item + 1, len(x)):
            cv2.circle(
                frame,
                project(x[j], w),
                int(0.009 * w / ((x[j] - EYE) @ F)),
                (65, 146, 212),
                1,
                cv2.LINE_AA,
            )
        for c in self.contacts(i):
            p = project(c[3:6], w)
            cv2.circle(frame, p, 6, (47, 196, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, p, 10, (47, 196, 255), 1, cv2.LINE_AA)
        return frame


if __name__ == "__main__":
    a = Proof("examples/cup")
    cv2.imwrite("gallery/contact.png", a.frame(163, 1536))
