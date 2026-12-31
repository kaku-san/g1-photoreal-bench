"""Camera-matched wire pass from recorded MuJoCo geometry and contact normals.

Robot shells use simplified convex hulls. Fixtures use primitive outlines.
Arrows show the normal force *on the payload*, with logarithmic length for
visibility. The recorded tangential force magnitude has no direction.
"""

from functools import lru_cache
from itertools import product
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from studio.cameras import EXTERNAL

PAYLOAD = {"cafe": "item", "warehouse": "box", "server_rack": "plug"}


def unit(v):
    return v / np.linalg.norm(v)


class Camera:
    def __init__(self, world):
        eye, aim, lens = EXTERNAL[world]
        self.eye = np.asarray(eye)
        forward = unit(np.subtract(aim, eye))
        right = unit(np.cross(forward, [0, 0, 1]))
        self.axes = np.column_stack([right, np.cross(forward, right), forward])
        self.focal = lens / 36

    def project(self, xyz, width):
        view = (xyz - self.eye) @ self.axes
        xy = self.focal * view[..., :2] / np.maximum(view[..., 2:], 0.01)
        return width * (xy + [0.5, 9 / 32])


@lru_cache(1)
def shells():
    """Take evenly distributed support points from the canonical G1 assets."""
    robot = Path(__file__).resolve().parents[1] / "upstream/g1.xml"
    m = mj.MjModel.from_xml_path(str(robot))
    k = np.arange(128) + 0.5
    z = 1 - 2 * k / len(k)
    a = k * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z * z)
    directions = np.array([r * np.cos(a), r * np.sin(a), z], np.float32)
    parts = {}
    for j in range(m.nmesh):
        start = m.mesh_vertadr[j]
        v = m.mesh_vert[start : start + m.mesh_vertnum[j]]
        v = v[:: max(1, len(v) // 2500)]
        v = v[np.unique((v @ directions).argmax(axis=0))]
        hull = ConvexHull(v)
        parts[m.mesh(j).name] = v[hull.simplices]
    return parts


def primitive(kind, size):
    r, h, _ = size
    if kind == mj.mjtGeom.mjGEOM_BOX:
        v = np.array(list(product([-1, 1], repeat=3))) * size
        return np.array([v[[k, k ^ t]] for k in range(8) for t in (1, 2, 4) if k & t])
    t = np.arange(24) * np.pi / 12
    ring = r * np.array([np.cos(t), np.sin(t), np.zeros_like(t)]).T
    if kind == mj.mjtGeom.mjGEOM_SPHERE:
        return np.array([np.roll(ring, j, axis=1) for j in range(3)])
    if kind == mj.mjtGeom.mjGEOM_CAPSULE:
        cap = ring.copy()
        cap[:, 1] = 0
        cap[:, 2] = ring[:, 1] + np.where(t < np.pi, h, -h)
        return np.array([ring + [0, 0, h], ring - [0, 0, h], cap, cap[:, [1, 0, 2]]])
    if kind == mj.mjtGeom.mjGEOM_CYLINDER:
        circles = np.array([ring + [0, 0, h], ring - [0, 0, h]])
        ends = np.stack((circles, np.roll(circles, 1, axis=1)), axis=2)
        return np.concatenate(
            (ends.reshape(-1, 2, 3), circles[:, ::4].transpose(1, 0, 2))
        )
    raise ValueError(f"Unsupported geometry {kind}")


class Wireframe:
    def __init__(self, meta, data):
        self.data = data
        self.world = meta["world"]
        self.camera = Camera(self.world)
        names = meta["body_names"]
        self.payload = names.index(PAYLOAD[self.world])
        body = np.array(meta["geom_bodyid"])
        self.geometry = []
        basis = Rotation.from_quat(meta["geom_quat"], scalar_first=True).as_matrix()
        for i, b in enumerate(body):
            name = names[b]
            kind = meta["geom_type"][i]
            if kind == mj.mjtGeom.mjGEOM_PLANE or meta["geom_group"][i] == 3:
                continue
            if kind == mj.mjtGeom.mjGEOM_MESH:
                if meta["geom_group"][i] != 2:
                    continue  # Don't draw the duplicate collision mesh.
                paths = shells()[meta["mesh_names"][meta["geom_dataid"][i]]]
                color = (95, 165, 196) if "hand" in name else (61, 104, 139)
            else:
                paths = primitive(kind, meta["geom_size"][i])
                if b == self.payload or name.startswith(("cable", "drop")):
                    color = (107, 255, 207)
                elif name.startswith(("latch", "port", "tray", "trolley")):
                    color = (113, 192, 199)
                else:
                    color = (51, 98, 125)
            local = paths @ basis[i].T + meta["geom_pos"][i]
            self.geometry.append((b, local, color))
        c = data["contacts"]
        pair = body[c[:, 1:3].astype(int)]
        keep = (pair == self.payload).any(axis=1) & (c[:, 9] > 0.001)
        self.contacts = c[keep].copy()
        # Normal is geom 1 -> geom 2. Reverse for a payload in slot 1.
        self.contacts[pair[keep, 0] == self.payload, 6:9] *= -1
        self.ticks = meta["hz"] // 60

    def arrows(self, frame, index):
        w = frame.shape[1]
        c = self.contacts
        lo, hi = np.searchsorted(c[:, 0], [index * self.ticks, index * self.ticks + 1])
        rows = c[lo:hi]
        # Declutter nearly coincident contacts, always preserving the strongest.
        shown = []
        scale = {"server_rack": 0.046, "cafe": 0.055, "warehouse": 0.081}[self.world]
        for row in rows[np.argsort(-rows[:, 9])]:
            pos, normal, force = row[3:6], row[6:9], row[9]
            length = scale * min(2.6, np.log1p(4 * force))
            p, q = np.rint(self.camera.project([pos, pos + normal * length], w)).astype(
                int
            )
            if any(np.linalg.norm(p - s) < w / 80 for s in shown):
                continue
            shown.append(p)
            thickness = max(2, round(w / 420))
            for stroke, color in [
                (2 * thickness, (38, 23, 11)),
                (thickness, (255, 182, 40)),
            ]:
                cv2.arrowedLine(frame, p, q, color, stroke, cv2.LINE_AA, tipLength=0.24)
            cv2.circle(frame, p, thickness * 2, (255, 130, 24), -1, cv2.LINE_AA)
            cv2.circle(frame, p, thickness, (255, 244, 174), -1, cv2.LINE_AA)
            if len(shown) == 8:
                break

    def frame(self, index, width):
        h = round(width * 9 / 16)
        frame = np.full((h, width, 3), (6, 16, 27), np.uint8)
        grid = max(10, width // 30)
        frame[::grid, :] = frame[:, ::grid] = (12, 29, 43)
        pos = self.data["xpos"][index]
        rot = Rotation.from_quat(
            self.data["xquat"][index], scalar_first=True
        ).as_matrix()
        layers = []
        for b, local, color in self.geometry:
            xyz = local @ rot[b].T + pos[b]
            depth = (xyz - self.camera.eye) @ self.camera.axes[:, 2]
            if depth.max() < 0.01:
                continue
            pts = self.camera.project(xyz, width).round().astype(np.int32)
            lo, hi = pts.min(axis=(0, 1)), pts.max(axis=(0, 1))
            if (lo > [width, h]).any() or (hi < 0).any():
                continue
            layers.append((depth.mean(), pts, color))
        for _, pts, color in sorted(layers, key=lambda a: -a[0]):
            contour = cv2.convexHull(pts.reshape(-1, 2))
            if pts.shape[1] == 3:
                cv2.fillConvexPoly(frame, contour, (9, 28, 46))
                # scipy hull triangle order isn't guaranteed. Draw all at low
                # intensity and use the outer silhouette for the bright edge.
                color = tuple(int(c * 0.72) for c in color)
            cv2.polylines(frame, pts, True, color, 1, cv2.LINE_AA)
            cv2.polylines(
                frame,
                [contour],
                True,
                tuple(min(255, int(c * 1.5)) for c in color),
                1,
                cv2.LINE_AA,
            )
        self.arrows(frame, index)
        return Image.fromarray(frame)

    def wipe(self, index, image, progress):
        """Reveal Cycles from left to right. Progress outside [0,1] holds."""
        if progress >= 1:
            return image
        w, h = image.size
        wire = self.frame(index, w)
        if progress <= 0:
            return wire
        x = round(w * progress**2 * (3 - 2 * progress))
        wire.paste(image.crop((0, 0, x, h)))
        ImageDraw.Draw(wire).line((x, 0, x, h), "#98ffdd", max(2, w // 540))
        return wire
