"""Read-only full-rate referee. Forces, positions and scores never enter the policy."""

import hashlib
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull, QhullError


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(folder, patch=None):
    files = [folder / f for f in ("controller.py", "estimator.c", "plan.c", "robot.h")]
    if patch:
        files.append(patch)
    code = b"".join(p.read_bytes() for p in files)
    return {
        "source_bytes": len(code),
        "source_sha256": hashlib.sha256(code).hexdigest(),
    }


def margin(points, c):
    if not points:
        return np.nan
    xy = np.array(points)[:, :2]
    if len(xy) >= 3:
        try:
            eq = ConvexHull(xy).equations
            return -1000 * np.max(eq[:, :2] @ c + eq[:, 2])
        except QhullError:
            pass
    a = xy[0]
    u = xy[np.argmax(np.linalg.norm(xy - a, axis=1))] - a
    return -1000 * np.linalg.norm(
        c - a - u * np.clip((c - a) @ u / max(1e-12, u @ u), 0, 1)
    )


class Audit:
    def __init__(self, m, r, loaded):
        self.feet = list(r.foot)
        self.floor = m.geom("floor").id
        self.pads = {m.geom(f"pad{i}_{j}").id: i for i in range(2) for j in range(4)}
        self.box = m.geom("cardboard").id if loaded else -1
        self.cart = m.body("carton").id if loaded else -1
        self.pelvis = r.pelvis
        self.bid = m.geom_bodyid.tolist()
        self.L = r.len
        self.log = []

    def tick(self, m, d):
        # mj_step has solved the forces for the pre-integration pose in xpos.
        points = []
        wrench = np.empty(6)
        forces = np.zeros((4, 3))
        pivots = np.zeros((4, 3))
        weights = np.zeros(4)
        slip = np.zeros(2)
        other = False
        ground = False
        for k, (a, b) in enumerate(d.contact.geom.tolist()):
            if self.floor in (a, b):
                free = b if a == self.floor else a
                if free == self.box:
                    ground = True
                if self.bid[free] not in self.feet:
                    continue
                i = self.feet.index(self.bid[free])
            elif self.box in (a, b):
                free = b if a == self.box else a
                if free not in self.pads:
                    other = True
                    continue
                i = 2 + self.pads[free]
            else:
                continue
            mj.mj_contactForce(m, d, k, wrench)
            if wrench[0] <= 0.01:
                continue
            c = d.contact[k]
            if i < 2:
                points.append(c.pos.copy())
            # ground on foot or palm on carton
            vec = c.frame.reshape(3, 3).T @ wrench[:3]
            forces[i] += vec if b == (free if i < 2 else self.box) else -vec
            pivots[i] += wrench[0] * c.pos
            weights[i] += wrench[0]
        pivots /= np.maximum(weights[:, None], 1e-9)
        for i, foot in enumerate(self.feet):
            if weights[i] > 5:
                v = np.empty(6)
                mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, foot, v, 0)
                slip[i] = np.linalg.norm(
                    (v[3:] + np.cross(v[:3], pivots[i] - d.xpos[foot]))[:2]
                )
        pel = d.xmat[self.pelvis]
        yaw = np.degrees(np.arctan2(pel[3], pel[0]))
        body = d.xpos[self.pelvis, 2]
        up = pel[8]
        tip = (
            np.degrees(np.arccos(np.clip(d.xmat[self.cart, 8], -1, 1)))
            if self.cart > 0
            else 0
        )
        height = d.xpos[self.cart, 2] if self.cart > 0 else 0
        com = d.subtree_com[0].copy()
        self.log.append(
            (
                [
                    body,
                    up,
                    yaw,
                    tip,
                    height,
                    float(ground),
                    float(other),
                    margin(points, com[:2]),
                    *slip,
                    *d.xpos[self.feet, 2],
                ],
                forces,
                pivots,
                weights,
                com,
            )
        )

    def finish(self, complete):
        x, force, points, loads, com = map(np.asarray, zip(*self.log, strict=True))
        z, up, turn, tilt, h, ground, other, edge, s1, s2, l, r = x.T
        contact = (loads[:, 2:] > 0.1).all(axis=1)
        bad = ~contact if self.cart > 0 else np.zeros_like(contact)
        ends = np.flatnonzero(np.r_[True, ~bad, True])
        gap = int(max(np.diff(ends) - 1)) * 5
        standing = bool(min(up) > 0.55 and min(z) > 0.56 * z[0])
        swing = min(float(np.ptp(l)), float(np.ptp(r)))
        squat = float(z[0] - min(z[:330]))
        yaw = float(np.degrees(np.unwrap(np.radians(turn))[-1]) - turn[0])
        shifted = all(
            ((loads[365:1100, i] < 1) & (loads[365:1100, 1 - i] > 15)).any()
            for i in (0, 1)
        ) and bool((loads[-1, :2] > 1).all())
        motion = bool(
            shifted
            and complete
            and standing
            and abs(yaw - 90) <= 15
            and squat >= 0.039 * self.L
            and swing >= 0.012 * self.L
        )
        drop = bool(self.cart > 0 and (ground.any() or np.any(h < z - 0.20 * self.L)))
        passed = bool(
            motion and not drop and not other.any() and gap == 0 and max(tilt) <= 25
        )
        summary = {
            "weight_shift": shifted,
            "pass_strict": passed,
            "motion": motion,
            "standing": standing,
            "complete": complete,
            "ticks": len(x),
            "squat_mm": squat * 1000,
            "min_ankle_excursion_mm": swing * 1000,
            "turn_deg": yaw,
            "min_margin_mm": float(np.nanmin(edge)),
            "no_support_ms": int(np.isnan(edge).sum()) * 5,
            "slip_mm": float(max(s1.sum(), s2.sum()) * 5),
            "max_gap_ms": gap,
            "gap_ms": int(bad.sum()) * 5,
            "first_gap_ms": int(np.argmax(bad)) * 5 if bad.any() else -1,
            "drop": drop,
            "other_contact": bool(other.any()),
            "peak_tilt_deg": float(max(tilt)),
            "peak_normal_N": float(loads[:, 2:].max()),
        }
        return summary, {
            "metrics": x,
            "forces": force,
            "centers": points,
            "normals": loads,
            "com": com,
        }
