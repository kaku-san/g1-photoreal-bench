from scene import DST, HERE, W
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import json

SKILLS = json.loads((HERE / "skills.json").read_text())


def ease(t):
    u = np.clip(t, 0, 1)
    return u * u * (3 - 2 * u)


class IK:
    """Numerical IK operates on a separate kinematics buffer. Returns actuator targets."""

    def __init__(self, m):
        self.m = m
        self.k = k = mj.MjData(m)
        self.idx = np.r_[0:3, 17:24]
        self.w = m.body(W).id
        self.j = np.zeros((6, m.nv))
        self.lo, self.hi = m.jnt_range[self.idx].T
        self.order = m.actuator_trnid[:, 0]
        k.qpos[4] = 0.22
        k.qpos[20] = -0.3
        k.qpos[18] = -0.28
        k.qpos[19] = -0.4
        k.qpos[2] = 0.12
        self.home = k.qpos[self.idx].copy()
        self.r = np.eye(6) * 0.000025

    def solve(self, p, fingers, steps=3):
        k, m, idx = self.k, self.m, self.idx
        for _ in range(steps):
            mj.mj_kinematics(m, k)
            mj.mj_comPos(m, k)
            err = np.r_[
                p - k.xpos[self.w],
                -Rotation.from_quat(k.xquat[self.w], scalar_first=True).as_rotvec()
                * 0.13,
            ]
            if np.linalg.norm(err) < 0.00001:
                break
            mj.mj_jacBody(m, k, self.j[:3], self.j[3:], self.w)
            J = self.j[:, idx]
            J[3:] *= 0.13
            q = k.qpos[idx]
            bias = (self.home - q) * 0.005
            dq = bias + J.T @ np.linalg.solve(J @ J.T + self.r, err - J @ bias)
            k.qpos[idx] = np.clip(
                q + np.clip(dq, -0.08, 0.08), self.lo + 0.005, self.hi - 0.005
            )
        k.qpos[24:31] = fingers
        return k.qpos[self.order].copy()


class Plan:
    def __init__(self, kind, start, params=None):
        self.kind = kind
        self.cfg = cfg = dict(
            x=0.109,
            y=0.052,
            rim=0.023,
            thumb=-0.12,
            bend=-0.96,
            curl=1.04,
            tip=0.87,
            pace=1.0,
            lift=0.087,
            seat=0.011,
        )
        if kind == "bottle":
            cfg.update(x=0.11, y=0.047, seat=0.002, rim=0.078, thumb=-0.17, curl=1.16)
        cfg.update(params or {})
        self.skill = SKILLS[kind]
        speed = np.interp(
            np.linspace(0, 1, 121), np.arange(0.05, 1, 0.1), self.skill["curve"]
        )
        self.curve = np.r_[0, speed.cumsum() / speed.sum()]
        self.origin = start.copy()
        self.last = []
        self.delay = 0
        self.release = 0
        self.mode = ""

    def target(self, t, item, wrist):
        c = self.cfg
        off = np.array(
            [c["x"], c["y"], c["rim"] - (0.083 if self.kind == "coffee" else 0.166)]
        )
        self.last = (self.last + [(wrist.copy(), item.copy())])[-7:]
        w0, i0 = self.last[0]
        self.rel = np.linalg.norm((wrist - w0 - item + i0)[:2])
        self.motion = np.linalg.norm((wrist - w0)[:2])
        if t < 1.52:
            self.origin = item.copy()
        delta = np.array([0.0, -0.115, 0.0])
        target = self.origin - off
        landing = DST - off
        lift = np.array([0, 0, c["lift"]])
        opened = np.array([0, 0.42, -0.12, 0.26, 0.14, 0.26, 0.14])
        closed = np.array(
            [0, c["thumb"], c["bend"], c["curl"], c["tip"], c["curl"], c["tip"]]
        )
        if (
            1.2 <= t < 1.35
            and self.delay < 9
            and t - 1.2 <= self.delay / 60 + 0.001
            and self.rel * 1000 > self.skill["close_mm"]
        ):
            self.delay += 1
        s = t - 1.2 - self.delay / 60
        self.mode = (
            "Reach"
            if t < 0.68
            else "Align"
            if s < 0
            else "Grip"
            if s < 0.54
            else "Lift"
            if s < 1.12
            else "Carry"
        )
        close = ease(s / 0.38)
        if s < 0:
            p = (
                target
                + delta * (1 - ease((t - 0.2) / 0.92))
                + 0.068 * (1 - ease(t / 0.83)) * np.array([0, 0, 1])
            )
        elif s < 1.12:
            p = target + lift * ease((s - 0.54) / 0.55)
        else:
            u = (s - 1.12) / c["pace"]
            p = (
                target
                + lift
                + (landing - target)
                * np.interp(ease(u), np.linspace(0, 1, len(self.curve)), self.curve)
            )
            if u >= 1:
                if self.release == 0 and self.motion * 1000 <= self.skill["release_mm"]:
                    self.release = t
                if self.release:
                    self.mode = "Place"
                    f = t - self.release
                    p = (
                        landing
                        + lift * (1 - ease(f / 0.56))
                        - np.array([0, 0, c["seat"] * ease((f - 0.40) / 0.23)])
                    )
                    close = 1 - ease((f - 0.62) / 0.32)
                    if f >= 0.99:
                        self.mode = "Clear"
                        p += delta * ease((f - 0.99) / 0.65)
        return p, opened + close * (closed - opened)
