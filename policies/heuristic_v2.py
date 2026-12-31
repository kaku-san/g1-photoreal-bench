"""Two-wrist damped least-squares IK and a force-responsive Café policy.

No world model enters this module. The private MuJoCo model contains only
the robot. Targets are in the fixed base frame. The measured rim is either a
camera estimate or a baseline ground truth measurement provided by the caller.
"""

import xml.etree.ElementTree as ET
from functools import lru_cache

import mujoco as mj
import numpy as np

from core.robot import tree

DEST = np.array([0.372, -0.026, 0.8])
SLIDE = 0.056
HANDLE = 0.131
TRAY_H = 0.011
OPEN = np.array([0.0, 0.42, -0.12, 0.26, 0.14, 0.26, 0.14])
GRIP = np.array([0.0, -0.12, -0.96, 1.04, 0.87, 1.04, 0.87])
OFF = np.array([0.109, 0.052, -0.060])
START = np.array([0.263, -0.432, 0.933])


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


@lru_cache(maxsize=1)
def robot_model():
    root = tree(free_base=False, gravcomp=False)
    for parent in root.find("worldbody").iter():
        for geom in parent.findall("geom"):
            parent.remove(geom)
    for asset in root.find("asset").findall("mesh"):
        root.find("asset").remove(asset)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Bimanual:
    def __init__(self):
        self.m = m = robot_model()
        self.k = k = mj.MjData(m)
        self.idx = np.r_[0:10, 17:24]
        self.order = m.actuator_trnid[:, 0]
        self.kp = m.actuator_gainprm[:, 0]
        self.lo, self.hi = m.jnt_range[self.idx].T
        self.wrists = [
            m.body(side + "_wrist_yaw_link").id for side in ("left", "right")
        ]
        self.jac = np.zeros((12, m.nv))
        self.err = np.zeros(12)
        self.damping = np.eye(12) * 0.000025
        k.qpos[2] = 0.24
        k.qpos[3:7] = [-0.18, 0.22, 0.32, -0.3]
        k.qpos[17:21] = [-0.18, -0.28, -0.4, -0.3]
        self.home = k.qpos[self.idx].copy()
        self.tau = np.empty(m.nv)
        self.identity = np.array([1.0, 0.0, 0.0, 0.0])

    def solve(self, left, right, lf, rf, iters):
        k, m, idx, J, err = self.k, self.m, self.idx, self.jac, self.err
        for _ in range(iters):
            mj.mj_kinematics(m, k)
            mj.mj_comPos(m, k)
            for i, (w, p) in enumerate(zip(self.wrists, (left, right))):
                a = 6 * i
                err[a : a + 3] = p - k.xpos[w]
                mj.mju_subQuat(err[a + 3 : a + 6], self.identity, k.xquat[w])
                err[a + 3 : a + 6] *= 0.13
                mj.mj_jacBody(m, k, J[a : a + 3], J[a + 3 : a + 6], w)
                J[a + 3 : a + 6] *= 0.13
            if np.linalg.norm(err) < 1e-5:
                break
            A = J[:, idx]
            q = k.qpos[idx]
            bias = (self.home - q) * 0.005
            delta = bias + A.T @ np.linalg.solve(A @ A.T + self.damping, err - A @ bias)
            k.qpos[idx] = np.clip(
                q + np.clip(delta, -0.08, 0.08), self.lo + 0.005, self.hi - 0.005
            )
        k.qpos[10:17] = lf
        k.qpos[24:31] = rf
        # Position servos supply predicted gravity torque within motor limits.
        mj.mj_kinematics(m, k)
        mj.mj_comPos(m, k)
        mj.mj_comVel(m, k)
        mj.mj_rne(m, k, 0, self.tau)
        return k.qpos[self.order] + self.tau[self.order] / self.kp


class CafePolicy:
    """A right-hand transfer and a synchronized left-hand tray slide."""

    def __init__(self, reactive=False):
        self.ik = Bimanual()
        self.origin = np.array([0.372, -0.248, 0.8])
        self.reactive = reactive
        self.squeeze = 0.0
        self.last_height = None
        self.phase = "Ready"
        self.pace = 1.04
        self.seat = 0.011

    def act(self, obs, t_sim, t_wall=None):
        t = t_sim
        measured = obs.get("rim")
        if measured is not None and t < 1.49:
            self.origin[:2] += 0.54 * (measured[:2] - self.origin[:2])
        target = self.origin - OFF
        landing = DEST - OFF + [0.0, 0.0, TRAY_H]
        left = DEST + [
            -0.109,
            HANDLE + 0.052 + SLIDE * (1 - ease((t - 1.38) / 0.78)),
            TRAY_H + 0.06,
        ]
        left += [0.0, 0.09 * (1 - ease(t / 0.82)), 0.05 * (1 - ease(t / 0.54))]
        lf = -(OPEN + (GRIP - OPEN) * ease((t - 0.9) / 0.35))
        s = t - 1.25
        reach = target + [
            0.0,
            -0.116 * (1 - ease((t - 0.2) / 0.94)),
            0.065 * (1 - ease(t / 0.84)),
        ]
        right = START + (reach - START) * ease(t / 0.78)
        if self.reactive:
            # Overfly the entire canister row. Only descend with an open hand
            # after centering on the tracked rim, then withdraw vertically.
            high = target + [0.0, 0.0, 0.138]
            right = START + (high - START) * ease(t / 0.69)
            right[2] -= 0.138 * ease((t - 0.74) / 0.48)
        lift = 0.088
        right[2] += lift * ease((s - 0.54) / 0.55)
        right += (landing - target) * ease((s - 1.12) / self.pace)
        f = s - 1.20 - self.pace
        right[2] -= lift * ease(f / 0.56) + self.seat * ease((f - 0.40) / 0.23)
        if self.reactive:
            right[2] += 0.145 * ease((f - 0.99) / 0.54)
            right[1] -= 0.075 * ease((f - 1.51) / 0.45)
        else:
            right[1] -= 0.115 * ease((f - 0.99) / 0.65)
        close = ease(s / 0.38) * (1 - ease((f - 0.62) / 0.32))
        if self.reactive and 0.58 < s < 2.24:
            # Slippage relative to the wrist and vertical effort drive extra squeeze.
            load = abs(obs["right_force"][2])
            if measured is not None:
                rel = measured[2] - self.ik.k.xpos[self.ik.wrists[1], 2]
                if self.last_height is not None:
                    self.squeeze += max(0.0, self.last_height - rel - 0.0004) * 12
                self.last_height = rel
            self.squeeze = min(0.13, max(self.squeeze, (load - 6.0) * 0.018))
        rf = OPEN + close * (
            GRIP - OPEN + self.squeeze * np.array([0.0, -0.5, -1.0, 1.0, 0.8, 1.0, 0.8])
        )
        self.phase = (
            "Reach"
            if t < 0.68
            else "Align"
            if s < 0
            else "Grip"
            if s < 0.54
            else "Lift"
            if s < 1.12
            else "Carry"
            if f < 0
            else "Place"
            if f < 0.99
            else "Clear"
        )
        return self.ik.solve(left, right, lf, rf, 60 if t == 0 else 3)
