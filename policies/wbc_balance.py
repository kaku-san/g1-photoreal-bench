"""Joint-space impedance with a double-support, quasi-static force distribution."""

import math

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
SIGNS = (1, -1)


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (10 + x * (-15 + 6 * x))


def rotation_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Balance:
    """Kinematic references use a private scratchpad. Only servo inputs drive simulation."""

    def __init__(self, m):
        self.m = m
        self.k = k = mj.MjData(m)
        self.wrists = [m.body(side + "_wrist_yaw_link").id for side in SIDES]
        self.feet = [m.body(side + "_ankle_roll_link").id for side in SIDES]
        self.arms = [np.arange(start, start + 7) for start in (22, 36)]
        self.jac = np.zeros((6, m.nv))
        self.qids = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.kp = m.actuator_gainprm[:, 0]
        self.kv = -m.actuator_biasprm[:, 2]
        self.robot_mass = m.body_subtreemass[m.body("pelvis").id]
        self.load = np.zeros(2)
        self.press = np.zeros(2)
        self.trim = 0.0
        for side, sign, arm in zip(SIDES, SIGNS, self.arms):
            k.qpos[arm] = [-0.55, sign * 0.25, -sign * 0.24, 0.45, 0, 0.21, 0]
            k.qpos[arm + 7] = [0, -sign * 0.70, sign * 0.025, 0, 0, 0, 0]
        self.stance(0.0)
        mj.mj_kinematics(m, k)
        k.qpos[2] += 0.035 - 0.00010 - k.xpos[self.feet[0], 2]
        self.ref = k.qpos.copy()
        self.dref = np.zeros(m.nq)

    def stance(self, lean):
        # Paired hip/ankle changes translate pelvis while keeping soles level.
        for start in [7, 13]:
            self.k.qpos[start : start + 6] = [
                -0.184 - lean,
                0,
                0,
                0.426,
                -0.242 + lean,
                0,
            ]

    def arms_ik(self, yaw, x, y, z, iterations):
        m, k = self.m, self.k
        R = rotation_z(yaw)
        for sign, w, qi in zip(SIGNS, self.wrists, self.arms):
            goal = R @ [x, sign * y, z]
            lo, hi = m.jnt_range[qi - 6].T
            for _ in range(iterations):
                mj.mj_kinematics(m, k)
                mj.mj_comPos(m, k)
                err = np.empty(6)
                err[:3] = goal - k.xpos[w]
                err[3:] = (
                    Rotation.from_matrix(R @ k.xmat[w].reshape(3, 3).T).as_rotvec()
                    * 0.14
                )
                if np.linalg.norm(err) < 1e-6:
                    break
                mj.mj_jacBody(m, k, self.jac[:3], self.jac[3:], w)
                J = self.jac[:, qi - 1]
                J[3:] *= 0.14
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), err)
                k.qpos[qi] = np.clip(
                    k.qpos[qi] + np.clip(dq, -0.13, 0.13), lo + 0.002, hi - 0.002
                )

    def sense(self, d):
        # Filter wrist loads in world Z after subtracting distal hand weight.
        for i, (side, sign, w) in enumerate(zip(SIDES, SIGNS, self.wrists)):
            local = d.sensor(side + "_force").data
            rot = d.xmat[w].reshape(3, 3)
            vertical = rot[2] @ local - self.m.body_subtreemass[w] * 9.81
            self.load[i] += 0.06 * (vertical - self.load[i])
            self.press[i] += 0.06 * (-sign * local[1] - self.press[i])

    def servo(self, d, normal, reactive):
        m = self.m
        tau = d.qfrc_bias.copy()
        weight = self.robot_mass * 9.81
        moment = d.subtree_com[1, :2] * weight
        for i, (sign, w, arm) in enumerate(zip(SIGNS, self.wrists, self.arms)):
            R = d.xmat[w].reshape(3, 3)
            palm = d.xpos[w] + R @ [0.106, -sign * 0.045, 0]
            vertical = np.clip(self.load[i], 0, 26) if reactive else 0
            weight += vertical
            moment += palm[:2] * vertical
            mj.mj_jac(m, d, self.jac[:3], None, palm, w)
            force = R[:, 1] * (-sign * normal)
            force[2] += vertical
            tau[18:21] += self.jac[:3, 18:21].T @ force
            tau[arm - 1] += self.jac[:3, arm - 1].T @ force
        # Project total CoM to the support polygon, distributing reactions by
        # lateral lever arm. This is inverse dynamics feedforward, never applied forces.
        zmp = moment / weight
        feet = d.xpos[self.feet]
        split = np.clip((zmp[1] - feet[1, 1]) / (feet[0, 1] - feet[1, 1]), 0.12, 0.88)
        for i, b in enumerate(self.feet):
            x = np.clip(zmp[0], feet[i, 0] - 0.04, feet[i, 0] + 0.116)
            point = np.array([x, feet[i, 1], 0.0])
            mj.mj_jac(m, d, self.jac[:3], None, point, b)
            tau -= self.jac[2] * weight * (split if i == 0 else 1 - split)
        q = self.qids
        return self.ref[q] + (tau[q - 1] + self.kv * self.dref[q]) / self.kp
