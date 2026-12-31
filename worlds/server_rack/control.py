"""Right Dex3 alignment and compliant insertion. All IK writes are to a scratch model."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

WRIST = "right_wrist_yaw_link"
ROLL = Rotation.from_rotvec([np.pi / 2, 0, 0])


class Arm:
    def __init__(self, m):
        self.m = m
        self.d = d = mj.MjData(m)
        self.w = m.body(WRIST).id
        self.j = np.zeros((6, m.nv))
        self.idx = np.r_[0:3, 17:24]
        self.lo, self.hi = m.jnt_range[self.idx].T
        self.order = m.actuator_trnid[:, 0]
        self.gain = m.actuator_gainprm[:, 0]
        d.qpos[4] = 0.22
        d.qpos[self.idx] = [0.0, 0.0, 0.08, -0.15, -0.5, -0.2, -0.75, 1.5, 0, 0]
        self.home = d.qpos[self.idx].copy()
        self.damping = np.eye(6) * 0.00001

    def solve(self, target, yaw=0, steps=3):
        d, m, idx = self.d, self.m, self.idx
        desire = Rotation.from_rotvec([0, 0, yaw]) * ROLL
        for _ in range(steps):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            rel = desire * Rotation.from_matrix(d.xmat[self.w].reshape(3, 3)).inv()
            err = np.r_[target - d.xpos[self.w], 0.16 * rel.as_rotvec()]
            if np.linalg.norm(err) < 2e-6:
                break
            mj.mj_jacBody(m, d, self.j[:3], self.j[3:], self.w)
            J = self.j[:, idx]
            J[3:] *= 0.16
            q = d.qpos[idx]
            bias = (self.home - q) * 0.002
            dq = bias + J.T @ np.linalg.solve(J @ J.T + self.damping, err - J @ bias)
            d.qpos[idx] = np.clip(
                q + np.clip(dq, -0.08, 0.08), self.lo + 0.002, self.hi - 0.002
            )
        return d.qpos[self.order].copy()


def ease(t):
    u = min(max(t, 0), 1)
    return u * u * (3 - 2 * u)


class Controller:
    def __init__(self, m, mode):
        from .geometry import GAP, LENGTH, PORT

        if mode not in {"oracle", "heuristic", "astra_vision"}:
            raise ValueError(mode)
        self.arm = Arm(m)
        self.mode = mode
        self.origin = PORT - np.array([LENGTH + GAP + 0.217, 0, -0.006])
        self.touch = np.zeros(2)
        self.reaction = 0.0
        self.push_delta = 0.0
        self.deflection = 0.0
        self.yaw = 0.0

    def reset(self, d):
        # Only the robot is initialized. Plug, latch and cable start at qpos0.
        arm = self.arm
        arm.solve(self.origin - [0.024, 0, 0], steps=140)
        d.qpos[: arm.m.nu] = arm.d.qpos[: arm.m.nu]
        mj.mj_forward(arm.m, d)
        self.act(d, 0.0)

    def act(self, d, t):
        ft = d.sensor("right_force").data[0]
        fingers = [
            d.sensor(f"right_{digit}_touch").data[0] for digit in ("index", "middle")
        ]
        self.reaction += 0.27 * (ft - self.reaction)
        self.touch += 0.27 * (np.array(fingers) - self.touch)
        load = max(self.touch.sum(), self.reaction)
        # A jam at one finger also loads the wrist in yaw. The palm is rolled
        # 90 degrees, so the local Y moment measures yaw about world Z.
        if self.touch.sum() > 0.5:
            yaw_moment = d.sensor("right_torque").data[1]
            load = max(load, abs(yaw_moment) / 0.0285)
        if t < 0.56:
            x = -0.024 * (1 - ease(t / 0.56))
            self.phase = "Approach"
        elif t < 1.56:
            x = 0.053 * ease(t - 0.56)
            self.phase = "Align"
        elif t < 2.63:
            x = 0.053 + 0.023 * ease((t - 1.56) / 0.96)
            self.phase = "Seat"
        else:
            x = 0.076 - 0.060 * ease((t - 2.63) / 0.57)
            self.phase = "Release" if t < 3.3 else "Pull" if t < 3.8 else "Inspect"
        # Limit insertion impedance by smoothly backing off under resistance.
        cap = 8.0 + self.push_delta
        self.deflection = np.clip(self.deflection + 0.00021 * (load - cap), 0, 0.015)
        pos = self.origin + [x - self.deflection, 0, 0]
        diff = self.touch[0] - self.touch[1]
        self.yaw += 0.18 * (np.clip(-diff * 0.0015, -0.012, 0.012) - self.yaw)
        if self.mode == "oracle":
            pos[1] += (d.body("port").xpos[1] - self.origin[1]) * ease(t / 1.25)
        pos[1] -= 0.217 * self.yaw
        arm = self.arm
        q = arm.solve(pos, self.yaw)
        bias = d.qfrc_bias[arm.order] / arm.gain
        d.ctrl[:] = np.clip(q + bias, *arm.m.actuator_ctrlrange.T)
